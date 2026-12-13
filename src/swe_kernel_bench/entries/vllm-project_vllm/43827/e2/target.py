# Upstream legal notices.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# End upstream legal notices.

"""CuTe DSL sparse-attention compressor: contiguous bf16 / per-tensor-FP8 KV store.

Two kernels:
  * SparseAttnCompressNormRopeStoreFullC4Kernel -- fused C4 compress + RMSNorm +
    GPT-J RoPE + byte-addressed full-cache store.
  * SparseAttnNormRopeStoreFullKernel -- C128 store-only stage (RMSNorm + RoPE +
    store) over an already-compressed fp32 KV row.
"""

from __future__ import annotations

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    Uint16,
    Uint32,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

_TORCH_TO_CUTE = {
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
}


@dsl_user_op
def _fp32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    out = llvm.inline_asm(
        T.i32(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Uint32(out)


@dsl_user_op
def _bf16x2_to_fp32(data: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [data.ir_value(loc=loc, ip=ip)],
        "shl.b32 $0, $2, 16;\n\tand.b32 $1, $2, 0xFFFF0000;\n",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fp32x2_to_fp8e4m3x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint16:
    out = llvm.inline_asm(
        T.i16(),
        [a.ir_value(loc=loc, ip=ip), b.ir_value(loc=loc, ip=ip)],
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
        "=h,f,f",
        has_side_effects=False,
        is_align_stack=False,
    )
    return Uint16(out)


class SparseAttnCompressNormRopeStoreFullC4Kernel:
    min_scale = 1.0e-4
    rcp_ln2 = 1.4426950408889634

    def __init__(
        self,
        head_size: int,
        state_width: int,
        rope_head_dim: int,
        fp8_max: float,
        quant_block: int,
        token_stride: int,
        scale_dim: int,
        compress_ratio: int,
        overlap: bool,
        store_full_fp8: bool = False,
    ):
        self.head_dim = head_size
        self.state_width = state_width
        self.rope_dim = rope_head_dim
        self.nope_dim = head_size - rope_head_dim
        self.fp8_max = fp8_max
        self.quant_block = quant_block
        self.token_stride = token_stride
        self.scale_dim = scale_dim
        self.elems_per_lane = 8
        self.copy_elems = 4
        self.copy_chunks = self.elems_per_lane // self.copy_elems
        self.lanes_per_group = quant_block // self.elems_per_lane
        self.groups_per_warp = 32 // self.lanes_per_group
        self.scale_reduce_steps = self.lanes_per_group.bit_length() - 1
        self.scale_reduce_offset = self.lanes_per_group // 2
        self.num_warps = (head_size // quant_block) // self.groups_per_warp
        self.nope_blocks = self.nope_dim // quant_block
        self.tb_size = self.num_warps * 32
        self.compress_ratio = compress_ratio
        self.overlap = overlap
        self.window = (1 + int(overlap)) * compress_ratio
        self.store_full_fp8 = store_full_fp8

    @cute.jit
    def __call__(
        self,
        state_cache: cute.Tensor,
        token_to_req_indices: cute.Tensor,
        positions: cute.Tensor,
        slot_mapping: cute.Tensor,
        block_table: cute.Tensor,
        block_size: Int64,
        rms_norm_weight: cute.Tensor,
        rms_norm_eps: Float32,
        cos_sin_cache: cute.Tensor,
        k_cache: cute.Tensor,
        kv_slot_mapping: cute.Tensor,
        kv_cache_block_size: Int64,
        fp8_scale: cute.Tensor,
    ):
        grid = (slot_mapping.shape[0], 1, 1)
        self.kernel(
            state_cache,
            token_to_req_indices,
            positions,
            slot_mapping,
            block_table,
            block_size,
            rms_norm_weight,
            rms_norm_eps,
            cos_sin_cache,
            k_cache,
            kv_slot_mapping,
            kv_cache_block_size,
            fp8_scale,
        ).launch(grid=grid, block=(self.tb_size, 1, 1))

    @cute.kernel
    def kernel(
        self,
        state_cache: cute.Tensor,
        token_to_req_indices: cute.Tensor,
        positions: cute.Tensor,
        slot_mapping: cute.Tensor,
        block_table: cute.Tensor,
        block_size: Int64,
        rms_norm_weight: cute.Tensor,
        rms_norm_eps: Float32,
        cos_sin_cache: cute.Tensor,
        k_cache: cute.Tensor,
        kv_slot_mapping: cute.Tensor,
        kv_cache_block_size: Int64,
        fp8_scale: cute.Tensor,
    ):
        token_idx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp_id = cute.arch.make_warp_uniform(tid // 32)
        lane_id = tid % 32
        group_lane = lane_id % self.lanes_per_group
        group_idx = warp_id * self.groups_per_warp + lane_id // self.lanes_per_group
        elem_base = group_idx * self.quant_block + group_lane * self.elems_per_lane

        slot_id = slot_mapping[token_idx]
        has_position = token_idx < positions.shape[0]
        position = Int64(0)
        if has_position:
            position = positions[token_idx]
        boundary = has_position and (
            (position + Int64(1)) % Int64(self.compress_ratio) == Int64(0)
        )
        has_req_idx = token_idx < token_to_req_indices.shape[0]
        has_kv_slot_idx = token_idx < kv_slot_mapping.shape[0]
        kv_slot_idx = Int64(-1)
        if has_kv_slot_idx:
            kv_slot_idx = kv_slot_mapping[token_idx]
        active = (
            slot_id >= Int64(0) and has_req_idx and boundary and kv_slot_idx >= Int64(0)
        )

        if active:
            req_idx = token_to_req_indices[token_idx]
            start = position - Int64(self.window - 1)

            smem = cutlass.utils.SmemAllocator()
            s_block_numbers = smem.allocate_tensor(
                Int32, cute.make_layout((self.window,)), byte_alignment=4
            )
            partial_sums = smem.allocate_tensor(
                Float32, cute.make_layout((self.num_warps,)), byte_alignment=4
            )
            rrms_shared = smem.allocate_tensor(
                Float32, cute.make_layout((1,)), byte_alignment=4
            )

            for row in cutlass.range_constexpr(self.window):
                pos = start + Int64(row)
                if tid == row:
                    block_number_i32 = Int32(0)
                    if pos >= Int64(0):
                        block_index = pos // block_size
                        block_number_i32 = block_table[req_idx, block_index]
                    s_block_numbers[row] = block_number_i32
            cute.arch.sync_threads()

            local_max = cute.make_rmem_tensor((self.elems_per_lane,), Float32)
            local_sum = cute.make_rmem_tensor((self.elems_per_lane,), Float32)
            local_product = cute.make_rmem_tensor((self.elems_per_lane,), Float32)

            for e in cutlass.range_constexpr(self.elems_per_lane):
                local_max[e] = -Float32.inf
                local_sum[e] = Float32(0.0)
                local_product[e] = Float32(0.0)

            cp_f32x4 = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128
            )
            copy_layout = cute.make_layout(
                (self.copy_chunks, self.copy_elems),
                stride=(self.copy_elems, 1),
            )
            kv_vals = cute.make_rmem_tensor(copy_layout, Float32)
            score_vals = cute.make_rmem_tensor(copy_layout, Float32)

            for row in cutlass.range_constexpr(self.window):
                pos = start + Int64(row)
                if pos >= Int64(0):
                    block_index = pos // block_size
                    block_offset = pos - block_index * block_size
                    block_number = s_block_numbers[row].to(Int64)
                    head_offset = Int64((row // self.compress_ratio) * self.head_dim)
                    row_tensor = state_cache[block_number, block_offset, None]
                    for chunk in cutlass.range_constexpr(self.copy_chunks):
                        copy_elem = const_expr(chunk * self.copy_elems)
                        col_tile = (
                            head_offset + (elem_base + Int32(copy_elem)).to(Int64)
                        ) // Int64(self.copy_elems)
                        kv_src = cute.local_tile(
                            row_tensor,
                            tiler=(self.copy_elems,),
                            coord=(col_tile,),
                        )
                        score_src = cute.local_tile(
                            row_tensor,
                            tiler=(self.copy_elems,),
                            coord=(
                                col_tile + Int64(self.state_width // self.copy_elems),
                            ),
                        )
                        cute.copy(cp_f32x4, kv_src, kv_vals[chunk, None])
                        cute.copy(cp_f32x4, score_src, score_vals[chunk, None])

                    for e in cutlass.range_constexpr(self.elems_per_lane):
                        chunk = const_expr(e // self.copy_elems)
                        copy_elem = const_expr(e % self.copy_elems)
                        score = score_vals[chunk, copy_elem]
                        kv = kv_vals[chunk, copy_elem]
                        new_max = cute.arch.fmax(local_max[e], score)
                        old_scale = cute.math.exp2(
                            (local_max[e] - new_max) * Float32(self.rcp_ln2),
                            fastmath=True,
                        )
                        new_scale = cute.math.exp2(
                            (score - new_max) * Float32(self.rcp_ln2),
                            fastmath=True,
                        )
                        local_sum[e] = local_sum[e] * old_scale + new_scale
                        local_product[e] = local_product[e] * old_scale + kv * new_scale
                        local_max[e] = new_max

            x = cute.make_rmem_tensor((self.elems_per_lane,), Float32)
            local_sumsq = Float32(0.0)
            for e in cutlass.range_constexpr(self.elems_per_lane):
                x[e] = local_product[e] / local_sum[e]
                local_sumsq += x[e] * x[e]

            warp_sum = local_sumsq
            for step in cutlass.range_constexpr(5):
                offset = const_expr(16 >> step)
                warp_sum += cute.arch.shuffle_sync_bfly(warp_sum, offset)

            if lane_id == 0:
                partial_sums[warp_id] = warp_sum
            cute.arch.sync_threads()
            if tid == 0:
                total = Float32(0.0)
                for i in cutlass.range_constexpr(self.num_warps):
                    total += partial_sums[i]
                rrms_shared[0] = cute.math.rsqrt(
                    total / Float32(self.head_dim) + rms_norm_eps, fastmath=True
                )
            cute.arch.sync_threads()

            rrms = rrms_shared[0]
            for e in cutlass.range_constexpr(self.elems_per_lane):
                elem = elem_base + e
                x[e] = x[e] * rrms * rms_norm_weight[elem].to(Float32)

            page = kv_slot_idx // kv_cache_block_size
            kv_offset = kv_slot_idx - page * kv_cache_block_size
            value_base = page * k_cache.stride[0] + kv_offset * k_cache.stride[1]

            if const_expr(self.store_full_fp8):
                k_cache_u16 = cute.recast_tensor(k_cache, Uint16)
                inv_fp8 = Float32(1.0) / fp8_scale[0]
                if group_idx == self.nope_blocks:
                    compressed_pos = (position // Int64(self.compress_ratio)) * Int64(
                        self.compress_ratio
                    )
                    for pair in cutlass.range_constexpr(self.elems_per_lane // 2):
                        elem = const_expr(pair * 2)
                        pair_idx = (elem_base - self.nope_dim) // 2 + Int32(pair)
                        cos_v = cos_sin_cache[compressed_pos, pair_idx]
                        sin_v = cos_sin_cache[
                            compressed_pos, pair_idx + Int32(self.rope_dim // 2)
                        ]
                        real = x[elem] * cos_v - x[elem + 1] * sin_v
                        imag = x[elem] * sin_v + x[elem + 1] * cos_v
                        packed_bf16 = _fp32x2_to_bf16x2(real, imag)
                        b0, b1 = _bf16x2_to_fp32(packed_bf16)
                        y0 = cutlass.min(
                            cutlass.max(b0 * inv_fp8, Float32(-self.fp8_max)),
                            Float32(self.fp8_max),
                        )
                        y1 = cutlass.min(
                            cutlass.max(b1 * inv_fp8, Float32(-self.fp8_max)),
                            Float32(self.fp8_max),
                        )
                        packed_fp8 = _fp32x2_to_fp8e4m3x2(y0, y1)
                        out_base = value_base + (elem_base + Int32(elem)).to(Int64)
                        k_cache_u16.iterator[out_base // Int64(2)] = packed_fp8
                else:
                    for pair in cutlass.range_constexpr(self.elems_per_lane // 2):
                        elem = const_expr(pair * 2)
                        packed_bf16 = _fp32x2_to_bf16x2(x[elem], x[elem + 1])
                        b0, b1 = _bf16x2_to_fp32(packed_bf16)
                        y0 = cutlass.min(
                            cutlass.max(b0 * inv_fp8, Float32(-self.fp8_max)),
                            Float32(self.fp8_max),
                        )
                        y1 = cutlass.min(
                            cutlass.max(b1 * inv_fp8, Float32(-self.fp8_max)),
                            Float32(self.fp8_max),
                        )
                        packed_fp8 = _fp32x2_to_fp8e4m3x2(y0, y1)
                        out_base = value_base + (elem_base + Int32(elem)).to(Int64)
                        k_cache_u16.iterator[out_base // Int64(2)] = packed_fp8
            else:
                k_cache_u32 = cute.recast_tensor(k_cache, Uint32)
                if group_idx == self.nope_blocks:
                    compressed_pos = (position // Int64(self.compress_ratio)) * Int64(
                        self.compress_ratio
                    )
                    for pair in cutlass.range_constexpr(self.elems_per_lane // 2):
                        elem = const_expr(pair * 2)
                        pair_idx = (elem_base - self.nope_dim) // 2 + Int32(pair)
                        cos_v = cos_sin_cache[compressed_pos, pair_idx]
                        sin_v = cos_sin_cache[
                            compressed_pos, pair_idx + Int32(self.rope_dim // 2)
                        ]
                        real = x[elem] * cos_v - x[elem + 1] * sin_v
                        imag = x[elem] * sin_v + x[elem + 1] * cos_v
                        packed_bf16 = _fp32x2_to_bf16x2(real, imag)
                        out_base = value_base + ((elem_base + Int32(elem)) * 2).to(
                            Int64
                        )
                        k_cache_u32.iterator[out_base // Int64(4)] = packed_bf16
                else:
                    for pair in cutlass.range_constexpr(self.elems_per_lane // 2):
                        elem = const_expr(pair * 2)
                        packed_bf16 = _fp32x2_to_bf16x2(x[elem], x[elem + 1])
                        out_base = value_base + ((elem_base + Int32(elem)) * 2).to(
                            Int64
                        )
                        k_cache_u32.iterator[out_base // Int64(4)] = packed_bf16


class SparseAttnNormRopeStoreFullKernel:
    def __init__(
        self,
        head_size: int,
        rope_head_dim: int,
        fp8_max: float,
        quant_block: int,
        token_stride: int,
        scale_dim: int,
        compress_ratio: int,
        store_full_fp8: bool = False,
    ):
        self.head_dim = head_size
        self.rope_dim = rope_head_dim
        self.nope_dim = head_size - rope_head_dim
        self.fp8_max = fp8_max
        self.quant_block = quant_block
        self.token_stride = token_stride
        self.scale_dim = scale_dim
        self.num_warps = head_size // quant_block
        self.nope_blocks = self.nope_dim // quant_block
        self.tb_size = head_size // 2
        self.compress_ratio = compress_ratio
        self.store_full_fp8 = store_full_fp8

    @cute.jit
    def __call__(
        self,
        compressed_kv: cute.Tensor,
        positions: cute.Tensor,
        slot_mapping: cute.Tensor,
        rms_norm_weight: cute.Tensor,
        rms_norm_eps: Float32,
        cos_sin_cache: cute.Tensor,
        k_cache: cute.Tensor,
        kv_slot_mapping: cute.Tensor,
        kv_cache_block_size: Int64,
        fp8_scale: cute.Tensor,
    ):
        grid = (slot_mapping.shape[0], 1, 1)
        self.kernel(
            compressed_kv,
            positions,
            slot_mapping,
            rms_norm_weight,
            rms_norm_eps,
            cos_sin_cache,
            k_cache,
            kv_slot_mapping,
            kv_cache_block_size,
            fp8_scale,
        ).launch(grid=grid, block=(self.tb_size, 1, 1))

    @cute.kernel
    def kernel(
        self,
        compressed_kv: cute.Tensor,
        positions: cute.Tensor,
        slot_mapping: cute.Tensor,
        rms_norm_weight: cute.Tensor,
        rms_norm_eps: Float32,
        cos_sin_cache: cute.Tensor,
        k_cache: cute.Tensor,
        kv_slot_mapping: cute.Tensor,
        kv_cache_block_size: Int64,
        fp8_scale: cute.Tensor,
    ):
        token_idx, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp_id = cute.arch.make_warp_uniform(tid // 32)
        lane_id = tid % 32
        elem0 = tid * 2

        slot_id = slot_mapping[token_idx]
        has_position = token_idx < positions.shape[0]
        position = Int64(0)
        if has_position:
            position = positions[token_idx]
        boundary = has_position and (
            (position + Int64(1)) % Int64(self.compress_ratio) == Int64(0)
        )
        has_kv_slot_idx = token_idx < kv_slot_mapping.shape[0]
        kv_slot_idx = Int64(-1)
        if has_kv_slot_idx:
            kv_slot_idx = kv_slot_mapping[token_idx]
        active = slot_id >= Int64(0) and boundary and kv_slot_idx >= Int64(0)

        if active:
            base = token_idx.to(Int64) * compressed_kv.stride[0] + elem0.to(Int64)
            x0 = compressed_kv.iterator[base]
            x1 = compressed_kv.iterator[base + Int64(1)]

            local_sumsq = x0 * x0 + x1 * x1
            warp_sum = local_sumsq
            for step in cutlass.range_constexpr(5):
                offset = const_expr(16 >> step)
                warp_sum += cute.arch.shuffle_sync_bfly(warp_sum, offset)

            smem = cutlass.utils.SmemAllocator()
            partial_sums = smem.allocate_tensor(
                Float32, cute.make_layout((self.num_warps,)), byte_alignment=4
            )
            rrms_shared = smem.allocate_tensor(
                Float32, cute.make_layout((1,)), byte_alignment=4
            )

            if lane_id == 0:
                partial_sums[warp_id] = warp_sum
            cute.arch.sync_threads()
            if tid == 0:
                total = Float32(0.0)
                for i in cutlass.range_constexpr(self.num_warps):
                    total += partial_sums[i]
                rrms_shared[0] = cute.math.rsqrt(
                    total / Float32(self.head_dim) + rms_norm_eps, fastmath=True
                )
            cute.arch.sync_threads()

            rrms = rrms_shared[0]
            x0 = x0 * rrms * rms_norm_weight[elem0].to(Float32)
            x1 = x1 * rrms * rms_norm_weight[elem0 + 1].to(Float32)

            page = kv_slot_idx // kv_cache_block_size
            kv_offset = kv_slot_idx - page * kv_cache_block_size
            value_base = page * k_cache.stride[0] + kv_offset * k_cache.stride[1]

            if const_expr(self.store_full_fp8):
                k_cache_u16 = cute.recast_tensor(k_cache, Uint16)
                inv_fp8 = Float32(1.0) / fp8_scale[0]
                fp8_v0 = x0
                fp8_v1 = x1
                if warp_id == self.nope_blocks:
                    compressed_pos = (position // Int64(self.compress_ratio)) * Int64(
                        self.compress_ratio
                    )
                    pair_idx = lane_id
                    cs_base = compressed_pos * cos_sin_cache.stride[0] + pair_idx.to(
                        Int64
                    )
                    cos_v = cos_sin_cache.iterator[cs_base]
                    sin_v = cos_sin_cache.iterator[cs_base + Int64(self.rope_dim // 2)]
                    fp8_v0 = x0 * cos_v - x1 * sin_v
                    fp8_v1 = x0 * sin_v + x1 * cos_v
                fp8_packed_bf16 = _fp32x2_to_bf16x2(fp8_v0, fp8_v1)
                b0, b1 = _bf16x2_to_fp32(fp8_packed_bf16)
                y0 = cutlass.min(
                    cutlass.max(b0 * inv_fp8, Float32(-self.fp8_max)),
                    Float32(self.fp8_max),
                )
                y1 = cutlass.min(
                    cutlass.max(b1 * inv_fp8, Float32(-self.fp8_max)),
                    Float32(self.fp8_max),
                )
                packed_fp8 = _fp32x2_to_fp8e4m3x2(y0, y1)
                out_base = value_base + elem0.to(Int64)
                k_cache_u16.iterator[out_base // Int64(2)] = packed_fp8
            else:
                k_cache_u32 = cute.recast_tensor(k_cache, Uint32)
                bf16_v0 = x0
                bf16_v1 = x1
                if warp_id == self.nope_blocks:
                    compressed_pos = (position // Int64(self.compress_ratio)) * Int64(
                        self.compress_ratio
                    )
                    pair_idx = lane_id
                    cs_base = compressed_pos * cos_sin_cache.stride[0] + pair_idx.to(
                        Int64
                    )
                    cos_v = cos_sin_cache.iterator[cs_base]
                    sin_v = cos_sin_cache.iterator[cs_base + Int64(self.rope_dim // 2)]
                    bf16_v0 = x0 * cos_v - x1 * sin_v
                    bf16_v1 = x0 * sin_v + x1 * cos_v
                bf16_packed = _fp32x2_to_bf16x2(bf16_v0, bf16_v1)
                out_base = value_base + (elem0 * 2).to(Int64)
                k_cache_u32.iterator[out_base // Int64(4)] = bf16_packed


_COMPILE_CACHE: dict = {}


def _dl(t, align=16):
    return from_dlpack(t, assumed_align=align, enable_tvm_ffi=True)


@cache
def _make_c4_kernel(
    head_size: int,
    state_width: int,
    rope_head_dim: int,
    fp8_max: float,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
    compress_ratio: int,
    overlap: bool,
    store_full_fp8: bool,
):
    if compress_ratio != 4 or not overlap:
        raise ValueError("CuTe DSL C4 fused sparse-attn requires C4 overlap.")
    if head_size != 512:
        raise ValueError(
            "CuTe DSL C4 fused sparse-attn currently requires head_size=512."
        )
    if state_width != 2 * head_size:
        raise ValueError(
            "CuTe DSL C4 fused sparse-attn requires state_width=2*head_size."
        )
    if quant_block != 64:
        raise ValueError(
            "CuTe DSL C4 fused sparse-attn currently requires quant_block=64."
        )
    if rope_head_dim != 64:
        raise ValueError(
            "CuTe DSL C4 fused sparse-attn currently requires rope_head_dim=64."
        )
    return SparseAttnCompressNormRopeStoreFullC4Kernel(
        head_size,
        state_width,
        rope_head_dim,
        fp8_max,
        quant_block,
        token_stride,
        scale_dim,
        compress_ratio,
        overlap,
        store_full_fp8,
    )


@cache
def _make_c128_store_kernel(
    head_size: int,
    rope_head_dim: int,
    fp8_max: float,
    quant_block: int,
    token_stride: int,
    scale_dim: int,
    compress_ratio: int,
    store_full_fp8: bool,
):
    if quant_block != 64:
        raise ValueError(
            "CuTe DSL sparse-attn store currently requires quant_block=64."
        )
    if rope_head_dim != 64:
        raise ValueError(
            "CuTe DSL sparse-attn store currently requires rope_head_dim=64."
        )
    if head_size % quant_block != 0:
        raise ValueError("head_size must be divisible by quant_block.")
    return SparseAttnNormRopeStoreFullKernel(
        head_size,
        rope_head_dim,
        fp8_max,
        quant_block,
        token_stride,
        scale_dim,
        compress_ratio,
        store_full_fp8,
    )


def optimized_impl(
    *,
    stage: str,
    k_cache: torch.Tensor,
    positions: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    rms_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    compress_ratio: int,
    overlap: int,
    kv_block_size: int,
    rope_dim: int,
    rms_eps: float,
    fp8_max: float,
    fp8_scale: torch.Tensor,
    store_fp8: bool,
    state_cache: torch.Tensor | None = None,
    block_table: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    state_block_size: int = 0,
    compressed_kv: torch.Tensor | None = None,
) -> torch.Tensor:
    head_size = rms_weight.shape[0]
    if rms_weight.dtype not in _TORCH_TO_CUTE:
        raise ValueError(f"unsupported rms_norm_weight dtype {rms_weight.dtype}")
    kv_bytes = k_cache.view(torch.uint8)

    if stage == "fused_c4":
        state_width = state_cache.shape[-1] // 2
        kernel = _make_c4_kernel(
            head_size,
            state_width,
            rope_dim,
            fp8_max,
            64,
            576,
            8,
            compress_ratio,
            bool(overlap),
            store_fp8,
        )
        key = (
            "c4",
            head_size,
            state_width,
            compress_ratio,
            bool(overlap),
            store_fp8,
            rms_weight.dtype,
            tuple(state_cache.shape),
            tuple(block_table.shape),
            positions.shape[0],
            tuple(k_cache.shape),
            tuple(cos_sin_cache.shape),
        )
        compiled = _COMPILE_CACHE.get(key)
        if compiled is None:
            compiled = cute.compile(
                kernel,
                _dl(state_cache),
                _dl(token_to_req, 4),
                _dl(positions, 8),
                _dl(kv_slot_mapping, 8),
                _dl(block_table, 4),
                Int64(0),
                _dl(rms_weight, 4),
                Float32(0.0),
                _dl(cos_sin_cache, 4),
                _dl(kv_bytes),
                _dl(kv_slot_mapping, 8),
                Int64(0),
                _dl(fp8_scale, 4),
                options="--enable-tvm-ffi",
            )
            _COMPILE_CACHE[key] = compiled
        compiled(
            state_cache,
            token_to_req,
            positions,
            kv_slot_mapping,
            block_table,
            state_block_size,
            rms_weight,
            rms_eps,
            cos_sin_cache,
            kv_bytes,
            kv_slot_mapping,
            kv_block_size,
            fp8_scale,
        )
        return k_cache

    kernel = _make_c128_store_kernel(
        head_size,
        rope_dim,
        fp8_max,
        64,
        576,
        8,
        compress_ratio,
        store_fp8,
    )
    key = (
        "c128",
        head_size,
        compress_ratio,
        store_fp8,
        rms_weight.dtype,
        tuple(compressed_kv.shape),
        positions.shape[0],
        tuple(k_cache.shape),
        tuple(cos_sin_cache.shape),
    )
    compiled = _COMPILE_CACHE.get(key)
    if compiled is None:
        compiled = cute.compile(
            kernel,
            _dl(compressed_kv, 4),
            _dl(positions, 8),
            _dl(kv_slot_mapping, 8),
            _dl(rms_weight, 4),
            Float32(0.0),
            _dl(cos_sin_cache, 4),
            _dl(kv_bytes),
            _dl(kv_slot_mapping, 8),
            Int64(0),
            _dl(fp8_scale, 4),
            options="--enable-tvm-ffi",
        )
        _COMPILE_CACHE[key] = compiled
    compiled(
        compressed_kv,
        positions,
        kv_slot_mapping,
        rms_weight,
        rms_eps,
        cos_sin_cache,
        kv_bytes,
        kv_slot_mapping,
        kv_block_size,
        fp8_scale,
    )
    return k_cache
