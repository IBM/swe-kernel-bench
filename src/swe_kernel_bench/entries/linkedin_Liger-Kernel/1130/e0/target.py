# Upstream legal notices.
# Copyright 2024 LinkedIn Corporation
# All Rights Reserved.
# Redistribution and use in source and binary forms, with or
# without modification, are permitted provided that the following
# conditions are met:
# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.
# 2. Redistributions in binary form must reproduce the above
# copyright notice, this list of conditions and the following
# disclaimer in the documentation and/or other materials provided
# with the distribution.
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# End upstream legal notices.

from typing import Literal

import torch
import triton
import triton.language as tl

REDUCTION_LITERAL = Literal["none", "sum", "mean", "batchmean"]

_REDUCTION_MODE_NONE: tl.constexpr = tl.constexpr(0)
_REDUCTION_MODE_SUM: tl.constexpr = tl.constexpr(1)
_REDUCTION_MODE_MEAN: tl.constexpr = tl.constexpr(2)
_REDUCTION_MODE_BATCHMEAN: tl.constexpr = tl.constexpr(3)

_str_to_reduction_mode = {
    "none": _REDUCTION_MODE_NONE.value,
    "sum": _REDUCTION_MODE_SUM.value,
    "mean": _REDUCTION_MODE_MEAN.value,
    "batchmean": _REDUCTION_MODE_BATCHMEAN.value,
}

# -----------------------------------------------------------------------------
# Kernels (2D Tiling + Persistent Programs)
# -----------------------------------------------------------------------------


@triton.jit
def _kldiv_kernel_backward(
    target_ptr,
    new_grads_ptr,
    grad_output_ptr,
    n_rows,
    n_cols,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    log_target: tl.constexpr = False,
    reduction: tl.constexpr = _REDUCTION_MODE_BATCHMEAN,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    grid_m = tl.cdiv(n_rows, BLOCK_SIZE_M)
    grid_n = tl.cdiv(n_cols, BLOCK_SIZE_N)
    total_2d_blocks = grid_m * grid_n

    # For reduced losses, grad_output is a scalar. Load it once per program.
    if reduction != _REDUCTION_MODE_NONE:
        grad_output_scalar = tl.load(grad_output_ptr)

    # Persistent-program loop over logical 2D blocks.
    for block_idx in tl.range(pid, total_2d_blocks, num_progs):
        block_m = block_idx // grid_n
        block_n = block_idx % grid_n

        offset_m = tl.arange(0, BLOCK_SIZE_M) + block_m * BLOCK_SIZE_M
        offset_n = tl.arange(0, BLOCK_SIZE_N) + block_n * BLOCK_SIZE_N

        mask_m = offset_m < n_rows
        mask_n = offset_n < n_cols

        offset = offset_m[:, None] * n_cols + offset_n[None, :]
        mask = mask_m[:, None] & mask_n[None, :]

        y_true = tl.load(target_ptr + offset, mask=mask, other=0.0)

        if log_target:
            res = -tl.exp(y_true)
        else:
            res = y_true * -1

        if reduction != _REDUCTION_MODE_NONE:
            res = res * grad_output_scalar
        else:
            grad_output = tl.load(grad_output_ptr + offset, mask=mask, other=0.0)
            res = res * grad_output

        if reduction == _REDUCTION_MODE_BATCHMEAN:
            res = res / n_rows
        elif reduction == _REDUCTION_MODE_MEAN:
            res = res / (n_rows * n_cols)

        tl.store(new_grads_ptr + offset, res, mask=mask)


# -----------------------------------------------------------------------------
# Helper: tiling strategy
# -----------------------------------------------------------------------------

# Bytes of fast on-chip scratch the tiling estimate is allowed to plan against.
_SCRATCH_CAPACITY_BYTES = 192 * 1024


def get_optimal_block_size(n_rows, dtype_size, BLOCK_SIZE_N: tl.constexpr, is_backward: bool = False):
    """
    Calculate optimal BLOCK_SIZE_M from the available on-chip scratch budget.
    """
    # 1) Set memory multiplier
    # Backward is lighter than forward in this op, so use a smaller multiplier.
    multiplier = 2.5 if is_backward else 3.0

    # For bf16/fp16 (dtype_size < 4), compile-time overflow was observed on some shapes.
    # Clamp to fp32 size for a conservative tiling estimate; this can be refined later.
    dtype_size = max(dtype_size, 4)

    # 2) Largest BLOCK_SIZE_M whose estimated footprint fits the safe budget.
    safe_bytes = int(_SCRATCH_CAPACITY_BYTES * 0.9)
    max_block_size = int(safe_bytes // (multiplier * BLOCK_SIZE_N * dtype_size))
    max_block_size = max(1, max_block_size)
    safe_block_size = triton.next_power_of_2(max_block_size + 1) // 2

    return min(triton.next_power_of_2(n_rows), safe_block_size)


def get_core_count(default: int = 20) -> int:
    """Return the number of parallel compute units to launch persistent programs on."""
    try:
        return torch.cuda.get_device_properties(0).multi_processor_count
    except Exception:
        return default


def kldiv_backward_triton(target, grad_output, new_grads, log_target, reduction):
    BT, V = target.shape
    reduction = _str_to_reduction_mode[reduction]

    BLOCK_SIZE_N = triton.next_power_of_2(min(128, V))
    BLOCK_SIZE_M = get_optimal_block_size(BT, target.element_size(), BLOCK_SIZE_N, is_backward=True)
    num_cores = get_core_count()
    total_blocks = triton.cdiv(BT, BLOCK_SIZE_M) * triton.cdiv(V, BLOCK_SIZE_N)
    grid = min(num_cores, total_blocks)

    _kldiv_kernel_backward[(grid,)](
        target,
        new_grads,
        grad_output,
        BT,
        V,
        BLOCK_SIZE_M=BLOCK_SIZE_M,
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        log_target=log_target,
        reduction=reduction,
    )

    return new_grads


def optimized_impl(
    *,
    target: torch.Tensor,
    grad_output: torch.Tensor,
    log_target: bool,
    reduction: REDUCTION_LITERAL,
) -> torch.Tensor:
    new_grads = torch.empty_like(target)
    return kldiv_backward_triton(target, grad_output, new_grads, log_target, reduction)
