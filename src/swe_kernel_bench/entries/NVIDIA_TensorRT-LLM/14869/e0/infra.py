# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# End upstream legal notices.

"""Workloads for promoting accepted draft-step mamba recurrent states into the
strided C++ recurrent-state pool view."""

import math
from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Workload:
    name: str
    # Mamba dims (post-TP-division, i.e. what the cache manager stores).
    d_state: int
    d_conv: int
    num_heads: int
    n_groups: int
    head_dim: int
    # Number of local mamba layers in the pool.
    num_layers: int
    # Pool extent (number of recurrent-state blocks) and intermediate buffer extent.
    num_blocks: int
    max_batch_size: int
    # Draft-step dim of the intermediate buffer = speculative_num_draft_tokens + 1.
    num_draft_steps: int
    # Generation requests whose state is promoted this step.
    num_gens: int
    # Which state the copy is over: "ssm" or "conv".
    state: str = "ssm"
    # The cache manager keeps the two states in independently configured
    # dtypes: ssm_state_dtype = mamba_ssm_cache_dtype (a KvCacheConfig knob)
    # and conv_state_dtype = mamba_cache_dtype (the model dtype).
    ssm_dtype: torch.dtype = torch.float16
    conv_dtype: torch.dtype = torch.float16


def _state_shapes(w: Workload):
    """Mirror the cache manager's shape derivation from the mamba params."""
    d_inner = w.head_dim * w.num_heads
    conv_dim = d_inner + 2 * w.n_groups * w.d_state
    ssm_state_shape = [w.num_heads, w.head_dim, w.d_state]
    conv_state_shape = [conv_dim, w.d_conv - 1]
    return ssm_state_shape, conv_state_shape


# Toy dims from the cache-manager unit tests: d_state=8, d_conv=4, num_heads=4,
# n_groups=1, head_dim=8, num_layers=1..2, mamba_cache_dtype =
# mamba_ssm_cache_dtype = fp16, max_draft_len=2 (=> 3 draft steps), pool =
# max_batch_size + 1.
_TOY = dict(d_state=8, d_conv=4, num_heads=4, n_groups=1, head_dim=8)

# NVIDIA-Nemotron-3-Super-120B-A12B mamba params (nheads=128, headdim=64,
# d_state=128, ngroups=8, conv_kernel=4), TP1 so no TP division applies.
# 40 local mamba layers: the model's hybrid pattern has 40 'M' entries, and
# that is also what reproduces the PR's quoted figure -- 40 layers x 64 gens x
# (ssm fp16 + conv fp16) x 2 (read+write) = 11.05 GB, i.e. 1.65 ms at the
# stated ~6.7 TB/s, against the PR's "ssm+conv ~= 1.6 ms at num_gens=64 (TP1)".
_PROD = dict(d_state=128, d_conv=4, num_heads=128, n_groups=8, head_dim=64)
_PROD_LAYERS = 40
# The recurrent-state pool is sized for the live states of the in-flight batch
# (max_batch_size * pp_size + 1 with block reuse off, pp_size=1 here), and the
# intermediate buffer's row dim is max_batch_size. 64 covers the whole num_gens
# sweep below; the Super configs run max_batch_size 8 (streaming), 32
# (accuracy harness) and 256 (throughput).
_PROD_BATCH = 64
# The mamba_ssm_cache_dtype=float32 variant doubles the ssm state, so it is run
# at the streaming Super config's smaller batch bound.
_PROD_BATCH_SMALL = 8
# MTPDecodingConfig(max_draft_len=4) as used by the Nemotron v3 Super MTP
# configs => speculative_num_draft_tokens + 1 = 5 draft steps.
_PROD_STEPS = 5

FULL_WORKLOADS: List[Workload] = []
for _state in ("ssm", "conv"):
    # Toy dims, as in tests/unittest/_torch/executor/test_mamba_cache_manager.py.
    FULL_WORKLOADS.append(
        Workload(name=f"toy_{_state}_gens4",
                 num_layers=2,
                 num_blocks=5,
                 max_batch_size=4,
                 num_draft_steps=3,
                 num_gens=4,
                 state=_state,
                 **_TOY))
    # Production dims over the PR's num_gens sweep. mamba_ssm_cache_dtype is
    # float16 for Nemotron v3 Super (both the accuracy harness and the perf
    # configs set it); the conv state follows the model dtype, bfloat16 for the
    # BF16/FP8/NVFP4 checkpoints.
    for _g in (1, 7, 32, 64):
        FULL_WORKLOADS.append(
            Workload(name=f"nemotron_{_state}_gens{_g}",
                     num_layers=_PROD_LAYERS,
                     num_blocks=_PROD_BATCH + 1,
                     max_batch_size=_PROD_BATCH,
                     num_draft_steps=_PROD_STEPS,
                     num_gens=_g,
                     state=_state,
                     ssm_dtype=torch.float16,
                     conv_dtype=torch.bfloat16,
                     **_PROD))
# The same model is also served with mamba_ssm_cache_dtype=float32, which
# doubles the ssm state bytes and changes the pool's block stride (ssm_bytes
# grows while conv_bytes does not), so the strided destination differs.
for _g in (1, 7):
    FULL_WORKLOADS.append(
        Workload(name=f"nemotron_ssmfp32_gens{_g}",
                 num_layers=_PROD_LAYERS,
                 num_blocks=_PROD_BATCH_SMALL + 1,
                 max_batch_size=_PROD_BATCH_SMALL,
                 num_draft_steps=_PROD_STEPS,
                 num_gens=_g,
                 state="ssm",
                 ssm_dtype=torch.float32,
                 conv_dtype=torch.bfloat16,
                 **_PROD))
# Production ssm dims at the streaming Super config's batch bound. Same
# configuration as the num_gens sweep above, just the smaller max_batch_size,
# so the intermediate buffer stays small enough for the eager reference (whose
# gather temporary is O(num_layers * num_gens * state)) to run alongside it.
for _g in (1, 7):
    FULL_WORKLOADS.append(
        Workload(name=f"nemotron_ssm_mbs8_gens{_g}",
                 num_layers=_PROD_LAYERS,
                 num_blocks=_PROD_BATCH_SMALL + 1,
                 max_batch_size=_PROD_BATCH_SMALL,
                 num_draft_steps=_PROD_STEPS,
                 num_gens=_g,
                 state="ssm",
                 ssm_dtype=torch.float16,
                 conv_dtype=torch.bfloat16,
                 **_PROD))

QUICK_WORKLOADS: List[Workload] = [
    w for w in FULL_WORKLOADS
    if w.name in ("toy_ssm_gens4", "toy_conv_gens4", "nemotron_ssm_mbs8_gens7",
                  "nemotron_conv_gens7", "nemotron_ssmfp32_gens1")
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    w = workload
    ssm_state_shape, conv_state_shape = _state_shapes(w)
    ssm_count = math.prod(ssm_state_shape)
    conv_count = math.prod(conv_state_shape)
    ssm_bytes = ssm_count * w.ssm_dtype.itemsize
    conv_bytes = conv_count * w.conv_dtype.itemsize

    # Build the pool exactly as CppMambaHybridCacheManager._setup_states does:
    # a uint8 pool of [num_layers, num_blocks, ssm_bytes + conv_bytes], sliced
    # per state, then reinterpreted to that state's dtype and reshaped. The
    # slice makes the block dim non-contiguous, so the resulting view is
    # strided -- which is the case the copy has to write through.
    pool = torch.zeros((w.num_layers, w.num_blocks, ssm_bytes + conv_bytes),
                       dtype=torch.uint8,
                       device=device)
    if w.state == "ssm":
        dst = pool[:, :, :ssm_bytes].view(w.ssm_dtype).view(
            [w.num_layers, w.num_blocks] + ssm_state_shape)
        state_shape = ssm_state_shape
        dtype = w.ssm_dtype
    else:
        dst = pool[:, :, ssm_bytes:ssm_bytes + conv_bytes].view(
            w.conv_dtype).view([w.num_layers, w.num_blocks] + conv_state_shape)
        state_shape = conv_state_shape
        dtype = w.conv_dtype
    assert not dst.is_contiguous(), "destination pool view must be strided"
    # Prefill the pool with valid recurrent-state values through the strided
    # view. Reinterpreting arbitrary bytes as float would seed the pool with
    # NaNs, which no live pool holds and which would make the untouched
    # neighbouring blocks incomparable.
    dst.copy_(torch.randn(dst.shape, dtype=torch.float32, device=device))

    # Dense per-request intermediate buffer, as allocated by
    # _setup_mtp_intermediate_states (same dtype as the corresponding pool
    # state).
    intermediate = torch.randn([w.num_layers, w.max_batch_size,
                                w.num_draft_steps] + state_shape,
                               dtype=torch.float32,
                               device=device).to(dtype)

    # intermediate_state_indices = arange(max_batch_size)[:num_gens].
    src_state_indices = torch.arange(w.max_batch_size,
                                     dtype=torch.int32,
                                     device=device)[:w.num_gens]
    # num_accepted_draft_tokens = num_accepted_tokens - 1, in [0, num_draft_steps-1].
    accepted_draft = torch.randint(0,
                                   w.num_draft_steps, (w.num_gens, ),
                                   dtype=torch.int32,
                                   device=device)
    # Per-request pool block indices: distinct slots in the pool.
    dst_state_indices = torch.randperm(
        w.num_blocks, device=device)[:w.num_gens].to(torch.int32)

    return {
        "dst": dst,
        "intermediate": intermediate,
        "src_state_indices": src_state_indices,
        "accepted_draft": accepted_draft,
        "dst_state_indices": dst_state_indices,
    }
