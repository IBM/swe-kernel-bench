# Upstream legal notices.
# Copyright (c) 2024 by FlashInfer team.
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
# End upstream legal notices.

"""Workloads for the Mamba selective_state_update (decode-phase) kernel."""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    batch: int
    nheads: int
    dim: int
    dstate: int
    ngroups: int = 8
    dt_softplus: bool = True
    has_z: bool = False


# Shapes from the PR's test parametrization:
#   batch in {1, 64}, nheads in {8, 64}, dim in {64, 128}, dstate in {64, 128, 256},
#   ngroups = 8, dt_softplus = True, bfloat16 inputs / float32 A.
FULL_WORKLOADS = [
    Workload("b1_h8_d64_n64", batch=1, nheads=8, dim=64, dstate=64),
    Workload("b1_h8_d64_n128_z", batch=1, nheads=8, dim=64, dstate=128, has_z=True),
    Workload("b1_h64_d128_n128", batch=1, nheads=64, dim=128, dstate=128),
    Workload("b64_h8_d64_n128", batch=64, nheads=8, dim=64, dstate=128),
    Workload("b64_h64_d64_n128", batch=64, nheads=64, dim=64, dstate=128),
    Workload("b64_h64_d128_n128", batch=64, nheads=64, dim=128, dstate=128),
    Workload("b64_h64_d128_n256", batch=64, nheads=64, dim=128, dstate=256),
]

QUICK_WORKLOADS = [
    Workload("b1_h8_d64_n64", batch=1, nheads=8, dim=64, dstate=64),
    Workload("b64_h64_d128_n128", batch=64, nheads=64, dim=128, dstate=128),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Build inputs exactly the way the PR's test `create_test_inputs` does."""
    batch = workload.batch
    nheads = workload.nheads
    dim = workload.dim
    dstate = workload.dstate
    ngroups = workload.ngroups

    input_dtype = torch.bfloat16
    weight_dtype = torch.bfloat16
    matrixA_dtype = torch.float32

    # The state lives in a paged cache larger than the batch; the batch reads
    # scattered slots out of it via state_batch_indices.
    ssm_state_cache_size = max(384, int(2 * batch))

    state = torch.randn(
        ssm_state_cache_size, nheads, dim, dstate, dtype=input_dtype, device=device
    )

    # Both implementations advance the state cache in place, and the driver hands the
    # same input dict to each one in turn. Each therefore gets its own private copy of
    # the cache, allocated here -- outside the timed call -- so that neither pays for a
    # cache-sized device copy while it is being measured, and neither reads a cache the
    # other already advanced. The two copies hold identical values.
    state_reference = state
    state_optimized = state.clone()

    x = torch.randn(batch, nheads, dim, dtype=input_dtype, device=device)

    # dt holds one value per (batch, head), broadcast over dim (stride 0 on dim).
    dt = torch.randn(batch, nheads, dtype=weight_dtype, device=device).as_strided(
        (batch, nheads, dim), (nheads, 1, 0)
    )

    # A has one (negative-exponent) value per head, broadcast over dim and dstate.
    A = torch.rand(nheads, dtype=matrixA_dtype, device=device).as_strided(
        (nheads, dim, dstate), (1, 0, 0)
    )

    B = torch.randn(batch, ngroups, dstate, dtype=input_dtype, device=device)
    C = torch.randn(batch, ngroups, dstate, dtype=input_dtype, device=device)

    # D and dt_bias: one value per head, broadcast over dim.
    D = torch.randn(nheads, dtype=weight_dtype, device=device).as_strided(
        (nheads, dim), (1, 0)
    )
    dt_bias = torch.randn(nheads, dtype=weight_dtype, device=device).as_strided(
        (nheads, dim), (1, 0)
    )

    slot_idx = torch.randperm(ssm_state_cache_size, dtype=torch.int32, device=device)[
        :batch
    ]

    z = (
        torch.randn(batch, nheads, dim, dtype=input_dtype, device=device)
        if workload.has_z
        else None
    )

    return {
        "state_reference": state_reference,
        "state_optimized": state_optimized,
        "x": x,
        "dt": dt,
        "A": A,
        "B": B,
        "C": C,
        "D": D,
        "z": z,
        "dt_bias": dt_bias,
        "dt_softplus": workload.dt_softplus,
        "state_batch_indices": slot_idx,
        "pad_slot_id": -1,
    }
