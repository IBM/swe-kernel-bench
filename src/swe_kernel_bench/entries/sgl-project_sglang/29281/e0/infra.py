# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

from dataclasses import dataclass

import torch

DEVICE = "cuda"
DTYPE = torch.bfloat16


@dataclass
class Workload:
    name: str
    channels: int
    t_size: int
    h_size: int
    w_size: int
    cache_t: int


# The 8 traced Cosmos3 VAE decode shapes from the PR's test and benchmark.
FULL_WORKLOADS = [
    Workload("c1024_t1_h30_w52_cache1", channels=1024, t_size=1, h_size=30, w_size=52, cache_t=1),
    Workload("c1024_t1_h30_w52_cache2", channels=1024, t_size=1, h_size=30, w_size=52, cache_t=2),
    Workload("c1024_t2_h60_w104_cache1", channels=1024, t_size=2, h_size=60, w_size=104, cache_t=1),
    Workload("c1024_t2_h60_w104_cache2", channels=1024, t_size=2, h_size=60, w_size=104, cache_t=2),
    Workload("c512_t4_h120_w208_cache1", channels=512, t_size=4, h_size=120, w_size=208, cache_t=1),
    Workload("c512_t4_h120_w208_cache2", channels=512, t_size=4, h_size=120, w_size=208, cache_t=2),
    Workload("c256_t4_h240_w416_cache1", channels=256, t_size=4, h_size=240, w_size=416, cache_t=1),
    Workload("c256_t4_h240_w416_cache2", channels=256, t_size=4, h_size=240, w_size=416, cache_t=2),
]

QUICK_WORKLOADS = [
    FULL_WORKLOADS[0],  # c1024_t1_h30_w52_cache1
    FULL_WORKLOADS[5],  # c512_t4_h120_w208_cache2
]


def generate_inputs(workload: Workload, device: str = DEVICE) -> dict:
    x = torch.randn(
        (1, workload.channels, workload.t_size, workload.h_size, workload.w_size),
        device=device,
        dtype=DTYPE,
    )
    cache_x = torch.randn(
        (1, workload.channels, workload.cache_t, workload.h_size, workload.w_size),
        device=device,
        dtype=DTYPE,
    )
    padding = (1, 1, 1, 1, workload.cache_t, 0)
    return {"x": x, "cache_x": cache_x, "padding": padding}
