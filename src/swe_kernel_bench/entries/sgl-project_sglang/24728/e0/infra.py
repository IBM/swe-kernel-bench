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
# Upstream attribution: vllm-project/vllm.
#
# End upstream legal notices.

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    num_tokens: int
    num_routed_experts: int
    topk_routed: int
    num_fused_shared_experts: int
    vocab_size: int
    routed_scaling_factor: float


# DeepSeek-V4-Flash hash-MoE routing shapes:
#   256 routed experts + 1 fused shared expert, 8 routed experts per token,
#   routed_scaling_factor 1.5, vocab_size 102400.
# Token counts follow the AMD DeepSeek-V4 perf test: prefill input_len 8192 and
# decode batch sizes 1/2/4/8/16/32.
def _wl(name, num_tokens):
    return Workload(
        name=name,
        num_tokens=num_tokens,
        num_routed_experts=256,
        topk_routed=8,
        num_fused_shared_experts=1,
        vocab_size=102400,
        routed_scaling_factor=1.5,
    )


FULL_WORKLOADS = [
    _wl("decode_bs1_e256_k8", 1),
    _wl("decode_bs8_e256_k8", 8),
    _wl("decode_bs32_e256_k8", 32),
    _wl("prefill_t2048_e256_k8", 2048),
    _wl("prefill_t8192_e256_k8", 8192),
]

QUICK_WORKLOADS = [
    _wl("decode_bs32_e256_k8", 32),
    _wl("prefill_t8192_e256_k8", 8192),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # router_logits: fp32 [num_tokens, num_routed_experts] (dtype required by the
    # fused kernel's tensor checks); raw gate outputs, so standard normal.
    router_logits = torch.randn(
        workload.num_tokens,
        workload.num_routed_experts,
        dtype=torch.float32,
        device=device,
    )
    # tid2eid: int32 [vocab_size, topk_routed] hash table mapping a token id to
    # its routed expert ids (HashTopK allocates it as an int32 parameter of that
    # shape); entries are legal expert indices.
    tid2eid = torch.randint(
        0,
        workload.num_routed_experts,
        (workload.vocab_size, workload.topk_routed),
        dtype=torch.int32,
        device=device,
    )
    # input_ids: int64 token ids in [0, vocab_size)
    input_ids = torch.randint(
        0, workload.vocab_size, (workload.num_tokens,), dtype=torch.int64, device=device
    )
    return {
        "router_logits": router_logits,
        "input_ids": input_ids,
        "tid2eid": tid2eid,
        "num_routed_experts": workload.num_routed_experts,
        "num_fused_shared_experts": workload.num_fused_shared_experts,
        "routed_scaling_factor": workload.routed_scaling_factor,
    }
