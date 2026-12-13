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

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    B: int          # batch size
    T: int          # sequence length
    V: int          # num_embeddings (vocab size)
    D: int          # embedding_dim
    dtype: torch.dtype = torch.float32


# Shapes follow benchmark/benchmark_embedding.py: the BERT set (B=32, T=512, D=768)
# and the LLaMA-3 set (B=8, T=2048, D=4096), swept over V = 2**i for i in 10..17,
# all in float32.
FULL_WORKLOADS = [
    Workload("bert_B32_T512_V1024_D768", B=32, T=512, V=1024, D=768),
    Workload("bert_B32_T512_V32768_D768", B=32, T=512, V=32768, D=768),
    Workload("bert_B32_T512_V131072_D768", B=32, T=512, V=131072, D=768),
    Workload("llama3_B8_T2048_V1024_D4096", B=8, T=2048, V=1024, D=4096),
    Workload("llama3_B8_T2048_V32768_D4096", B=8, T=2048, V=32768, D=4096),
    Workload("llama3_B8_T2048_V131072_D4096", B=8, T=2048, V=131072, D=4096),
    # test/transformers/test_embedding.py uses the BERT vocab/dim with 320 tokens.
    Workload("test_T320_V30522_D768", B=32, T=10, V=30522, D=768),
]

QUICK_WORKLOADS = [
    Workload("bert_B32_T512_V1024_D768", B=32, T=512, V=1024, D=768),
    Workload("test_T320_V30522_D768", B=32, T=10, V=30522, D=768),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    # benchmark_embedding.py: Embedding(V, D) weights (nn.Embedding default N(0,1)
    # init), input_ids = torch.randint(0, V, (B, T)), and for the "full" mode the
    # incoming gradient is torch.randn_like(output).
    embeddings = torch.randn(workload.V, workload.D, device=device, dtype=workload.dtype)
    indices = torch.randint(0, workload.V, (workload.B, workload.T), device=device)
    grad_output = torch.randn(
        workload.B, workload.T, workload.D, device=device, dtype=workload.dtype
    )
    return {"embeddings": embeddings, "indices": indices, "grad_output": grad_output}
