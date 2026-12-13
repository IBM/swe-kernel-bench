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

"""Dynamic Tanh (DyT) in eager PyTorch."""

import torch
import torch.nn as nn


class TorchDyT(nn.Module):
    def __init__(self, hidden_size, init_alpha=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * init_alpha)
        self.gamma = nn.Parameter(torch.ones(hidden_size))
        self.beta = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x):
        return self.gamma * torch.tanh(self.alpha * x) + self.beta


def source_impl(*, x, alpha, gamma, beta, dy, mode):
    # mode == "forward": forward pass only.
    # mode == "full":    forward pass followed by the backward pass.
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        alpha = alpha.detach().requires_grad_(True)
        gamma = gamma.detach().requires_grad_(True)
        beta = beta.detach().requires_grad_(True)

        y = gamma * torch.tanh(alpha * x) + beta

        if mode == "forward":
            return (y,)

        dx, dalpha, dgamma, dbeta = torch.autograd.grad(
            outputs=y,
            inputs=(x, alpha, gamma, beta),
            grad_outputs=dy,
        )
    return (y, dx, dalpha, dgamma, dbeta)
