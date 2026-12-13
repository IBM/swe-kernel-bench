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
# End upstream legal notices.

"""Promote each generation request's accepted draft-step recurrent state into the
recurrent-state pool view."""

import torch


def source_impl(*, dst: torch.Tensor, intermediate: torch.Tensor,
                src_state_indices: torch.Tensor,
                accepted_draft: torch.Tensor,
                dst_state_indices: torch.Tensor) -> torch.Tensor:
    if src_state_indices.shape[0] == 0:
        return dst
    accepted = intermediate[:, src_state_indices, accepted_draft]
    dst[:, dst_state_indices, :] = accepted
    return dst
