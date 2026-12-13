# Upstream legal notices.
# SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import torch


def source_impl(*, input_tensor, tokens_per_batch=None, real_token_num=None):
    max_abs_values = input_tensor.abs().max(dim=-1, keepdim=True).values.to(torch.float32)
    global_scales = (448 * 6) / max_abs_values
    if real_token_num is not None:
        global_scales = global_scales[..., :real_token_num, :]
    return global_scales
