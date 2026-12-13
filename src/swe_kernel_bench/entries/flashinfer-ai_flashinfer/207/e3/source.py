# Upstream legal notices.
# Copyright (c) 2023 by FlashInfer team.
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

"""Categorical sampling from a probability matrix: cumulative sum + search."""

import torch


def source_impl(*, probs, uniform_samples):
    """Sample one token id per row of `probs` given one uniform sample per row.

    Materializes the full inclusive cumulative distribution over the last
    dimension, then finds, for each row, the first index whose CDF exceeds the
    row's uniform sample. Rows whose CDF never exceeds the sample fall back to
    the last index.
    """
    batch_size, d = probs.shape

    cdf = torch.cumsum(probs, dim=-1)
    idx = torch.searchsorted(cdf.contiguous(), uniform_samples.unsqueeze(-1).contiguous(),
                             right=True).squeeze(-1)
    idx = torch.clamp(idx, max=d - 1)
    return idx.to(torch.int32)
