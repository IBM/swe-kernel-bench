# Upstream legal notices.
# Copyright (c) 2020-2022, NVIDIA CORPORATION.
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

"""Workloads for the KernelSHAP exact-dataset scatter kernel."""

from dataclasses import dataclass
from itertools import combinations

import torch


@dataclass
class Workload:
    name: str
    nrows_exact: int         # number of rows of X handled by the exact kernel (== nblks)
    ncols: int               # number of features
    nrows_background: int    # number of rows of the background matrix
    mask: str = "powerset"   # how the exact rows of X are built: "powerset" | "gtest_two_ones"
    randind: int = 0         # `r` from _get_number_of_exact_random_samples (powerset masks only)


# The performance workload reproduces the mask matrix cuML actually feeds the
# exact kernel: `_powerset(ncols, randind, nsamples_exact, full_powerset=False)`,
# i.e. every subset of size < randind followed immediately by its complement.
#
#   * pr_bench_exact40_c20_bg998 -- the benchmark in the PR description
#     (make_classification n_features=20, train_size=998 background rows,
#     nsamples=100) => _get_number_of_exact_random_samples(20, 100) returns
#     nsamples_exact=40, randind=2: 20 singletons + their 20 complements.
#
# Correctness-coverage workloads use the gtest's {nrows_exact, ncols,
# nrows_background} triples and its "two 1s per row" mask; they are small unit
# test configurations rather than performance cases.
FULL_WORKLOADS = [
    Workload("pr_bench_exact40_c20_bg998",
             nrows_exact=40, ncols=20, nrows_background=998,
             mask="powerset", randind=2),
    Workload("gtest_exact10_c12_bg2",
             nrows_exact=10, ncols=12, nrows_background=2,
             mask="gtest_two_ones"),
    Workload("gtest_exact100_c200_bg10",
             nrows_exact=100, ncols=200, nrows_background=10,
             mask="gtest_two_ones"),
]

QUICK_WORKLOADS = [
    Workload("pr_bench_exact40_c20_bg998",
             nrows_exact=40, ncols=20, nrows_background=998,
             mask="powerset", randind=2),
    Workload("gtest_exact10_c12_bg2",
             nrows_exact=10, ncols=12, nrows_background=2,
             mask="gtest_two_ones"),
]


def _powerset_mask(nrows: int, ncols: int, randind: int) -> torch.Tensor:
    """Port of cuML's _powerset(n, r, nrows, full_powerset=False)."""
    mask = torch.zeros((nrows, ncols), dtype=torch.float32)
    idx = 0
    for size in range(1, randind):
        for c in combinations(range(ncols), size):
            if idx >= nrows:
                return mask
            mask[idx, list(c)] = 1.0
            if idx + 1 < nrows:
                mask[idx + 1] = 1.0 - mask[idx]
                idx += 1
            idx += 1
    return mask


def _gtest_mask(nrows: int, ncols: int) -> torch.Tensor:
    """Port of the gtest exact-X setup: two `1` entries per row."""
    mask = torch.zeros((nrows, ncols), dtype=torch.float32)
    for i in range(nrows):
        for j in range(i, i + 2):
            mask[i, j % ncols] = 1.0
    return mask


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    nrows_exact = workload.nrows_exact
    ncols = workload.ncols
    nrows_background = workload.nrows_background

    # The kernel is a pure scatter of `background` / `observation` values into
    # `dataset`, so the feature values are drawn from the ambient RNG (the
    # driver seeds before each call) the way the real background matrix is a
    # sample of the training data. Values are kept in disjoint ranges so that a
    # mis-indexed read is still visible: observations are large positive,
    # background rows are small and offset per row.
    observation = 1.0e3 + torch.rand(ncols, dtype=torch.float32, device=device)

    row_offsets = torch.arange(nrows_background, device=device,
                               dtype=torch.float32).unsqueeze(1)
    background = (row_offsets
                  + torch.rand((nrows_background, ncols), dtype=torch.float32,
                               device=device))

    if workload.mask == "powerset":
        mask = _powerset_mask(nrows_exact, ncols, workload.randind)
    else:
        mask = _gtest_mask(nrows_exact, ncols)
    X = mask.to(device)

    dataset = torch.zeros(
        (nrows_exact * nrows_background, ncols), dtype=torch.float32, device=device
    )

    return {
        "X": X,
        "background": background,
        "observation": observation,
        "dataset": dataset,
        "nrows_exact": nrows_exact,
        "ncols": ncols,
        "nrows_background": nrows_background,
    }
