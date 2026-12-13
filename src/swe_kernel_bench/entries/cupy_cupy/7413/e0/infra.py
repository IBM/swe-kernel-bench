# Upstream legal notices.
# Copyright (c) 2015 Preferred Infrastructure, Inc.
# Copyright (c) 2015 Preferred Networks, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# End upstream legal notices.

"""Workloads for the 2D Euclidean distance transform (PBA+).

Shapes come from two places in cupy/cupy#7413:

* the 2D rows of the PR description's benchmark table -- ``256, 256``,
  ``512, 512``, ``2048, 2048`` and ``4096, 4096``;
* the non-square / small shapes exercised by the PR's own test,
  ``tests/cupyx_tests/scipy_tests/ndimage_tests/test_distance_transform.py``
  (``(256, 128)`` with ``sampling=None``).

The input construction is copied from that test's ``_binary_image`` helper::

    rng = cupy.random.default_rng(123)
    x = rng.integers(0, 100, size=shape, dtype=xp.uint8)
    img = x >= pct_true

i.e. a boolean image whose foreground fraction is ``1 - pct_true/100``.  The
test parametrizes ``density`` (``pct_true``) over ``5, 50, 95`` (plus a
``single_point`` case), and the additional-shapes test uses ``2`` and ``98``.
Only the isotropic (``sampling=None``) case is covered here.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    shape: tuple
    density: int  # `pct_true` from the PR test's _binary_image helper


FULL_WORKLOADS = [
    # non-square shape from the PR test (sampling=None case)
    Workload("256x128_d50", shape=(256, 128), density=50),
    # 2D shapes from the PR description's benchmark table
    Workload("256x256_d50", shape=(256, 256), density=50),
    Workload("512x512_d50", shape=(512, 512), density=50),
    Workload("512x512_d98", shape=(512, 512), density=98),
    Workload("2048x2048_d50", shape=(2048, 2048), density=50),
    Workload("2048x2048_d5", shape=(2048, 2048), density=5),
    Workload("4096x4096_d50", shape=(4096, 4096), density=50),
]

QUICK_WORKLOADS = [
    Workload("256x256_d50", shape=(256, 256), density=50),
    Workload("512x512_d98", shape=(512, 512), density=98),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    x = torch.randint(
        0, 100, tuple(workload.shape), device=device, dtype=torch.uint8
    )
    image = x >= workload.density
    return {"image": image}
