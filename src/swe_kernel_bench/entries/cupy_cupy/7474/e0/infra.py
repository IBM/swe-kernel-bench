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

"""Workloads for the exprel ufunc.

Shapes/dtypes and the input construction come from the benchmark script in the
PR description of cupy/cupy#7474:

    dtype_set = ('float32', 'float64')
    n_set = (1000, 100000, 1000000)
    a = scipy.random.random(size=n).astype(dtype) * 0.01

`scipy.special.exprel` (the reference) is real-valued only, so the complex
dtypes the ufunc also declares are not exercised here.
"""

from dataclasses import dataclass

import torch


@dataclass
class Workload:
    name: str
    n: int
    dtype: str


# The full 3x2 grid of the PR's benchmark table (size x dtype).
FULL_WORKLOADS = [
    Workload("n1000_float32", n=1000, dtype="float32"),
    Workload("n1000_float64", n=1000, dtype="float64"),
    Workload("n100000_float32", n=100000, dtype="float32"),
    Workload("n100000_float64", n=100000, dtype="float64"),
    Workload("n1000000_float32", n=1000000, dtype="float32"),
    Workload("n1000000_float64", n=1000000, dtype="float64"),
]

QUICK_WORKLOADS = [
    Workload("n100000_float32", n=100000, dtype="float32"),
    Workload("n100000_float64", n=100000, dtype="float64"),
]

_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    torch_dtype = _DTYPES[workload.dtype]
    # scipy.random.random(size=n).astype(dtype) * 0.01 -> uniform [0, 0.01)
    x = torch.rand(workload.n, device=device, dtype=torch_dtype) * 0.01
    return {"x": x}
