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

"""Workloads for the symiirorder2 backward starting-condition computation.

Shapes/dtypes/value ranges follow the benchmark script posted on CuPy PR #7526
(input sizes 5 ... 2_000_000, ``float32``, ``x`` scaled by 0.1, ``omega``
scaled by ``2 * pi``, ``r`` scaled by 0.3, ``precision=0.7049075329431513``)
and the ``omega`` variants covered by
``tests/cupyx_tests/scipy_tests/signal_tests/test_splines.py``.
"""

from dataclasses import dataclass

import cupy


@dataclass
class Workload:
    name: str
    size: int              # length of the filtered signal (``input.size``)
    dtype: str             # 'float32' or 'float64'
    omega_kind: str        # 'random' | 'zero' | 'pi'
    l_off: int             # left offset of the paired ``hs`` evaluation
    r_off: int             # right offset of the paired ``hs`` evaluation
    precision: float = 0.7049075329431513


def _workloads():
    wls = []
    # Sizes taken from the PR benchmark script's ``input_sizes``.
    for size in [1000, 10000, 100000, 500000, 1000000, 2000000]:
        wls.append(Workload(f'y0_f32_n{size}', size=size, dtype='float32',
                            omega_kind='random', l_off=0, r_off=1))
    # The same kernel is also invoked with (l_off, r_off) = (-1, 2) for y1.
    wls.append(Workload('y1_f32_n100000', size=100000, dtype='float32',
                        omega_kind='random', l_off=-1, r_off=2))
    wls.append(Workload('y1_f32_n1000000', size=1000000, dtype='float32',
                        omega_kind='random', l_off=-1, r_off=2))
    # omega == 0 and omega == pi select the other two branches of ``hs``.
    # These variants are parametrized by test_symiirorder2 only under
    # @testing.for_dtypes('d'), whose comment records that f32/f64 differ here,
    # so the pi branch is exercised at float64 as the PR exercises it.
    wls.append(Workload('y0_f32_n1000000_omega_zero', size=1000000,
                        dtype='float32', omega_kind='zero',
                        l_off=0, r_off=1))
    wls.append(Workload('y0_f64_n1000000_omega_pi', size=1000000,
                        dtype='float64', omega_kind='pi', l_off=0, r_off=1))
    # float64 is the dtype the PR's tests exercise.
    wls.append(Workload('y0_f64_n1000000', size=1000000, dtype='float64',
                        omega_kind='random', l_off=0, r_off=1))
    return wls


FULL_WORKLOADS = _workloads()

QUICK_WORKLOADS = [
    Workload('y0_f32_n1000', size=1000, dtype='float32',
             omega_kind='random', l_off=0, r_off=1),
    Workload('y1_f32_n100000', size=100000, dtype='float32',
             omega_kind='random', l_off=-1, r_off=2),
]


def generate_inputs(workload: Workload, device: str = 'cuda') -> dict:
    dtype = cupy.dtype(workload.dtype)

    # ``cupy.testing.shaped_random`` draws uniform [0, scale) values.
    if workload.omega_kind == 'zero':
        omega = cupy.zeros(1, dtype=dtype)[0]
    elif workload.omega_kind == 'pi':
        omega = cupy.asarray(cupy.pi, dtype=dtype)
    else:
        omega = cupy.random.random(1).astype(dtype)[0] * dtype.type(2 * cupy.pi)
    r = cupy.random.random(1).astype(dtype)[0] * dtype.type(0.3)

    rsq = r * r
    cs = cupy.atleast_1d(1 - 2 * r * cupy.cos(omega) + rsq).astype(dtype)

    precision = workload.precision
    precision *= precision

    return {
        'n': workload.size,
        'cs': cs,
        'rsq': cupy.asarray(rsq, dtype),
        'omega': cupy.asarray(omega, dtype),
        'l_off': workload.l_off,
        'r_off': workload.r_off,
        'precision': precision,
    }
