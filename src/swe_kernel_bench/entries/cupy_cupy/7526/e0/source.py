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

"""Backward symmetric starting conditions for a second-order symmetric IIR
filter, built from CuPy elementwise and reshape operations."""

import cupy


def _compute_symiirorder2_bwd_hs(k, cs, rsq, omega):
    cssq = cs * cs
    k = cupy.abs(k)
    rsupk = cupy.power(rsq, k / 2.0)

    if omega == 0.0:
        c0 = (1 + rsq) / ((1 - rsq) * (1 - rsq) * (1 - rsq)) * cssq
        gamma = (1 - rsq) / (1 + rsq)
        return c0 * rsupk * (1 + gamma * k)

    if omega == cupy.pi:
        c0 = (1 + rsq) / ((1 - rsq) * (1 - rsq) * (1 - rsq)) * cssq
        gamma = (1 - rsq) / (1 + rsq) * (1 - 2 * (k % 2))
        return c0 * rsupk * (1 + gamma * k)

    c0 = (cssq * (1.0 + rsq) / (1.0 - rsq) /
          (1 - 2 * rsq * cupy.cos(2 * omega) + rsq * rsq))
    gamma = (1.0 - rsq) / (1.0 + rsq) / cupy.tan(omega)
    return c0 * rsupk * (cupy.cos(omega * k) + gamma * cupy.sin(omega * k))


def source_impl(*, n, cs, rsq, omega, l_off, r_off, precision):
    pos = cupy.arange(0, n + 2, dtype=cs.dtype)

    if (l_off, r_off) == (0, 1):
        diff = _compute_symiirorder2_bwd_hs(pos, cs, rsq, omega)
        diff_mid = cupy.expand_dims(diff[1:-1], -1)
        diff_exp = cupy.broadcast_to(
            diff_mid, (diff_mid.shape[0], 2)).ravel()
        diff_exp = cupy.r_[diff[0], diff_exp, diff[-1]]
        diff_exp = cupy.reshape(diff_exp, (diff.size - 1, 2))

        diff = cupy.sum(diff_exp, -1)
    else:
        diff_pos = cupy.c_[pos + l_off, pos + r_off][:-1]
        diff = _compute_symiirorder2_bwd_hs(diff_pos, cs, rsq, omega)
        diff = diff.sum(axis=-1)

    err = diff * diff
    all_valid = err <= precision
    return diff, all_valid
