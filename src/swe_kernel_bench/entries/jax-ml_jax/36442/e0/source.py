# Upstream legal notices.
# Copyright 2024 The JAX Authors.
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

"""orgqr on GPU: form Q from geqrf's packed Householder reflectors."""

import cupy
import numpy
import torch
from cupy_backends.cuda.libs import cusolver as _cusolver
from cupy.cuda import device as _cuda_device


def _orgqr_fns(dtype):
    if dtype == torch.float32:
        return _cusolver.sorgqr_bufferSize, _cusolver.sorgqr, numpy.float32
    if dtype == torch.float64:
        return _cusolver.dorgqr_bufferSize, _cusolver.dorgqr, numpy.float64
    raise TypeError(f"Unsupported dtype {dtype} in orgqr")


def source_impl(*, a, tau, m, n, k):
    """Compute the product of elementary Householder reflectors.

    `a` holds the reflectors packed by geqrf (column-major m x n per batch
    element, so shape (batch, n, m)) and `tau` their scaling factors. Returns the
    m x n matrix Q for every element of the batch, in the same layout as `a`.
    """
    batch = a.shape[0]

    out = torch.empty_like(a)

    # Borrow a cusolver handle bound to the stream this call runs on.
    handle = _cuda_device.get_cusolver_handle()
    _cusolver.setStream(handle, torch.cuda.current_stream().cuda_stream)

    a_data = a.data_ptr()
    tau_data = tau.data_ptr()
    out_data = out.data_ptr()
    itemsize = a.element_size()

    orgqr_bufferSize, orgqr, np_dtype = _orgqr_fns(a.dtype)
    lwork = orgqr_bufferSize(handle, m, n, k, out_data, m, tau_data)
    workspace = cupy.empty(lwork, dtype=np_dtype)
    info = cupy.empty(1, dtype=cupy.int32)

    # orgqr overwrites its input with Q, so copy the packed reflectors across.
    if a_data != out_data:
        out.copy_(a)

    out_step = m * n
    for _ in range(batch):
        orgqr(handle, m, n, k, out_data, m, tau_data,
              workspace.data.ptr, lwork, info.data.ptr)
        out_data += out_step * itemsize
        tau_data += k * itemsize

    return out
