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
# Copyright 2026 The JAX Authors.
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

_KERNEL_SOURCE = r"""
// Applies the product of elementary reflectors from the left (parallelized over
// columns) to c, which is updated in-place. We start by initializing c to the
// identity matrix.
// a, tau, and c_data are all batch-major. The matrices must be
// column major within each batch element.
template <typename T>
__device__ void ProductOfElementaryHouseholderReflectorsSmallBatchedLeftBody(
    int batch, int m, int n, int k, int lda, long long a_stride, const T* a_data,
    const T* tau_data, T* c_data) {
  int batch_idx = blockIdx.x;
  if (batch_idx >= batch) return;

  // Each thread computes a single column of the output matrix (col_idx).
  int col_idx = threadIdx.x;
  if (col_idx >= n) return;

  const T* a = a_data + batch_idx * a_stride;
  const T* tau = tau_data + batch_idx * k;
  T* c = c_data + batch_idx * m * n;  // c is m x n, ldc = m

  for (int r = 0; r < m; ++r) {
    c[r + col_idx * m] = (r == col_idx) ? T(1) : T(0);
  }

  for (int step = 0; step < k; ++step) {
    // H_1...H_k * C applies H_k first (reverse).
    int i = k - 1 - step;

    T t = tau[i];

    // From $H C = C - \tau v (v^H C)$, let the row vector $W = v^H C$.
    // This thread's scalar w is the element W[col], i.e., w = v^H C[:, col].
    // Recall the 'v' vectors are packed into the lower triangle of `a`.
    T w = c[i + col_idx * m];  // Implicit leading `1` coefficient.
    for (int r = i + 1; r < m; ++r) {
      // $w \leftarrow w + \overline{A_{r, i}} C_{r, \text{col}}$
      w = w + a[r + i * lda] * c[r + col_idx * m];
    }

    T t_w = t * w;
    // The outer product update is $C \leftarrow C - \tau v W$, where $W = v^H
    // C$. For a specific column 'col', the update for row $r$ is $C_{r, col}
    // \leftarrow C_{r, col} - t_w v_r$. For $r < i$, $v_r = 0$ (no update). For
    // $r = i$, $v_i = 1$:
    c[i + col_idx * m] = c[i + col_idx * m] - t_w;
    // For $r > i$, $v_r = A_{r, i}$:
    for (int r = i + 1; r < m; ++r) {
      c[r + col_idx * m] = c[r + col_idx * m] - a[r + i * lda] * t_w;
    }
  }
}

extern "C" __global__ void orgqr_small_batched_f32(
    int batch, int m, int n, int k, int lda, long long a_stride,
    const float* a, const float* tau, float* out) {
  ProductOfElementaryHouseholderReflectorsSmallBatchedLeftBody<float>(
      batch, m, n, k, lda, a_stride, a, tau, out);
}

extern "C" __global__ void orgqr_small_batched_f64(
    int batch, int m, int n, int k, int lda, long long a_stride,
    const double* a, const double* tau, double* out) {
  ProductOfElementaryHouseholderReflectorsSmallBatchedLeftBody<double>(
      batch, m, n, k, lda, a_stride, a, tau, out);
}
"""

_MODULE = None


def _as_cupy(t):
    """Zero-copy view of a CUDA torch tensor as a cupy array."""
    return cupy.from_dlpack(t.detach())


def _kernel(dtype):
    global _MODULE
    if _MODULE is None:
        _MODULE = cupy.RawModule(code=_KERNEL_SOURCE, options=("--std=c++14",))
    if dtype == torch.float32:
        return _MODULE.get_function("orgqr_small_batched_f32")
    if dtype == torch.float64:
        return _MODULE.get_function("orgqr_small_batched_f64")
    raise TypeError(f"Unsupported dtype {dtype} in orgqr")


def _orgqr_buffer_size_fn(dtype):
    if dtype == torch.float32:
        return _cusolver.sorgqr_bufferSize, numpy.float32
    if dtype == torch.float64:
        return _cusolver.dorgqr_bufferSize, numpy.float64
    raise TypeError(f"Unsupported dtype {dtype} in orgqr")


def optimized_impl(*, a, tau, m, n, k):
    """Compute the product of elementary Householder reflectors.

    `a` holds the reflectors packed by geqrf (column-major m x n per batch
    element, so shape (batch, n, m)) and `tau` their scaling factors. Returns the
    m x n matrix Q for every element of the batch, in the same layout as `a`.
    """
    batch = a.shape[0]

    out = torch.empty_like(a)

    # Borrow a cusolver handle bound to the stream this call runs on, size the
    # orgqr workspace, then allocate it along with the device-side info scalar.
    # These are set up before the batch/shape branch below is taken, so they are
    # paid for on every call whether or not the batched kernel ends up handling
    # it; the batched kernel itself needs neither buffer.
    handle = _cuda_device.get_cusolver_handle()
    _cusolver.setStream(handle, torch.cuda.current_stream().cuda_stream)

    orgqr_bufferSize, np_dtype = _orgqr_buffer_size_fn(a.dtype)
    lwork = orgqr_bufferSize(handle, m, n, k, out.data_ptr(), m, tau.data_ptr())
    workspace = cupy.empty(lwork, dtype=np_dtype)
    info = cupy.empty(1, dtype=cupy.int32)

    if batch == 0:
        return out

    a_stride = m * n
    threads_per_block = n  # Parallelize over columns

    fn = _kernel(a.dtype)
    args = (
        numpy.int32(batch), numpy.int32(m), numpy.int32(n), numpy.int32(k),
        numpy.int32(m), numpy.int64(a_stride),
        _as_cupy(a), _as_cupy(tau), _as_cupy(out),
    )
    with cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        fn((batch,), (threads_per_block,), args)

    # The scratch buffers stay allocated until here, as they do in the caller
    # this is lifted from, where they outlive the branch that was taken.
    assert workspace is not None and info is not None
    return out
