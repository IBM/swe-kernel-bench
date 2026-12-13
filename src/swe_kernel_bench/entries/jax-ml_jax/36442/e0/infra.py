# Upstream legal notices.
# Copyright 2018 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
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

"""Workloads for batched orgqr: forming Q from packed Householder reflectors."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Workload:
    name: str
    batch: int
    m: int          # rows of each matrix
    n: int          # columns of Q that are formed
    dtype: torch.dtype


# Shapes below are the batched cases exercised by jax tests/linalg_test.py::testQr
# (`(2, 10, 5)`, `(64, 16, 5)`, `(33, 7, 3)`, `(137, 9, 5)`, `(20000, 2, 2)`) plus
# the batch-of-small-matrices benchmarks reported in jax-ml/jax#8542, the issue
# this work fixes: batches of 10000 matrices of 10x10, 64x64 and 96x96. `n` is
# the reduced-mode QR column count min(m, n), which is what orgqr is asked for,
# and every shape satisfies the fast-path guard
# `batch > 1 && m <= 128 && n <= 128`.
FULL_WORKLOADS = [
    Workload("b2_m10_n5_f32", batch=2, m=10, n=5, dtype=torch.float32),
    Workload("b64_m16_n5_f32", batch=64, m=16, n=5, dtype=torch.float32),
    Workload("b33_m7_n3_f32", batch=33, m=7, n=3, dtype=torch.float32),
    Workload("b137_m9_n5_f32", batch=137, m=9, n=5, dtype=torch.float32),
    Workload("b20000_m2_n2_f32", batch=20000, m=2, n=2, dtype=torch.float32),
    Workload("b10000_m10_n10_f32", batch=10000, m=10, n=10, dtype=torch.float32),
    Workload("b10000_m64_n64_f32", batch=10000, m=64, n=64, dtype=torch.float32),
    Workload("b10000_m96_n96_f32", batch=10000, m=96, n=96, dtype=torch.float32),
    Workload("b64_m16_n5_f64", batch=64, m=16, n=5, dtype=torch.float64),
    Workload("b10000_m10_n10_f64", batch=10000, m=10, n=10, dtype=torch.float64),
]

QUICK_WORKLOADS = [
    Workload("b64_m16_n5_f32", batch=64, m=16, n=5, dtype=torch.float32),
    Workload("b10000_m10_n10_f32", batch=10000, m=10, n=10, dtype=torch.float32),
]


def generate_inputs(workload: Workload, device: str = "cuda") -> dict:
    """Produce a real geqrf factorization for each matrix in the batch.

    orgqr consumes the output of geqrf: `a` holds the elementary Householder
    reflectors packed into its lower triangle (column-major within each batch
    element) and `tau` their scaling factors. We build those by running LAPACK's
    geqrf on random matrices, which is exactly the packed convention the vendor
    orgqr and the batched kernel both read.
    """
    from scipy.linalg import lapack

    batch, m, n = workload.batch, workload.m, workload.n
    k = min(m, n)

    np_dtype = np.float32 if workload.dtype == torch.float32 else np.float64
    geqrf = lapack.sgeqrf if workload.dtype == torch.float32 else lapack.dgeqrf

    # Matrices drawn the way jax's tests do (jtu.rand_default -> standard normal).
    mats = np.random.randn(batch, m, n).astype(np_dtype)

    # `a` is stored as (batch, n, m) row-major, which is exactly the column-major
    # m x n layout with lda = m that orgqr expects for each batch element.
    a = np.empty((batch, n, m), dtype=np_dtype)
    tau = np.empty((batch, k), dtype=np_dtype)
    for i in range(batch):
        qr, t, _, _ = geqrf(np.asfortranarray(mats[i]), overwrite_a=1)
        a[i] = qr.T
        tau[i] = t[:k]

    return {
        "a": torch.from_numpy(a).to(device=device),
        "tau": torch.from_numpy(tau).to(device=device),
        "m": m,
        "n": n,
        "k": k,
    }
