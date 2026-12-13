# Upstream legal notices.
# Copyright 2023-2024 SGLang Team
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

"""Fused gated activation: out[..., i] = act(input[..., i]) * input[..., i + d]."""

import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SOURCE = r"""
// The upstream builds compile these kernels without torch's half/bfloat16
// operator restrictions, so the native device types keep their arithmetic and
// conversion operators.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__
#undef __CUDA_NO_BFLOAT16_OPERATORS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_BFLOAT162_OPERATORS__

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/all.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#define SGL_DEVICE __forceinline__ __device__

using fp32_t = float;
using fp16_t = __half;
using bf16_t = __nv_bfloat16;

#if defined(SGL_CUDA_ARCH)
#define SGL_ARCH_HOPPER_OR_GREATER (SGL_CUDA_ARCH >= 900)
#define SGL_ARCH_BLACKWELL_OR_GREATER ((SGL_CUDA_ARCH >= 1000) && (CUDA_VERSION >= 12090))
#else
#define SGL_ARCH_HOPPER_OR_GREATER 0
#define SGL_ARCH_BLACKWELL_OR_GREATER 0
#endif

namespace device {

// Maximum vector size in bytes supported by current architecture.
// Pre-Blackwell: 128-bit (16 bytes); Blackwell or greater: 256-bit (32 bytes)
inline constexpr std::size_t kMaxVecBytes = SGL_ARCH_BLACKWELL_OR_GREATER ? 32 : 16;

// PDL (Programmatic Dependent Launch): wait for the primary kernel.
template <bool kUsePDL>
SGL_DEVICE void PDLWaitPrimary() {
#if SGL_ARCH_HOPPER_OR_GREATER
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
}

// PDL: trigger dependent (secondary) kernel launch.
template <bool kUsePDL>
SGL_DEVICE void PDLTriggerSecondary() {
#if SGL_ARCH_HOPPER_OR_GREATER
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.launch_dependents;" :::);
  }
#endif
}

template <typename T>
SGL_DEVICE T load_as(const void* ptr, int64_t offset = 0) {
  return static_cast<const T*>(ptr)[offset];
}

template <typename T>
SGL_DEVICE void store_as(void* ptr, std::type_identity_t<T> val, int64_t offset = 0) {
  static_cast<T*>(ptr)[offset] = val;
}

namespace details {

template <std::size_t N>
struct uint_trait {};
template <>
struct uint_trait<1> {
  using type = uint8_t;
};
template <>
struct uint_trait<2> {
  using type = uint16_t;
};
template <>
struct uint_trait<4> {
  using type = uint32_t;
};
template <>
struct uint_trait<8> {
  using type = uint64_t;
};

template <typename T>
using sized_int = typename uint_trait<sizeof(T)>::type;

}  // namespace details

template <typename T, std::size_t N>
struct alignas(sizeof(T) * N) AlignedStorage {
  T data[N];
};

// Aligned vector for vectorized memory access on GPU: N elements of type T with
// natural alignment so that a single load/store compiles to a wide transaction.
template <typename T, std::size_t N>
struct AlignedVector {
 private:
  static_assert((N > 0 && (N & (N - 1)) == 0) && sizeof(T) * N <= kMaxVecBytes, "CUDA vector size exceeds arch limit");
  using element_t = typename details::sized_int<T>;
  using storage_t = AlignedStorage<element_t, N>;

 public:
  SGL_DEVICE void load(const void* ptr, int64_t offset = 0) {
    m_storage = reinterpret_cast<const storage_t*>(ptr)[offset];
  }
  SGL_DEVICE void store(void* ptr, int64_t offset = 0) const {
    reinterpret_cast<storage_t*>(ptr)[offset] = m_storage;
  }
  SGL_DEVICE auto operator[](std::size_t idx) -> T& {
    return reinterpret_cast<T*>(&m_storage)[idx];
  }
  SGL_DEVICE auto operator[](std::size_t idx) const -> T {
    return reinterpret_cast<const T*>(&m_storage)[idx];
  }

 private:
  storage_t m_storage;
};

// Element-wise multiply in the native element type (operator* on the CUDA
// half/bfloat16 types, i.e. __hmul / __hmul).
template <typename T>
SGL_DEVICE T mul(T a, T b) {
  if constexpr (std::is_same_v<T, fp16_t>) {
    return __hmul(a, b);
  } else if constexpr (std::is_same_v<T, bf16_t>) {
    return __hmul(a, b);
  } else {
    return a * b;
  }
}

template <typename To, typename From>
SGL_DEVICE To cast(From x) {
  if constexpr (std::is_same_v<To, From>) {
    return x;
  } else if constexpr (std::is_same_v<From, fp16_t>) {
    return static_cast<To>(__half2float(x));
  } else if constexpr (std::is_same_v<From, bf16_t>) {
    return static_cast<To>(__bfloat162float(x));
  } else if constexpr (std::is_same_v<To, fp16_t>) {
    return __float2half_rn(static_cast<float>(x));
  } else if constexpr (std::is_same_v<To, bf16_t>) {
    return __float2bfloat16(static_cast<float>(x));
  } else {
    return static_cast<To>(x);
  }
}

}  // namespace device

namespace host {

template <typename T>
inline constexpr bool dependent_false_v = false;

template <typename T, typename U>
constexpr auto div_ceil(T a, U b) {
  return (a + b - 1) / b;
}

// Kernel launcher with optional PDL.
struct LaunchKernel {
 public:
  explicit LaunchKernel(dim3 grid_dim, dim3 block_dim, cudaStream_t stream, std::size_t dynamic_shared_mem_bytes = 0)
      : m_config(s_make_config(grid_dim, block_dim, stream, dynamic_shared_mem_bytes)) {}

  LaunchKernel(const LaunchKernel&) = delete;
  LaunchKernel& operator=(const LaunchKernel&) = delete;

  auto enable_pdl(bool enabled = true) -> LaunchKernel& {
    if (enabled) {
      m_attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      m_attrs[0].val.programmaticStreamSerializationAllowed = true;
      m_config.numAttrs = 1;
      m_config.attrs = m_attrs;
    } else {
      m_config.numAttrs = 0;
    }
    return *this;
  }

  template <typename T, typename... Args>
  auto operator()(T&& kernel, Args&&... args) const -> void {
    C10_CUDA_CHECK(::cudaLaunchKernelEx(&m_config, kernel, std::forward<Args>(args)...));
  }

 private:
  static auto s_make_config(dim3 grid_dim, dim3 block_dim, cudaStream_t stream, std::size_t smem)
      -> cudaLaunchConfig_t {
    auto config = ::cudaLaunchConfig_t{};
    config.gridDim = grid_dim;
    config.blockDim = block_dim;
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.numAttrs = 0;
    return config;
  }

  cudaLaunchConfig_t m_config;
  cudaLaunchAttribute m_attrs[1];
};

}  // namespace host

namespace {

enum class ActivationKind : uint32_t {
  kSiLU,
  kGELU,
  kGELUTanh,
};

template <typename T, ActivationKind kAct>
SGL_DEVICE T apply_activation(T x) {
  const float x_f32 = device::cast<fp32_t>(x);
  float y_f32 = 0.0f;

  if constexpr (kAct == ActivationKind::kSiLU) {
    y_f32 = x_f32 / (1.0f + expf(-x_f32));
  } else if constexpr (kAct == ActivationKind::kGELU) {
    constexpr auto kSqrt1Over2 = 0.7071067811865475f;
    y_f32 = x_f32 * (0.5f * (1.0f + erff(x_f32 * kSqrt1Over2)));
  } else if constexpr (kAct == ActivationKind::kGELUTanh) {
    constexpr auto kGeluTanhAlpha = 0.044715f;
    constexpr auto kGeluTanhBeta = 0.7978845608028654f;
    const float x_cube = x_f32 * x_f32 * x_f32;
    const float cdf = 0.5f * (1.0f + tanhf(kGeluTanhBeta * (x_f32 + kGeluTanhAlpha * x_cube)));
    y_f32 = x_f32 * cdf;
  } else {
    static_assert(host::dependent_false_v<T>, "unsupported activation kind");
  }

  return device::cast<T>(y_f32);
}

struct ActivationParams {
  const void* __restrict__ input;
  void* __restrict__ out;
  uint32_t hidden_dim;
  uint32_t num_tokens;
};

template <typename T, ActivationKind kAct, bool kUsePDL>
__global__ void act_and_mul_kernel(const __grid_constant__ ActivationParams params) {
  using namespace device;
  constexpr auto kVecSize = kMaxVecBytes / sizeof(T);
  using vec_t = AlignedVector<T, kMaxVecBytes / sizeof(T)>;
  const auto num_vecs = params.hidden_dim / kVecSize;  // per token
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  const auto token_id = tid / num_vecs;

  if (token_id >= params.num_tokens) return;
  const auto offset = tid % num_vecs;
  const auto input_offset = token_id * (num_vecs * 2) + offset;
  const auto output_offset = tid;
  PDLWaitPrimary<kUsePDL>();
  const auto gate = device::load_as<vec_t>(params.input, input_offset);
  const auto up = device::load_as<vec_t>(params.input, input_offset + num_vecs);
  vec_t out;
#pragma unroll
  for (int i = 0; i < kVecSize; ++i) {
    out[i] = device::mul<T>(apply_activation<T, kAct>(gate[i]), up[i]);
  }
  device::store_as<vec_t>(params.out, out, output_offset);
  PDLTriggerSecondary<kUsePDL>();
}

template <typename T, bool kUsePDL>
struct ActivationKernel {
  static constexpr auto kVecSize = device::kMaxVecBytes / sizeof(T);
  static constexpr auto kBlockSize = 256u;

  template <ActivationKind kAct>
  static constexpr auto activation_kernel = act_and_mul_kernel<T, kAct, kUsePDL>;

  static_assert(device::kMaxVecBytes % sizeof(T) == 0, "unsupported data type");
  static void run_activation(at::Tensor& input, at::Tensor& out, const std::string& type) {
    using namespace host;

    const auto num_tokens = static_cast<uint32_t>(out.size(0));
    const auto hidden_size = static_cast<uint32_t>(out.size(1));
    TORCH_CHECK(static_cast<int64_t>(hidden_size) * 2 == input.size(1), "invalid activation dimension");
    TORCH_CHECK(hidden_size % kVecSize == 0, "hidden size must be divisible by vector size");
    const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    const auto kernel = [&]() -> decltype(activation_kernel<ActivationKind::kSiLU>) {
      if (type == "silu") {
        return activation_kernel<ActivationKind::kSiLU>;
      } else if (type == "gelu") {
        return activation_kernel<ActivationKind::kGELU>;
      } else if (type == "gelu_tanh") {
        return activation_kernel<ActivationKind::kGELUTanh>;
      } else {
        TORCH_CHECK(false, "unsupported activation type: ", type);
      }
      return nullptr;
    }();
    // only get once to avoid overhead
    const auto num_total_items = static_cast<uint64_t>(num_tokens) * (hidden_size / kVecSize);
    TORCH_CHECK(num_total_items <= std::numeric_limits<uint32_t>::max(), "too many items for 32-bit indexing");
    const auto num_blocks = div_ceil(static_cast<uint32_t>(num_total_items), kBlockSize);
    const auto params = ActivationParams{
        .input = input.data_ptr(),
        .out = out.data_ptr(),
        .hidden_dim = hidden_size,
        .num_tokens = num_tokens,
    };
    LaunchKernel(num_blocks, kBlockSize, stream).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace

// kUsePDL is a compile-time flag in the JIT build; enabled on Hopper or newer.
constexpr bool kUsePDL = SGL_ARCH_HOPPER_OR_GREATER;

void run_activation(at::Tensor& input, at::Tensor& out, const std::string& type) {
  if (input.scalar_type() == at::ScalarType::Half) {
    ActivationKernel<fp16_t, kUsePDL>::run_activation(input, out, type);
  } else if (input.scalar_type() == at::ScalarType::BFloat16) {
    ActivationKernel<bf16_t, kUsePDL>::run_activation(input, out, type);
  } else if (input.scalar_type() == at::ScalarType::Float) {
    ActivationKernel<fp32_t, kUsePDL>::run_activation(input, out, type);
  } else {
    TORCH_CHECK(false, "unsupported dtype for act_and_mul");
  }
}
"""

_CPP_SOURCE = r"""
void run_activation(at::Tensor& input, at::Tensor& out, const std::string& type);
"""

_module = None


def _build_dir():
    path = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_act"),
        "act_and_mul_jit",
    )
    os.makedirs(path, exist_ok=True)
    return path


def _cuda_arch() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 100 + minor * 10


def _get_module():
    global _module
    if _module is None:
        arch = _cuda_arch()
        _module = load_inline(
            name=f"act_and_mul_jit_sm{arch}",
            cpp_sources=_CPP_SOURCE,
            cuda_sources=_CUDA_SOURCE,
            functions=["run_activation"],
            extra_cflags=["-O3"],
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                f"-DSGL_CUDA_ARCH={arch}",
                "-std=c++20",
            ],
            build_directory=_build_dir(),
            verbose=False,
        )
    return _module


SUPPORTED_ACTIVATIONS = {"silu", "gelu", "gelu_tanh"}


def optimized_impl(*, input: torch.Tensor, op_name: str) -> torch.Tensor:
    assert op_name in SUPPORTED_ACTIVATIONS, f"Unsupported activation: {op_name}"
    module = _get_module()
    out = input.new_empty(*input.shape[:-1], input.shape[-1] // 2)
    input_2d = input.view(-1, input.shape[-1])
    out_2d = out.view(-1, out.shape[-1])
    module.run_activation(input_2d, out_2d, op_name)
    return out
