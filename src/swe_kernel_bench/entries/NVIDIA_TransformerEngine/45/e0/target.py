# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""RMSNorm forward CUDA kernels."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/ATen.h>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

////////////////////////////////////////////////////////////////////////////////
// Lifted from transformer_engine/common/utils.cuh
////////////////////////////////////////////////////////////////////////////////

constexpr uint32_t THREADS_PER_WARP = 32;

inline __device__ float2 operator+(const float2 &a, const float2 &b) {
    return {a.x + b.x, a.y + b.y};
}

inline __device__ void operator+=(float2 &a, const float2 &b) {
    a.x += b.x;
    a.y += b.y;
}

template <typename T>
struct Sum {
    inline __device__ Sum() {}
    inline __device__ T operator()(const T &a, const T &b) const { return a + b; }
};

template <typename T>
inline __device__ T warp_shuffle_xor(const T &x, uint32_t idx) {
    return __shfl_xor_sync(uint32_t(-1), x, idx);
}

template <>
inline __device__ float2 warp_shuffle_xor<float2>(const float2 &x, uint32_t idx) {
    return {warp_shuffle_xor(x.x, idx), warp_shuffle_xor(x.y, idx)};
}

template <typename T>
inline __device__ T warp_shuffle_down(const T &x, uint32_t idx) {
    return __shfl_down_sync(uint32_t(-1), x, idx);
}

template <>
inline __device__ float2 warp_shuffle_down<float2>(const float2 &x, uint32_t idx) {
    return {warp_shuffle_down(x.x, idx), warp_shuffle_down(x.y, idx)};
}

namespace transformer_engine {

struct uint16 {
    uint4 u;
    uint4 v;
    uint4 s;
    uint4 t;
};

struct uint8 {
    uint4 u;
    uint4 v;
};

template <int BYTES>
struct BytesToType {};

template <>
struct BytesToType<64> {
    using Type = uint16;
};
template <>
struct BytesToType<32> {
    using Type = uint8;
};
template <>
struct BytesToType<16> {
    using Type = uint4;
};
template <>
struct BytesToType<8> {
    using Type = uint64_t;
};
template <>
struct BytesToType<4> {
    using Type = uint32_t;
};
template <>
struct BytesToType<2> {
    using Type = uint16_t;
};
template <>
struct BytesToType<1> {
    using Type = uint8_t;
};

template <typename T>
struct TypeToVec2 {};

template <>
struct TypeToVec2<float> {
    using Type = float2;
};
template <>
struct TypeToVec2<half> {
    using Type = half2;
};
template <>
struct TypeToVec2<nv_bfloat16> {
    using Type = nv_bfloat162;
};

template <int INDEX>
struct Get {
    template <typename T, typename R>
    static inline __device__ R of(const T &vec);
};

template <>
template <typename T, typename R>
inline __device__ R Get<0>::of(const T &vec) {
    return vec.x;
}
template <>
template <typename T, typename R>
inline __device__ R Get<1>::of(const T &vec) {
    return vec.y;
}

template <typename T>
struct Zeros {
    static inline __device__ T get() { return T(0.f); }
};

template <>
struct Zeros<float2> {
    static inline __device__ float2 get() { return make_float2(0.f, 0.f); }
};

template <typename Elt_type, uint32_t NUM_ELT>
struct Vec {
    enum { BYTES = NUM_ELT * sizeof(Elt_type) };

    using Vec_type = typename BytesToType<BYTES>::Type;
    using type = Elt_type;

    using Alias_type = union {
        Vec_type vec;
        Elt_type elt[NUM_ELT];
    };

    Alias_type data;

    template <typename S>
    inline __device__ void to(Vec<S, NUM_ELT> &other) {
#pragma unroll
        for (int it = 0; it < NUM_ELT; it++) {
            other.data.elt[it] = S(this->data.elt[it]);
        }
    }

    template <typename Op>
    inline __device__ void assign(const Op &op) {
#pragma unroll
        for (int it = 0; it < NUM_ELT; it++) {
            this->data.elt[it] = op(it);
        }
    }

    inline __device__ void load_from(const void *base_ptr, size_t idx = 0) {
        this->data.vec = static_cast<const Vec_type *>(base_ptr)[idx];
    }

    inline __device__ void store_to(void *base_ptr, size_t idx = 0) const {
        static_cast<Vec_type *>(base_ptr)[idx] = this->data.vec;
    }

    inline __device__ void load_from_elts(const void *base_ptr, size_t idx = 0,
                                          size_t count = NUM_ELT) {
        const Elt_type *elt_ptr = static_cast<const Elt_type *>(base_ptr) + idx;
        if (count < NUM_ELT || idx % NUM_ELT != 0) {
#pragma unroll
            for (int it = 0; it < NUM_ELT; it++) {
                this->data.elt[it] = (it < count ? elt_ptr[it] : Elt_type(0.f));
            }
        } else {
            this->load_from(elt_ptr);
        }
    }

    inline __device__ void store_to_elts(void *base_ptr, size_t idx = 0,
                                         size_t count = NUM_ELT) const {
        Elt_type *elt_ptr = static_cast<Elt_type *>(base_ptr) + idx;
        if (count < NUM_ELT || idx % NUM_ELT != 0) {
#pragma unroll
            for (int it = 0; it < NUM_ELT; it++) {
                if (it < count) {
                    elt_ptr[it] = this->data.elt[it];
                }
            }
        } else {
            this->store_to(elt_ptr);
        }
    }

    inline __device__ void clear() {
#pragma unroll
        for (int it = 0; it < NUM_ELT; it++) {
            this->data.elt[it] = Elt_type(0.f);
        }
    }
};

struct InterCTASync {
    inline __device__ InterCTASync(int *barrier, int group, int num_groups, int group_size)
        : phase_counter_(0),
          b0_(barrier + group),
          b1_(barrier + group + num_groups),
          group_size_(group_size) {}

    inline __device__ void spin_wait_(int *barrier, int step, int expected) {
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(barrier), "r"(step));
        for (int found = -1; found != expected;) {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(found) : "l"(barrier));
        }
    }

    inline __device__ void sync() {
        int *barrier = phase_counter_ & 0x1 ? b1_ : b0_;
        bool dec = phase_counter_ & 0x2;
        int step = dec ? -1 : 1;
        int expected = dec ? 0 : group_size_;
        phase_counter_ = (phase_counter_ + 1) & 0x3;

        if (threadIdx.x == 0) {
            spin_wait_(barrier, step, expected);
        }
        __syncthreads();
    }

    int phase_counter_;
    int *b0_;
    int *b1_;
    int group_size_;
};

template <typename T, uint32_t CTAS_PER_ROW, uint32_t WARPS_M, uint32_t WARPS_N>
struct Reducer : public Reducer<T, 1, WARPS_M, WARPS_N> {
    using Base = Reducer<T, 1, WARPS_M, WARPS_N>;
    using Type = typename Base::Type;

    enum { SMEM_BYTES = Base::SMEM_BYTES };

    enum { WS_BARRIER_BYTES = 2 * sizeof(int) };
    enum { WS_DATA_BYTES = WARPS_M * CTAS_PER_ROW * sizeof(T) };

    enum {
        WORKSPACE_BYTES_PER_GROUP =
            Base::WORKSPACE_BYTES_PER_GROUP + WS_BARRIER_BYTES + WS_DATA_BYTES
    };

    template <typename Params>
    inline __device__ Reducer(const Params &params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                             uint32_t warp_n, uint32_t lane, void *smem)
        : Base(params, bidm, bidn, warp_m, warp_n, lane, smem),
          inter_cta_(params.barrier, bidm, params.ctas_per_col, CTAS_PER_ROW),
          bidn_(bidn),
          w0_(static_cast<T *>(params.workspace) + (bidm * WARPS_M + warp_m) * CTAS_PER_ROW),
          w1_(w0_ + params.ctas_per_col * WARPS_M * CTAS_PER_ROW) {}

    template <typename Op>
    inline __device__ T allreduce(T data, const Op &op) {
        data = Base::reduce(data, op);
        T *const workspace = inter_cta_.phase_counter_ & 0x1 ? w1_ : w0_;

        if (this->warp_n_ == 0 && this->lane_ == 0) {
            workspace[bidn_] = data;
        }
        inter_cta_.sync();
        static_assert(CTAS_PER_ROW <= 32);
        T total = Zeros<T>::get();
        if (this->lane_ < CTAS_PER_ROW) {
            total = workspace[this->lane_];
        }
        total = Reducer<T, 1, 1, 1>::allreduce_(total, op);

        return total;
    }

    InterCTASync inter_cta_;

    T *const w0_;
    T *const w1_;
    int bidn_;
};

template <typename T, uint32_t WARPS_M>
struct Reducer<T, 1, WARPS_M, 1> {
    using Type = T;
    enum { SMEM_BYTES = 0 };
    enum { WORKSPACE_BYTES_PER_GROUP = 0 };

    enum { THREADS_PER_WARP = 32 };

    template <typename Params>
    inline __device__ Reducer(const Params &params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                             uint32_t warp_n, uint32_t lane, void *smem)
        : warp_n_(warp_n), lane_(lane) {}

    template <typename Op>
    static inline __device__ T allreduce_(T data, const Op &op) {
#pragma unroll
        for (int it = 1; it < THREADS_PER_WARP; it *= 2) {
            data = op(data, warp_shuffle_xor(data, it));
        }
        return data;
    }

    template <typename Op>
    inline __device__ T allreduce(T data, const Op &op) {
        return allreduce_(data, op);
    }

    template <typename Op>
    inline __device__ T reduce(T data, const Op &op) {
#pragma unroll
        for (int it = THREADS_PER_WARP / 2; it > 0; it /= 2) {
            data = op(data, warp_shuffle_down(data, it));
        }
        return data;
    }
    int warp_n_;
    int lane_;
};

template <typename T, uint32_t WARPS_M, uint32_t WARPS_N>
struct Reducer<T, 1, WARPS_M, WARPS_N> : public Reducer<T, 1, WARPS_M, 1> {
    using Base = Reducer<T, 1, WARPS_M, 1>;

    using Type = T;

    enum { SMEM_BYTES = Base::SMEM_BYTES + WARPS_M * WARPS_N * sizeof(T) * 2 };
    enum { WORKSPACE_BYTES_PER_GROUP = 0 };

    enum { THREADS_PER_WARP = 32 };

    template <typename Params>
    inline __device__ Reducer(const Params &params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                             uint32_t warp_n, uint32_t lane, void *smem)
        : Base(params, bidm, bidn, warp_m, warp_n, lane, smem),
          use0_(true),
          smem0_(&(static_cast<T *>(smem)[warp_m * WARPS_N])),
          smem1_(smem0_ + WARPS_M * WARPS_N) {}

    template <typename Op>
    inline __device__ T allreduce(T data, const Op &op) {
        T *const smem = use0_ ? smem0_ : smem1_;
        use0_ = !use0_;
        data = Base::reduce(data, op);
        if (this->lane_ == 0) {
            smem[this->warp_n_] = data;
        }
        __syncthreads();
        T out = Zeros<T>::get();
#pragma unroll
        for (int it = 0; it < WARPS_N; it++) {
            out = op(out, smem[it]);
        }
        return out;
    }

    template <typename Op>
    inline __device__ T reduce(T data, const Op &op) {
        T *const smem = use0_ ? smem0_ : smem1_;
        use0_ = !use0_;
        data = Base::reduce(data, op);
        if (this->lane_ == 0) {
            smem[this->warp_n_] = data;
        }
        __syncthreads();
        T out = Zeros<T>::get();
        if (this->warp_n_ == 0 && this->lane_ == 0) {
#pragma unroll
            for (int it = 0; it < WARPS_N; it++) {
                out = op(out, smem[it]);
            }
        }
        return out;
    }

    T *const smem0_;
    T *const smem1_;
    bool use0_;
};

template <typename T, uint32_t WARPS_M, uint32_t WARPS_N>
struct DynamicReducer : public Reducer<T, 1, WARPS_M, WARPS_N> {
    using Base = Reducer<T, 1, WARPS_M, WARPS_N>;
    using Type = typename Base::Type;

    template <typename Params>
    inline __device__ DynamicReducer(const Params &params, uint32_t bidm, uint32_t bidn,
                                     uint32_t warp_m, uint32_t warp_n, uint32_t lane, void *smem)
        : Base(params, bidm, bidn, warp_m, warp_n, lane, smem),
          inter_cta_(params.barrier, bidm, params.ctas_per_col, params.ctas_per_row),
          bidn_(bidn),
          w0_(static_cast<T *>(params.workspace) +
              (bidm * WARPS_M + warp_m) * params.ctas_per_row),
          w1_(w0_ + params.ctas_per_col * WARPS_M * params.ctas_per_row) {}

    template <typename Op>
    inline __device__ T allreduce(T data, const Op &op) {
        // Trivial case
        if (inter_cta_.group_size_ == 1) {
            return Base::allreduce(data, op);
        }

        data = Base::reduce(data, op);
        T *const workspace = inter_cta_.phase_counter_ & 0x1 ? w1_ : w0_;

        if (this->warp_n_ == 0 && this->lane_ == 0) {
            workspace[bidn_] = data;
        }
        inter_cta_.sync();
        T total = Zeros<T>::get();
        for (int it = this->lane_; it < inter_cta_.group_size_; it += THREADS_PER_WARP) {
            total = op(total, workspace[it]);
        }
        total = Reducer<T, 1, 1, 1>::allreduce_(total, op);

        return total;
    }

    template <typename Op>
    inline __device__ T reduce(T data, const Op &op) {
        return allreduce(data, op);
    }

    InterCTASync inter_cta_;

    T *const w0_;
    T *const w1_;
    int bidn_;
};

template <typename T>
inline __device__ void warp_chan_upd_dynamic(T &m_a, T &m2_a, T &n_a, int num_active) {
    int highest_bit_set = (8 * sizeof(num_active)) - __clz(num_active - 1);

#pragma unroll
    for (int step = (1 << (highest_bit_set - 1)); step > 0; step /= 2) {
        T n_b = warp_shuffle_down(n_a, step);
        T m_b = warp_shuffle_down(m_a, step);
        T m2_b = warp_shuffle_down(m2_a, step);

        const T n_ab = n_a + n_b;
        const T rn_ab = 1.f / n_ab;
        const T delta = m_a - m_b;
        const float m2_ab = m2_a + m2_b + delta * delta * n_a * n_b * rn_ab;
        const float m_ab = (n_a * m_a + n_b * m_b) * rn_ab;

        n_a = n_ab;
        m_a = m_ab;
        m2_a = m2_ab;
    }
    m_a = __shfl_sync(uint32_t(-1), m_a, 0);
    m2_a = __shfl_sync(uint32_t(-1), m2_a, 0);
}

template <typename T, uint32_t CTAS_PER_ROW, uint32_t WARPS_M, uint32_t WARPS_N>
struct Stats {
    using BlockStats = Stats<T, 1, WARPS_M, WARPS_N>;
    using stats_t = typename BlockStats::stats_t;

    enum { SMEM_BYTES = BlockStats::SMEM_BYTES };

    template <typename Params>
    inline __device__ Stats(const Params &params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                           uint32_t warp_n, uint32_t lane, void *smem)
        : inter_cta_(params.barrier, bidm, params.ctas_per_col, CTAS_PER_ROW),
          block_stats_(params, bidm, bidn, warp_m, warp_n, lane, smem),
          bidn_(bidn),
          w0_(static_cast<stats_t *>(params.workspace) + (bidm * WARPS_M + warp_m) * CTAS_PER_ROW),
          w1_(w0_ + params.ctas_per_col * WARPS_M * CTAS_PER_ROW),
          warp_n_(warp_n),
          lane_(lane) {}

    template <uint32_t N>
    inline __device__ stats_t compute(const T (&elts)[N], const T rn) {
        constexpr T ELTS_PER_ROW_PER_CTA = N * WARPS_N * THREADS_PER_WARP;
        constexpr T block_rn = 1.f / T(ELTS_PER_ROW_PER_CTA);
        stats_t block_stats = block_stats_.compute(elts, block_rn);

        stats_t *const workspace = inter_cta_.phase_counter_ & 0x1 ? w1_ : w0_;

        if (warp_n_ == 0 && lane_ == 0) {
            workspace[bidn_] = block_stats;
        }

        inter_cta_.sync();

        T n = Zeros<T>::get();
        T m = Zeros<T>::get();
        T m2 = Zeros<T>::get();

        static_assert(CTAS_PER_ROW <= 32);

        if (lane_ < CTAS_PER_ROW) {
            stats_t result = workspace[lane_];
            n = ELTS_PER_ROW_PER_CTA;
            m = transformer_engine::Get<0>::of<stats_t, T>(result);
            m2 = transformer_engine::Get<1>::of<stats_t, T>(result);
        }

        warp_chan_upd_dynamic(m, m2, n, CTAS_PER_ROW);

        return {m, m2};
    }

    InterCTASync inter_cta_;
    BlockStats block_stats_;

    stats_t *const w0_;
    stats_t *const w1_;
    int bidn_;
    int warp_n_;
    int lane_;
};

template <typename T, uint32_t WARPS_M, uint32_t WARPS_N>
struct Stats<T, 1, WARPS_M, WARPS_N> {
    using WarpStats = Stats<T, 1, WARPS_M, 1>;
    using stats_t = typename WarpStats::stats_t;

    enum { SMEM_BYTES = WARPS_M * WARPS_N * sizeof(stats_t) * 2 };

    template <typename Params>
    inline __device__ Stats(const Params &params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                           uint32_t warp_n, uint32_t lane, void *smem)
        : warp_stats_(params, bidm, bidn, warp_m, warp_n, lane, smem), use0_(true) {
        smem0_ = static_cast<stats_t *>(smem) + warp_m * WARPS_N;
        smem1_ = smem0_ + WARPS_M * WARPS_N;
    }

    template <uint32_t N>
    inline __device__ stats_t compute(const T (&elts)[N], const T rn) {
        stats_t *smem = use0_ ? smem0_ : smem1_;
        use0_ = !use0_;
        constexpr T warp_rn = 1.f / T(N * THREADS_PER_WARP);
        stats_t warp_stats = warp_stats_.compute(elts, warp_rn);

        const auto warp_n = warp_stats_.reducer_.warp_n_;
        const auto lane = warp_stats_.reducer_.lane_;
        if (lane == 0) {
            smem[warp_n] = warp_stats;
        }
        __syncthreads();

        T n = Zeros<T>::get();
        T m = Zeros<T>::get();
        T m2 = Zeros<T>::get();

        static_assert(WARPS_N <= 32);
        if (lane < WARPS_N) {
            stats_t result = smem[lane];
            n = N * THREADS_PER_WARP;
            m = transformer_engine::Get<0>::of<stats_t, T>(result);
            m2 = transformer_engine::Get<1>::of<stats_t, T>(result);
        }

        warp_chan_upd_dynamic(m, m2, n, WARPS_N);

        return {m, m2};
    }
    WarpStats warp_stats_;
    stats_t *smem0_;
    stats_t *smem1_;
    bool use0_;
};

template <typename T, uint32_t WARPS_M>
struct Stats<T, 1, WARPS_M, 1> {
    using stats_t = typename TypeToVec2<T>::Type;
    using Reducer = Reducer<T, 1, WARPS_M, 1>;

    enum { SMEM_BYTES = 0 };

    template <typename Params>
    inline __device__ Stats(const Params &params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                           uint32_t warp_n, uint32_t lane, void *smem)
        : reducer_(params, bidm, bidn, warp_m, warp_n, lane, smem) {}

    template <uint32_t N>
    inline __device__ stats_t compute(const T (&elts)[N], const T rn) {
        auto sum = Sum<T>();

        T m = Zeros<T>::get();
#pragma unroll
        for (int it = 0; it < N; it++) {
            m += elts[it];
        }
        m = reducer_.allreduce(m, sum) * rn;

        T m2 = Zeros<T>::get();
#pragma unroll
        for (int it = 0; it < N; it++) {
            T diff = (elts[it] - m);
            m2 += diff * diff;
        }
        m2 = reducer_.allreduce(m2, sum);

        return {m, m2};
    }

    Reducer reducer_;
};

template <int num_elems>
__device__ __forceinline__ float warp_reduce_max(const float m) {
    float tmp = m;
#pragma unroll
    for (int delta = num_elems / 2; delta > 0; delta /= 2) {
        const float other_m = __shfl_down_sync(0xFFFFFFFF, tmp, delta);
        __builtin_assume(tmp >= 0);
        __builtin_assume(other_m >= 0);
        tmp = fmaxf(tmp, other_m);
    }
    return tmp;
}

template <int num_warps, typename compute_t>
__device__ __forceinline__ compute_t reduce_max(const compute_t m, const int warpid) {
    __shared__ float staging[num_warps];
    constexpr int warp_size = 32;
    const float my_max = m;
    const float my_warp_max = warp_reduce_max<warp_size>(my_max);
    if (threadIdx.x % 32 == 0) {
        staging[warpid] = my_warp_max;
    }
    __syncthreads();
    compute_t result = 0;
    if (warpid == 0) {
        const float my_max = threadIdx.x < num_warps ? staging[threadIdx.x] : 0;
        result = warp_reduce_max<num_warps>(my_max);
    }
    return result;
}

__device__ __forceinline__ void atomicMaxFloat(float *addr, const float value) {
    atomicMax(reinterpret_cast<int *>(addr), __float_as_int(value));
}

template <typename T>
__device__ __forceinline__ void reciprocal(T *value_inv, const T value) {
    *value_inv = 1 / value;
}

}  // namespace transformer_engine

////////////////////////////////////////////////////////////////////////////////
// Lifted from transformer_engine/common/layer_norm/ln.h
////////////////////////////////////////////////////////////////////////////////

namespace transformer_engine {
namespace layer_norm {

template <typename Params>
struct LaunchParams {
    size_t workspace_bytes;
    size_t barrier_size;

    int multiprocessorCount;
    cudaStream_t stream;

    Params params;
};

struct ParamsBase {
    ParamsBase()
        : ctas_per_col(0),
          ctas_per_row(0),
          rows(0),
          cols(0),
          x(nullptr),
          mu(nullptr),
          rs(nullptr),
          gamma(nullptr),
          workspace(nullptr),
          barrier(nullptr) {}

    int ctas_per_col;
    int ctas_per_row;

    int rows;
    int cols;

    void *x;
    void *mu;
    void *rs;
    void *gamma;

    void *workspace;

    int *barrier;
};

struct FwdParams : public ParamsBase {
    FwdParams()
        : ParamsBase(),
          z(nullptr),
          beta(nullptr),
          epsilon(0.f),
          scale(nullptr),
          scale_inv(nullptr),
          amax(nullptr),
          fp8_out(false) {}

    void *z;
    void *beta;
    float epsilon;

    void *scale;
    void *scale_inv;
    void *amax;

    bool fp8_out;
};

////////////////////////////////////////////////////////////////////////////////
// Lifted from transformer_engine/common/layer_norm/ln_kernel_traits.h
////////////////////////////////////////////////////////////////////////////////

template <uint32_t HIDDEN_SIZE_, typename weight_t_, typename input_t_, typename output_t_,
          typename compute_t_, typename index_t_, uint32_t THREADS_PER_CTA_>
struct Kernel_traits_base {
    using weight_t = weight_t_;
    using input_t = input_t_;
    using output_t = output_t_;
    using compute_t = compute_t_;
    using index_t = index_t_;

    enum { HIDDEN_SIZE = HIDDEN_SIZE_ };
    enum { THREADS_PER_CTA = THREADS_PER_CTA_ };
    enum { THREADS_PER_WARP = 32 };
};

template <typename weight_t_, typename input_t_, typename output_t_, typename compute_t_,
          typename index_t_, uint32_t HIDDEN_SIZE_, uint32_t CTAS_PER_ROW_, uint32_t WARPS_M_,
          uint32_t WARPS_N_, uint32_t BYTES_PER_LDG_ = 16,
          typename Base = Kernel_traits_base<HIDDEN_SIZE_, weight_t_, input_t_, output_t_,
                                             compute_t_, index_t_,
                                             WARPS_M_ * WARPS_N_ * THREADS_PER_WARP> >
struct Kernel_traits : public Base {
    using input_t = typename Base::input_t;
    using weight_t = typename Base::weight_t;
    using compute_t = typename Base::compute_t;
    using output_t = typename Base::output_t;
    using index_t = typename Base::index_t;

    enum { CTAS_PER_ROW = CTAS_PER_ROW_ };
    enum { WARPS_M = WARPS_M_ };
    enum { WARPS_N = WARPS_N_ };
    enum { COLS = HIDDEN_SIZE_ };
    enum { HIDDEN_SIZE = HIDDEN_SIZE_ };
    enum { BYTES_PER_LDG = BYTES_PER_LDG_ };
    enum { NUM_ELTS = BYTES_PER_LDG / sizeof(input_t) };

    enum { THREADS_PER_ROW = WARPS_N * THREADS_PER_WARP };
    enum { THREADS_PER_CTA = WARPS_M * THREADS_PER_ROW };
    enum { ROWS_PER_CTA = WARPS_M };

    enum { BYTES_PER_ROW = COLS * sizeof(input_t) };
    enum { BYTES_PER_ROW_PER_CTA = THREADS_PER_ROW * BYTES_PER_LDG };
    enum { SMEM_BYTES_WGRAD = CTAS_PER_ROW > 1 ? 0 : ROWS_PER_CTA * COLS * sizeof(compute_t) };
    static_assert(WARPS_M == 1 || CTAS_PER_ROW == 1);

    using reduce_t = typename transformer_engine::TypeToVec2<compute_t>::Type;
    using Reducer = transformer_engine::Reducer<reduce_t, CTAS_PER_ROW, WARPS_M, WARPS_N>;

    enum { SMEM_BYTES_DGRAD = Reducer::SMEM_BYTES };
    enum { SMEM_BYTES = SMEM_BYTES_DGRAD + SMEM_BYTES_WGRAD };

    using Ivec = transformer_engine::Vec<input_t, NUM_ELTS>;
    using Ovec = transformer_engine::Vec<output_t, NUM_ELTS>;
    using Wvec = transformer_engine::Vec<weight_t, NUM_ELTS>;
    using Cvec = transformer_engine::Vec<compute_t, NUM_ELTS>;
    enum { ELTS_PER_LDG = BYTES_PER_LDG / sizeof(input_t) };

    static_assert(sizeof(input_t) >= sizeof(output_t));
    static_assert(sizeof(input_t) >= sizeof(weight_t));
    enum { VEC_COLS_PER_LDG = CTAS_PER_ROW * THREADS_PER_ROW };
    enum { VEC_COLS = COLS / ELTS_PER_LDG };
    enum { LDGS = VEC_COLS / VEC_COLS_PER_LDG };
    static_assert(LDGS * VEC_COLS_PER_LDG == VEC_COLS);

    using Stats = transformer_engine::Stats<compute_t, CTAS_PER_ROW, WARPS_M, WARPS_N>;
    enum { SMEM_BYTES_FWD = Stats::SMEM_BYTES };
};

}  // namespace layer_norm

////////////////////////////////////////////////////////////////////////////////
// Lifted from transformer_engine/common/rmsnorm/rmsnorm.h and
// rmsnorm_kernel_traits.h
////////////////////////////////////////////////////////////////////////////////

namespace rmsnorm {

template <typename Params>
struct LaunchParams : public transformer_engine::layer_norm::LaunchParams<Params> {};
struct FwdParams : public transformer_engine::layer_norm::FwdParams {};

template <typename weight_t_, typename input_t_, typename output_t_, typename compute_t_,
          typename index_t_, uint32_t HIDDEN_SIZE_, uint32_t CTAS_PER_ROW_, uint32_t WARPS_M_,
          uint32_t WARPS_N_, uint32_t BYTES_PER_LDG_ = 16,
          typename Base = layer_norm::Kernel_traits<weight_t_, input_t_, output_t_, compute_t_,
                                                    index_t_, HIDDEN_SIZE_, CTAS_PER_ROW_, WARPS_M_,
                                                    WARPS_N_, BYTES_PER_LDG_> >
struct Kernel_traits : public Base {};

using FwdFunction = std::function<void(LaunchParams<FwdParams> &, const bool)>;
using FunctionKey = uint64_t;
using FwdTunedRegistry = std::unordered_map<FunctionKey, FwdFunction>;
using FwdGeneralRegistry = std::unordered_map<FunctionKey, std::map<uint64_t, FwdFunction>>;

FwdTunedRegistry FWD_TUNED_FUNCS;
FwdGeneralRegistry FWD_GENERAL_FUNCS;

////////////////////////////////////////////////////////////////////////////////
// Lifted from transformer_engine/common/rmsnorm/rmsnorm_fwd_kernels.cuh
////////////////////////////////////////////////////////////////////////////////

using namespace transformer_engine;

template <typename Ktraits>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_fwd_tuned_kernel(
    FwdParams params) {
    enum { ROWS_PER_CTA = Ktraits::ROWS_PER_CTA };
    enum { WARPS_N = Ktraits::WARPS_N };
    enum { WARPS_M = Ktraits::WARPS_M };
    enum { THREADS_PER_ROW = Ktraits::THREADS_PER_ROW };
    enum { VEC_COLS_PER_LDG = Ktraits::VEC_COLS_PER_LDG };
    enum { BYTES_PER_ROW = Ktraits::BYTES_PER_ROW };
    enum { LDGS = Ktraits::LDGS };
    enum { NUM_ELTS = Ktraits::NUM_ELTS };
    enum { CTAS_PER_ROW = Ktraits::CTAS_PER_ROW };

    using output_t = typename Ktraits::output_t;
    using index_t = typename Ktraits::index_t;
    using compute_t = typename Ktraits::compute_t;
    using Ivec = typename Ktraits::Ivec;
    using Ovec = typename Ktraits::Ovec;
    using Wvec = typename Ktraits::Wvec;

    using Stats = typename Ktraits::Stats;
    using stats_t = typename Stats::stats_t;

    extern __shared__ char smem_[];

    const index_t tidx = threadIdx.x;
    const index_t bidn = blockIdx.x % CTAS_PER_ROW;
    const index_t bidm = blockIdx.x / CTAS_PER_ROW;
    const index_t lane = tidx % THREADS_PER_WARP;
    const index_t warp = tidx / THREADS_PER_WARP;
    const index_t warp_m = warp / WARPS_N;
    const index_t warp_n = warp % WARPS_N;

    const index_t r = bidm * ROWS_PER_CTA + warp_m;
    const index_t c = bidn * THREADS_PER_ROW + warp_n * THREADS_PER_WARP + lane;

    Stats stats(params, bidm, bidn, warp_m, warp_n, lane, smem_);

    compute_t *rs_ptr = static_cast<compute_t *>(params.rs);

    Wvec gamma[LDGS];
    index_t idx = c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
        gamma[it].load_from(params.gamma, idx);
        idx += VEC_COLS_PER_LDG;
    }

    constexpr compute_t rn = 1.f / compute_t(Ktraits::COLS);

    compute_t scale;
    if (params.fp8_out) {
        scale = *reinterpret_cast<compute_t *>(params.scale);
    }
    compute_t amax = 0;

    for (int row = r; row < params.rows; row += params.ctas_per_col * ROWS_PER_CTA) {
        Ivec x[LDGS];
        index_t idx = row * Ktraits::VEC_COLS + c;
        compute_t xf[LDGS * NUM_ELTS];
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
            x[it].load_from(params.x, idx);
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                compute_t x_ij = compute_t(x[it].data.elt[jt]);
                xf[it * NUM_ELTS + jt] = x_ij;
            }
            idx += VEC_COLS_PER_LDG;
        }

        stats_t s = stats.compute(xf, rn);

        compute_t mu = Get<0>::of<stats_t, compute_t>(s);
        compute_t m2 = Get<1>::of<stats_t, compute_t>(s);
        // reciprocal of root mean square
        // we could optimize here to count mean square directly
        compute_t rs = rsqrtf(rn * m2 + mu * mu + params.epsilon);

        if (bidn == 0 && warp_n == 0 && lane == 0) {
            rs_ptr[row] = rs;
        }

        Ovec z[LDGS];
        idx = row * Ktraits::VEC_COLS + c;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                compute_t y_ij = rs * (xf[it * NUM_ELTS + jt]);
                compute_t g_ij = gamma[it].data.elt[jt];
                compute_t temp_output = g_ij * y_ij;

                if (params.fp8_out) {
                    __builtin_assume(amax >= 0);
                    amax = fmaxf(amax, fabsf(temp_output));
                    temp_output = temp_output * scale;
                }

                z[it].data.elt[jt] = output_t(temp_output);
            }
            z[it].store_to(params.z, idx);
            idx += VEC_COLS_PER_LDG;
        }
    }
    if (params.fp8_out) {
        amax = reduce_max<WARPS_M * WARPS_N>(amax, warp);
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            static_assert(std::is_same<compute_t, float>::value);
            atomicMaxFloat(reinterpret_cast<compute_t *>(params.amax), amax);
            reciprocal<compute_t>(reinterpret_cast<compute_t *>(params.scale_inv), scale);
        }
    }
}

template <typename Ktraits>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_fwd_general_kernel(
    FwdParams params) {
    enum { LDGS = Ktraits::LDGS };
    enum { NUM_ELTS = Ktraits::NUM_ELTS };
    enum { WARPS_M = Ktraits::WARPS_M };
    enum { WARPS_N = Ktraits::WARPS_N };

    using input_t = typename Ktraits::input_t;
    using weight_t = typename Ktraits::weight_t;
    using output_t = typename Ktraits::output_t;
    using index_t = typename Ktraits::index_t;
    using compute_t = typename Ktraits::compute_t;
    using Ivec = typename Ktraits::Ivec;
    using Ovec = typename Ktraits::Ovec;
    using Wvec = typename Ktraits::Wvec;
    using Cvec = typename Ktraits::Cvec;

    const index_t tidx = threadIdx.x;
    const index_t lane = tidx % THREADS_PER_WARP;
    const index_t warp = tidx / THREADS_PER_WARP;
    const index_t warp_m = warp / WARPS_N;
    const index_t warp_n = warp % WARPS_N;

    const index_t bdimm = WARPS_M;
    const index_t bdimn = WARPS_N * THREADS_PER_WARP;
    const index_t bidm = blockIdx.x / params.ctas_per_row;
    const index_t bidn = blockIdx.x % params.ctas_per_row;

    const index_t gdimm = bdimm * params.ctas_per_col;
    const index_t gdimn = bdimn * params.ctas_per_row;
    const index_t gidm = bidm * bdimm + warp_m;
    const index_t gidn =
        (bidn * THREADS_PER_WARP + warp_n * params.ctas_per_row * THREADS_PER_WARP +
         lane);  // Order threads by warp x cta x lane

    // Objects for stats reductions
    using Reducer = DynamicReducer<compute_t, WARPS_M, WARPS_N>;
    constexpr int SMEM_BYTES = Reducer::SMEM_BYTES > 0 ? Reducer::SMEM_BYTES : 1;
    __shared__ char smem_[SMEM_BYTES];
    Reducer reducer(params, bidm, bidn, warp_m, warp_n, lane, smem_);
    Sum<compute_t> sum;
    const compute_t rn = 1.f / static_cast<compute_t>(params.cols);

    // Load weights
    Cvec gamma[LDGS];

#pragma unroll
    for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && col < params.cols;
         it++, col += gdimn * NUM_ELTS) {
        Wvec gamma_in;
        gamma_in.load_from_elts(params.gamma, col, params.cols - col);
        gamma_in.to(gamma[it]);
    }

    // fp8 factors
    compute_t scale;
    if (params.fp8_out) {
        scale = *reinterpret_cast<compute_t *>(params.scale);
    }
    compute_t amax = 0;

    for (int cta_row = bidm * bdimm; cta_row < params.rows; cta_row += gdimm) {
        const int row = cta_row + warp_m;

        // Load input
        Cvec x[LDGS];
#pragma unroll
        for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
             it++, col += gdimn * NUM_ELTS) {
            Ivec x_in;
            x_in.load_from_elts(params.x, row * params.cols + col, params.cols - col);
            x_in.to(x[it]);
        }

        // Compute variance
        compute_t sqsigma = 0.f;
#pragma unroll
        for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
             it++, col += gdimn * NUM_ELTS) {
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                if (col + jt < params.cols) {
                    compute_t diff = x[it].data.elt[jt];
                    sqsigma += diff * diff;
                }
            }
        }
        sqsigma = reducer.allreduce(sqsigma, sum) * rn;
        compute_t rs = rsqrtf(sqsigma + params.epsilon);

        // Write statistics
        if (gidn == 0 && row < params.rows) {
            compute_t *rs_ptr = static_cast<compute_t *>(params.rs);
            rs_ptr[row] = rs;
        }

// Compute output
#pragma unroll
        for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
             it++, col += gdimn * NUM_ELTS) {
            // Compute output values
            Cvec z;
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                compute_t y_ij = rs * (x[it].data.elt[jt]);
                compute_t g_ij = gamma[it].data.elt[jt];
                z.data.elt[jt] = g_ij * y_ij;
            }

            // Apply fp8 factors
            if (params.fp8_out) {
#pragma unroll
                for (int jt = 0; jt < NUM_ELTS; jt++) {
                    if (col + jt < params.cols) {
                        compute_t z_ij = z.data.elt[jt];
                        __builtin_assume(amax >= 0);
                        amax = fmaxf(amax, fabsf(z_ij));
                        z.data.elt[jt] = z_ij * scale;
                    }
                }
            }

            // Store output
            Ovec z_out;
            z.to(z_out);
            z_out.store_to_elts(params.z, row * params.cols + col, params.cols - col);
        }
    }

    // Finalize fp8 factors
    if (params.fp8_out) {
        amax = reduce_max<WARPS_M * WARPS_N>(amax, warp);
        if (threadIdx.x == 0) {
            static_assert(std::is_same<compute_t, float>::value);
            atomicMaxFloat(reinterpret_cast<compute_t *>(params.amax), amax);
            reciprocal<compute_t>(reinterpret_cast<compute_t *>(params.scale_inv), scale);
        }
    }
}

////////////////////////////////////////////////////////////////////////////////
// Lifted from transformer_engine/common/rmsnorm/rmsnorm_fwd_cuda_kernel.cu
////////////////////////////////////////////////////////////////////////////////

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int CTAS_PER_ROW, int WARPS_M, int WARPS_N,
          int BYTES_PER_LDG>
void launch_tuned_(LaunchParams<FwdParams> &launch_params, const bool configure_params) {
    using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t,
                                        HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG>;
    auto kernel = &rmsnorm_fwd_tuned_kernel<Kernel_traits>;

    if (configure_params) {
        int ctas_per_sm;
        cudaError status_ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES_FWD);
        launch_params.params.ctas_per_row = CTAS_PER_ROW;
        launch_params.params.ctas_per_col =
            launch_params.multiprocessorCount * ctas_per_sm / launch_params.params.ctas_per_row;
        launch_params.barrier_size = 0;
        launch_params.workspace_bytes = 0;
        if (Kernel_traits::CTAS_PER_ROW > 1) {
            launch_params.barrier_size = 2 * launch_params.params.ctas_per_col;
            launch_params.workspace_bytes = launch_params.params.ctas_per_col *
                                            Kernel_traits::WARPS_M * Kernel_traits::CTAS_PER_ROW *
                                            sizeof(typename Kernel_traits::Stats::stats_t) * 2;
        }
        return;
    }

    if (Kernel_traits::SMEM_BYTES_FWD >= 48 * 1024) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             Kernel_traits::SMEM_BYTES_FWD);
    }
    auto stream = launch_params.stream;
    auto ctas_per_col = launch_params.params.ctas_per_col;
    auto ctas_per_row = launch_params.params.ctas_per_row;

    if (ctas_per_row == 1) {
        kernel<<<ctas_per_col, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES_FWD,
                 stream>>>(launch_params.params);
    } else {
        dim3 grid(ctas_per_row * ctas_per_col);
        dim3 block(Kernel_traits::THREADS_PER_CTA);
        void *params_ = reinterpret_cast<void *>(&launch_params.params);
        cudaLaunchCooperativeKernel((void *)kernel, grid, block, (void **)&params_,
                                    Kernel_traits::SMEM_BYTES_FWD, stream);
    }
}

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int WARPS_M, int WARPS_N, int BYTES_PER_LDG>
void launch_general_(LaunchParams<FwdParams> &launch_params, const bool configure_params) {
    using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t,
                                        HIDDEN_SIZE, 1, WARPS_M, WARPS_N, BYTES_PER_LDG>;
    auto kernel = &rmsnorm_fwd_general_kernel<Kernel_traits>;
    auto ceil_div = [](int x, int y) -> int { return (x + y - 1) / y; };

    // Configure kernel params
    const int rows = launch_params.params.rows;
    const int cols = launch_params.params.cols;
    int ctas_per_col = launch_params.params.ctas_per_col;
    int ctas_per_row = launch_params.params.ctas_per_row;
    if (configure_params) {
        int ctas_per_sm;
        cudaError status_ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, 0);
        const int max_ctas = launch_params.multiprocessorCount * ctas_per_sm;
        ctas_per_row = ceil_div(cols, HIDDEN_SIZE);
        ctas_per_col = std::min(ceil_div(rows, WARPS_M), max_ctas / ctas_per_row);
        launch_params.params.ctas_per_row = ctas_per_row;
        launch_params.params.ctas_per_col = ctas_per_col;

        launch_params.barrier_size = 0;
        launch_params.workspace_bytes = 0;
        if (launch_params.params.ctas_per_row > 1) {
            launch_params.barrier_size = 2 * ctas_per_col;
            launch_params.workspace_bytes =
                (ctas_per_col * WARPS_M * ctas_per_row * sizeof(compute_t) * 2);
        }
        return;
    }

    // Launch kernel
    auto stream = launch_params.stream;
    dim3 grid(ctas_per_row * ctas_per_col);
    dim3 block(Kernel_traits::THREADS_PER_CTA);
    if (ctas_per_row == 1) {
        kernel<<<grid, block, 0, stream>>>(launch_params.params);
    } else {
        void *params_ = reinterpret_cast<void *>(&launch_params.params);
        cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), grid, block,
                                    reinterpret_cast<void **>(&params_), 0, stream);
    }
}

////////////////////////////////////////////////////////////////////////////////
// Registration. Mirrors REGISTER_FWD_TUNED_LAUNCHER /
// REGISTER_FWD_GENERAL_LAUNCHER.
////////////////////////////////////////////////////////////////////////////////

using fp32 = float;
using fp16 = half;
using bf16 = nv_bfloat16;
using fp8e4m3 = __nv_fp8_e4m3;

// Key construction follows layer_norm::Types2Key / get_key: the type triple is
// packed into the high bits and the hidden size into the low bits.
template <typename T>
struct TypeId {};
template <>
struct TypeId<fp16> {
    constexpr static uint32_t Value = 0;
};
template <>
struct TypeId<bf16> {
    constexpr static uint32_t Value = 1;
};
template <>
struct TypeId<fp32> {
    constexpr static uint32_t Value = 2;
};
template <>
struct TypeId<fp8e4m3> {
    constexpr static uint32_t Value = 3;
};

template <typename T, int S>
struct Type2Key {
    constexpr static uint32_t Value = TypeId<T>::Value << S;
};

template <typename T>
struct WeightType2Key : public Type2Key<T, 0> {};
template <typename T>
struct InputType2Key : public Type2Key<T, 2> {};
template <typename T>
struct OutputType2Key : public Type2Key<T, 4> {};
template <typename T>
struct ComputeType2Key : public Type2Key<T, 6> {};

template <typename W, typename I, typename O, typename C>
struct Types2Key {
    constexpr static uint32_t Value = WeightType2Key<W>::Value | InputType2Key<I>::Value |
                                      OutputType2Key<O>::Value | ComputeType2Key<C>::Value;
    constexpr static inline uint64_t get(const uint64_t hidden_size) {
        constexpr uint64_t type_key = Value;
        return (type_key << 32) | hidden_size;
    }
};

template <typename W, typename I, typename O, typename C, uint64_t HIDDEN_SIZE>
struct FwdTunedRegistrar {
    explicit FwdTunedRegistrar(FwdFunction f) {
        uint64_t key = Types2Key<W, I, O, C>::get(HIDDEN_SIZE);
        FWD_TUNED_FUNCS.insert({key, f});
    }
};

template <typename W, typename I, typename O, typename C, uint64_t HIDDEN_SIZE>
struct FwdGeneralRegistrar {
    explicit FwdGeneralRegistrar(FwdFunction f) {
        uint64_t key = Types2Key<W, I, O, C>::get(0);
        FWD_GENERAL_FUNCS[key].insert({HIDDEN_SIZE, f});
    }
};

#define REGISTER_FWD_TUNED_LAUNCHER(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW,     \
                                    WARPS_M, WARPS_N, BYTES_PER_LDG)                           \
    void rmsnorm_fwd_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(              \
        LaunchParams<FwdParams> &launch_params, const bool configure_params) {                 \
        launch_tuned_<WTYPE, ITYPE, OTYPE, CTYPE, uint32_t, HIDDEN_SIZE, CTAS_PER_ROW, WARPS_M, \
                      WARPS_N, BYTES_PER_LDG>(launch_params, configure_params);                \
    }                                                                                          \
    static FwdTunedRegistrar<WTYPE, ITYPE, OTYPE, CTYPE, HIDDEN_SIZE>                          \
        reg_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(                       \
            rmsnorm_fwd_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE)

#define REGISTER_FWD_GENERAL_LAUNCHER(HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, WARPS_M, WARPS_N, \
                                      BYTES_PER_LDG)                                             \
    void rmsnorm_fwd_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(              \
        LaunchParams<FwdParams> &launch_params, const bool configure_params) {                   \
        launch_general_<WTYPE, ITYPE, OTYPE, CTYPE, uint32_t, HIDDEN_SIZE, WARPS_M, WARPS_N,     \
                        BYTES_PER_LDG>(launch_params, configure_params);                         \
    }                                                                                            \
    static FwdGeneralRegistrar<WTYPE, ITYPE, OTYPE, CTYPE, HIDDEN_SIZE>                          \
        reg_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(                       \
            rmsnorm_fwd_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE)

// Tuned kernels. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG
REGISTER_FWD_TUNED_LAUNCHER(512, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(512, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(512, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(512, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(512, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(512, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_FWD_TUNED_LAUNCHER(768, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(768, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(768, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(768, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(768, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(768, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_FWD_TUNED_LAUNCHER(1024, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(1024, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(1024, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(1024, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(1024, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(1024, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_FWD_TUNED_LAUNCHER(2048, bf16, bf16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(2048, fp16, fp16, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(2048, fp32, fp32, fp8e4m3, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(2048, fp32, fp32, fp32, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(2048, fp16, fp16, fp16, fp32, 1, 4, 1, 16);
REGISTER_FWD_TUNED_LAUNCHER(2048, bf16, bf16, bf16, fp32, 1, 4, 1, 16);

REGISTER_FWD_TUNED_LAUNCHER(4096, bf16, bf16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_FWD_TUNED_LAUNCHER(4096, fp16, fp16, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_FWD_TUNED_LAUNCHER(4096, fp32, fp32, fp8e4m3, fp32, 1, 1, 4, 16);
REGISTER_FWD_TUNED_LAUNCHER(4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16);
REGISTER_FWD_TUNED_LAUNCHER(4096, fp16, fp16, fp16, fp32, 1, 1, 4, 16);
REGISTER_FWD_TUNED_LAUNCHER(4096, bf16, bf16, bf16, fp32, 1, 1, 4, 16);

// General kernels. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, WARPS_M, WARPS_N, BYTES_PER_LDG
REGISTER_FWD_GENERAL_LAUNCHER(128, bf16, bf16, fp8e4m3, fp32, 4, 1, 8);
REGISTER_FWD_GENERAL_LAUNCHER(512, bf16, bf16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(1024, bf16, bf16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(2048, bf16, bf16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(8192, bf16, bf16, fp8e4m3, fp32, 1, 4, 16);

REGISTER_FWD_GENERAL_LAUNCHER(128, fp16, fp16, fp8e4m3, fp32, 4, 1, 8);
REGISTER_FWD_GENERAL_LAUNCHER(512, fp16, fp16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(1024, fp16, fp16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(2048, fp16, fp16, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(8192, fp16, fp16, fp8e4m3, fp32, 1, 4, 16);

REGISTER_FWD_GENERAL_LAUNCHER(128, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(512, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(1024, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(2048, fp32, fp32, fp8e4m3, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(8192, fp32, fp32, fp8e4m3, fp32, 1, 4, 16);

REGISTER_FWD_GENERAL_LAUNCHER(128, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(128, fp16, fp16, fp16, fp32, 4, 1, 8);
REGISTER_FWD_GENERAL_LAUNCHER(128, fp32, fp32, fp16, fp32, 4, 1, 8);
REGISTER_FWD_GENERAL_LAUNCHER(128, bf16, bf16, bf16, fp32, 4, 1, 8);
REGISTER_FWD_GENERAL_LAUNCHER(128, fp32, fp32, bf16, fp32, 4, 1, 8);

REGISTER_FWD_GENERAL_LAUNCHER(512, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(512, fp16, fp16, fp16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(512, fp32, fp32, fp16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(512, bf16, bf16, bf16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(512, fp32, fp32, bf16, fp32, 4, 1, 16);

REGISTER_FWD_GENERAL_LAUNCHER(1024, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(1024, fp16, fp16, fp16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(1024, fp32, fp32, fp16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(1024, bf16, bf16, bf16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(1024, fp32, fp32, bf16, fp32, 4, 1, 16);

REGISTER_FWD_GENERAL_LAUNCHER(2048, fp32, fp32, fp32, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(2048, fp16, fp16, fp16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(2048, fp32, fp32, fp16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(2048, bf16, bf16, bf16, fp32, 4, 1, 16);
REGISTER_FWD_GENERAL_LAUNCHER(2048, fp32, fp32, bf16, fp32, 4, 1, 16);

REGISTER_FWD_GENERAL_LAUNCHER(8192, fp32, fp32, fp32, fp32, 1, 4, 16);
REGISTER_FWD_GENERAL_LAUNCHER(8192, fp16, fp16, fp16, fp32, 1, 4, 16);
REGISTER_FWD_GENERAL_LAUNCHER(8192, fp32, fp32, fp16, fp32, 1, 4, 16);
REGISTER_FWD_GENERAL_LAUNCHER(8192, bf16, bf16, bf16, fp32, 1, 4, 16);
REGISTER_FWD_GENERAL_LAUNCHER(8192, fp32, fp32, bf16, fp32, 1, 4, 16);

////////////////////////////////////////////////////////////////////////////////
// Lifted from rmsnorm_api.cpp: get_fwd_launcher + rmsnorm_fwd
////////////////////////////////////////////////////////////////////////////////

FwdFunction &get_fwd_launcher(uint32_t type_key_hidden_dummy, uint64_t tuned_key,
                              uint64_t general_key, uint32_t hidden_size, uint32_t batch_size) {
    // Look for tuned kernel
    if (batch_size % 4 == 0 && FWD_TUNED_FUNCS.count(tuned_key) > 0) {
        return FWD_TUNED_FUNCS.at(tuned_key);
    }

    // Pick general kernel
    if (FWD_GENERAL_FUNCS.count(general_key) == 0) {
        throw std::runtime_error("FWD: Unsupported types.");
    }
    auto &general_func_map = FWD_GENERAL_FUNCS.at(general_key);
    auto func_iter = general_func_map.lower_bound(hidden_size);
    if (func_iter == general_func_map.end()) {
        // Hidden size is too big, need to use multi-CTA
        return general_func_map.rbegin()->second;
    } else {
        return func_iter->second;
    }
}

}  // namespace rmsnorm
}  // namespace transformer_engine

////////////////////////////////////////////////////////////////////////////////
// Host entry point
////////////////////////////////////////////////////////////////////////////////

using namespace transformer_engine;
using namespace transformer_engine::rmsnorm;

namespace {

uint32_t get_type_id(at::ScalarType dtype) {
    switch (dtype) {
        case at::kHalf:
            return TypeId<fp16>::Value;
        case at::kBFloat16:
            return TypeId<bf16>::Value;
        case at::kFloat:
            return TypeId<fp32>::Value;
        case at::kFloat8_e4m3fn:
            return TypeId<fp8e4m3>::Value;
        default:
            TORCH_CHECK(false, "Type not supported.");
    }
}

// Mirrors layer_norm::get_key(wtype, itype, otype, ctype, hidden_size).
uint64_t get_key(at::ScalarType wtype, at::ScalarType itype, at::ScalarType otype,
                 uint64_t hidden_size) {
    const uint64_t type_key = get_type_id(wtype) | (get_type_id(itype) << 2) |
                              (get_type_id(otype) << 4) |
                              (static_cast<uint64_t>(TypeId<fp32>::Value) << 6);
    return (type_key << 32) | hidden_size;
}

void fill_params(FwdParams &params, const at::Tensor &x, const at::Tensor &gamma,
                 const double epsilon, at::Tensor &z, at::Tensor &rsigma, at::Tensor &amax,
                 at::Tensor &scale, at::Tensor &scale_inv, const bool fp8_out) {
    params.rows = x.size(0);
    params.cols = x.size(1);
    params.x = x.data_ptr();
    params.mu = nullptr;
    params.rs = rsigma.data_ptr();
    params.gamma = gamma.data_ptr();
    params.beta = nullptr;
    params.z = z.data_ptr();
    params.epsilon = static_cast<float>(epsilon);
    params.amax = fp8_out ? amax.data_ptr() : nullptr;
    params.scale = fp8_out ? scale.data_ptr() : nullptr;
    params.scale_inv = fp8_out ? scale_inv.data_ptr() : nullptr;
    params.fp8_out = fp8_out;
}

}  // namespace

// Query the workspace/barrier sizes the selected kernel needs, mirroring the
// first nvte_rmsnorm_fwd call in the PR's caller protocol (workspace->data.dptr
// == nullptr => report the required shapes and return).
std::vector<int64_t> rmsnorm_fwd_query(const at::Tensor &x, const at::Tensor &gamma,
                                       const double epsilon, at::Tensor z, at::Tensor rsigma,
                                       at::Tensor amax, at::Tensor scale, at::Tensor scale_inv) {
    const bool fp8_out = z.scalar_type() == at::kFloat8_e4m3fn;
    const int rows = x.size(0);
    const int cols = x.size(1);

    const uint64_t tuned_key =
        get_key(gamma.scalar_type(), x.scalar_type(), z.scalar_type(), cols);
    const uint64_t general_key = get_key(gamma.scalar_type(), x.scalar_type(), z.scalar_type(), 0);

    int device;
    cudaGetDevice(&device);
    int sm_count;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);

    LaunchParams<FwdParams> launch_params;
    launch_params.multiprocessorCount = sm_count;
    launch_params.stream = c10::cuda::getCurrentCUDAStream();
    fill_params(launch_params.params, x, gamma, epsilon, z, rsigma, amax, scale, scale_inv,
                fp8_out);

    auto launcher = get_fwd_launcher(0, tuned_key, general_key, cols, rows);
    launcher(launch_params, true);

    return {static_cast<int64_t>(launch_params.workspace_bytes),
            static_cast<int64_t>(launch_params.barrier_size)};
}

void rmsnorm_fwd(const at::Tensor &x, const at::Tensor &gamma, const double epsilon, at::Tensor z,
                 at::Tensor rsigma, at::Tensor amax, at::Tensor scale, at::Tensor scale_inv,
                 at::Tensor workspace, at::Tensor barrier) {
    TORCH_CHECK(x.dim() == 2, "x must be 2D");
    TORCH_CHECK(x.is_cuda() && gamma.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.is_contiguous() && gamma.is_contiguous(), "inputs must be contiguous");

    const bool fp8_out = z.scalar_type() == at::kFloat8_e4m3fn;
    const int rows = x.size(0);
    const int cols = x.size(1);
    TORCH_CHECK(gamma.size(0) == cols, "gamma size must match hidden dim");
    TORCH_CHECK(z.sizes() == x.sizes());
    TORCH_CHECK(rsigma.numel() == rows && rsigma.scalar_type() == at::kFloat);

    const uint64_t tuned_key =
        get_key(gamma.scalar_type(), x.scalar_type(), z.scalar_type(), cols);
    const uint64_t general_key = get_key(gamma.scalar_type(), x.scalar_type(), z.scalar_type(), 0);

    int device;
    cudaGetDevice(&device);
    int sm_count;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);

    LaunchParams<FwdParams> launch_params;
    launch_params.multiprocessorCount = sm_count;
    launch_params.stream = c10::cuda::getCurrentCUDAStream();

    FwdParams &params = launch_params.params;
    fill_params(params, x, gamma, epsilon, z, rsigma, amax, scale, scale_inv, fp8_out);

    auto launcher = get_fwd_launcher(0, tuned_key, general_key, cols, rows);

    // Query the kernel-specific launch parameters.
    launcher(launch_params, true);
    if (launch_params.barrier_size > 0) {
        TORCH_CHECK(workspace.numel() >= static_cast<int64_t>(launch_params.workspace_bytes) &&
                        barrier.numel() >= static_cast<int64_t>(launch_params.barrier_size),
                    "workspace/barrier too small");
        params.workspace = workspace.data_ptr();
        params.barrier = reinterpret_cast<int *>(barrier.data_ptr());
    }

    // Clear buffers
    auto stream = launch_params.stream;
    if (params.fp8_out) {
        cudaMemsetAsync(params.amax, 0, amax.numel() * sizeof(float), stream);
    }
    if (launch_params.barrier_size > 0) {
        cudaMemsetAsync(params.barrier, 0, launch_params.barrier_size * sizeof(int), stream);
    }

    // Launch the kernel.
    launcher(launch_params, false);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_fwd", &rmsnorm_fwd, "RMSNorm forward (CUDA)");
    m.def("rmsnorm_fwd_query", &rmsnorm_fwd_query, "Query RMSNorm forward workspace sizes");
}
"""

_module = None


def _get_module():
    global _module
    if _module is None:
        _module = load_inline(
            name="te_rmsnorm_fwd",
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=[
                "-O3",
                "--use_fast_math",
                "--expt-relaxed-constexpr",
                # The kernels rely on the implicit half/bfloat16 <-> float
                # conversions that the CUDA headers provide; PyTorch's default
                # flags suppress them.
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            ],
            extra_cflags=["-O3"],
            verbose=False,
        )
    return _module


_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float8_e4m3": torch.float8_e4m3fn,
}

# Multi-CTA workspace/barrier buffers. The PR's API takes these from its caller,
# which sizes them with a first (query-only) nvte_rmsnorm_fwd call and then
# reuses them across launches; they are cached here for the same reason.
_BUFFERS = {}


def _get_buffers(mod, x, gamma, eps, z, rsigma, amax, scale, scale_inv):
    key = (tuple(x.shape), x.dtype, gamma.dtype, z.dtype, x.device)
    buf = _BUFFERS.get(key)
    if buf is None:
        workspace_bytes, barrier_size = mod.rmsnorm_fwd_query(
            x, gamma, eps, z, rsigma, amax, scale, scale_inv
        )
        workspace = torch.empty(
            max(workspace_bytes, 1), dtype=torch.uint8, device=x.device
        )
        barrier = torch.empty(max(barrier_size, 1), dtype=torch.int32, device=x.device)
        buf = (workspace, barrier)
        _BUFFERS[key] = buf
    return buf


def optimized_impl(*, x, gamma, eps, out_dtype, scale):
    mod = _get_module()
    out_torch_dtype = _DTYPES[out_dtype]
    fp8_out = out_torch_dtype is torch.float8_e4m3fn

    x = x.contiguous()
    gamma = gamma.contiguous()

    z = torch.empty(x.shape, dtype=out_torch_dtype, device=x.device)
    rsigma = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    amax = torch.empty(1, dtype=torch.float32, device=x.device)
    scale_inv = torch.empty(1, dtype=torch.float32, device=x.device)

    workspace, barrier = _get_buffers(
        mod, x, gamma, float(eps), z, rsigma, amax, scale, scale_inv
    )

    mod.rmsnorm_fwd(
        x, gamma, float(eps), z, rsigma, amax, scale, scale_inv, workspace, barrier
    )

    if fp8_out:
        return z, rsigma, amax, scale_inv
    return z, rsigma
