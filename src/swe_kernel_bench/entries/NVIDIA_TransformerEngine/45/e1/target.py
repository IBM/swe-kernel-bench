# Upstream legal notices.
# Copyright (c) 2022-2023, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
#
# End upstream legal notices.

"""Fused RMSNorm backward CUDA kernels (tuned + general), with dgamma finalization."""

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_UTILS = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cassert>

constexpr uint32_t THREADS_PER_WARP = 32;

inline __device__ float2 operator+(const float2 & a, const float2 & b) {
    return {a.x + b.x, a.y + b.y};
}

inline __device__ void operator+=(float2 & a, const float2 & b) {
    a.x += b.x;
    a.y += b.y;
}

template<typename T>
struct Sum {
    inline __device__ Sum() {}
    inline __device__ T operator()(const T &a, const T &b) const { return a + b; }
};

template<typename T>
inline __device__ T warp_shuffle_xor(const T & x, uint32_t idx) {
    return __shfl_xor_sync(uint32_t(-1), x, idx);
}
template<>
inline __device__ float2 warp_shuffle_xor<float2>(const float2 & x, uint32_t idx) {
    return { warp_shuffle_xor(x.x, idx), warp_shuffle_xor(x.y, idx) };
}
template<typename T>
inline __device__ T warp_shuffle_down(const T & x, uint32_t idx) {
    return __shfl_down_sync(uint32_t(-1), x, idx);
}
template<>
inline __device__ float2 warp_shuffle_down<float2>(const float2 & x, uint32_t idx) {
    return { warp_shuffle_down(x.x, idx), warp_shuffle_down(x.y, idx) };
}

namespace transformer_engine {

using fp32 = float;
using fp16 = half;
using bf16 = nv_bfloat16;

struct uint16 { uint4 u; uint4 v; uint4 s; uint4 t; };
struct uint8 { uint4 u; uint4 v; };

template<int BYTES> struct BytesToType {};
template<> struct BytesToType<64> { using Type = uint16; };
template<> struct BytesToType<32> { using Type = uint8; };
template<> struct BytesToType<16> { using Type = uint4; };
template<> struct BytesToType<8>  { using Type = uint64_t; };
template<> struct BytesToType<4>  { using Type = uint32_t; };
template<> struct BytesToType<2>  { using Type = uint16_t; };
template<> struct BytesToType<1>  { using Type = uint8_t; };

template<typename T> struct TypeToVec2 {};
template<> struct TypeToVec2<float> { using Type = float2; };
template<> struct TypeToVec2<half> { using Type = half2; };
template<> struct TypeToVec2<nv_bfloat16> { using Type = nv_bfloat162; };

template<int INDEX> struct Get {
    template<typename T, typename R> static inline __device__ R of(const T &vec);
};
template<> template<typename T, typename R>
inline __device__ R Get<0>::of(const T &vec) { return vec.x; }
template<> template<typename T, typename R>
inline __device__ R Get<1>::of(const T &vec) { return vec.y; }

template<typename Src, typename Dst>
struct Converter{
    static inline __device__ Dst convert(const Src &from) { return Dst(from); }
};
template<>
struct Converter<float2, half2>{
    static inline __device__ half2 convert(const float2 &x) { return __float22half2_rn(x); }
};
template<>
struct Converter<float2, nv_bfloat162>{
    static inline __device__ nv_bfloat162 convert(const float2 &x) {
#if __CUDA_ARCH__ >= 800
        return __float22bfloat162_rn(x);
#else
        union { nv_bfloat162 raw; nv_bfloat16 elt[2]; } tmp;
        tmp.elt[0] = __float2bfloat16_rn(x.x);
        tmp.elt[1] = __float2bfloat16_rn(x.y);
        return tmp.raw;
#endif
    }
};

template<typename T> struct Zeros{
    static inline __device__ T get() { return T(0.f); }
};
template<> struct Zeros<float2>{
    static inline __device__ float2 get() { return make_float2(0.f, 0.f); }
};

template<typename Elt_type, uint32_t NUM_ELT>
struct Vec {
    enum { BYTES = NUM_ELT * sizeof(Elt_type) };
    using Vec_type = typename BytesToType<BYTES>::Type;
    using type = Elt_type;
    using Alias_type = union { Vec_type vec; Elt_type elt[NUM_ELT]; };
    Alias_type data;

    template<typename S>
    inline __device__ void to(Vec<S, NUM_ELT> &other) {
        #pragma unroll
        for ( int it = 0; it < NUM_ELT; it++ ) other.data.elt[it] = S(this->data.elt[it]);
    }
    template<typename Op>
    inline __device__ void assign(const Op &op) {
        #pragma unroll
        for ( int it = 0; it < NUM_ELT; it++ ) this->data.elt[it] = op(it);
    }
    inline __device__ void load_from(const void *base_ptr, size_t idx = 0) {
        this->data.vec = static_cast<const Vec_type *>(base_ptr)[idx];
    }
    inline __device__ void store_to(void *base_ptr, size_t idx = 0) const {
        static_cast<Vec_type *>(base_ptr)[idx] = this->data.vec;
    }
    inline __device__ void load_from_elts(const void *base_ptr,
                                          size_t idx = 0, size_t count = NUM_ELT) {
        const Elt_type *elt_ptr = static_cast<const Elt_type *>(base_ptr) + idx;
        if ( count < NUM_ELT || idx % NUM_ELT != 0 ) {
            #pragma unroll
            for ( int it = 0; it < NUM_ELT; it++ )
                this->data.elt[it] = (it < count ? elt_ptr[it] : Elt_type(0.f));
        } else {
            this->load_from(elt_ptr);
        }
    }
    inline __device__ void store_to_elts(void *base_ptr,
                                         size_t idx = 0, size_t count = NUM_ELT) const {
        Elt_type *elt_ptr = static_cast<Elt_type *>(base_ptr) + idx;
        if ( count < NUM_ELT || idx % NUM_ELT != 0 ) {
            #pragma unroll
            for ( int it = 0; it < NUM_ELT; it++ )
                if ( it < count ) elt_ptr[it] = this->data.elt[it];
        } else {
            this->store_to(elt_ptr);
        }
    }
    inline __device__ void clear() {
        #pragma unroll
        for ( int it = 0; it < NUM_ELT; it++ ) this->data.elt[it] = Elt_type(0.f);
    }
};

struct InterCTASync {
    inline __device__ InterCTASync(int *barrier, int group, int num_groups, int group_size)
        : phase_counter_(0)
        , b0_(barrier + group)
        , b1_(barrier + group + num_groups)
        , group_size_(group_size) {}

    inline __device__ void spin_wait_(int *barrier, int step, int expected) {
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(barrier), "r"(step));
        for ( int found = -1; found != expected; ) {
            asm volatile("ld.global.acquire.gpu.b32 %0, [%1];" : "=r"(found) : "l"(barrier));
        }
    }
    inline __device__ void sync() {
        int *barrier = phase_counter_ & 0x1 ? b1_ : b0_;
        bool dec = phase_counter_ & 0x2;
        int step = dec ? -1 : 1;
        int expected = dec ? 0 : group_size_;
        phase_counter_ = (phase_counter_ + 1) & 0x3;
        if ( threadIdx.x == 0 ) spin_wait_(barrier, step, expected);
        __syncthreads();
    }
    int phase_counter_;
    int * b0_;
    int * b1_;
    int group_size_;
};

template<typename T, uint32_t CTAS_PER_ROW, uint32_t WARPS_M, uint32_t WARPS_N>
struct Reducer : public Reducer<T, 1, WARPS_M, WARPS_N> {
    using Base = Reducer<T, 1, WARPS_M, WARPS_N>;
    using Type = typename Base::Type;
    enum { SMEM_BYTES = Base::SMEM_BYTES };
    enum { WS_BARRIER_BYTES = 2 * sizeof(int) };
    enum { WS_DATA_BYTES = WARPS_M * CTAS_PER_ROW * sizeof(T) };
    enum { WORKSPACE_BYTES_PER_GROUP = Base::WORKSPACE_BYTES_PER_GROUP + WS_BARRIER_BYTES +
                                       WS_DATA_BYTES };

    template<typename Params>
    inline __device__ Reducer(const Params & params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                              uint32_t warp_n, uint32_t lane, void * smem)
        : Base(params, bidm, bidn, warp_m, warp_n, lane, smem)
        , inter_cta_(params.barrier, bidm, params.ctas_per_col, CTAS_PER_ROW)
        , bidn_(bidn)
        , w0_(static_cast<T*>(params.workspace) + (bidm * WARPS_M + warp_m) * CTAS_PER_ROW)
        , w1_(w0_ + params.ctas_per_col * WARPS_M * CTAS_PER_ROW) {}

    template<typename Op>
    inline __device__ T allreduce(T data, const Op &op) {
        data = Base::reduce(data, op);
        T * const workspace = inter_cta_.phase_counter_ & 0x1 ? w1_ : w0_;
        if ( this->warp_n_ == 0 && this->lane_ == 0 ) workspace[bidn_] = data;
        inter_cta_.sync();
        static_assert(CTAS_PER_ROW <= 32);
        T total = Zeros<T>::get();
        if (this->lane_ < CTAS_PER_ROW) total = workspace[this->lane_];
        total = Reducer<T, 1, 1, 1>::allreduce_(total, op);
        return total;
    }
    InterCTASync inter_cta_;
    T * const w0_;
    T * const w1_;
    int bidn_;
};

template<typename T, uint32_t WARPS_M>
struct Reducer<T, 1, WARPS_M, 1> {
    using Type = T;
    enum { SMEM_BYTES = 0 };
    enum { WORKSPACE_BYTES_PER_GROUP = 0 };
    enum { THREADS_PER_WARP = 32 };

    template<typename Params>
    inline __device__ Reducer(const Params & params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                              uint32_t warp_n, uint32_t lane, void * smem)
        : warp_n_(warp_n), lane_(lane) {}

    template<typename Op>
    static inline __device__ T allreduce_(T data, const Op &op) {
        #pragma unroll
        for ( int it = 1; it < THREADS_PER_WARP; it *= 2 )
            data = op(data, warp_shuffle_xor(data, it));
        return data;
    }
    template<typename Op>
    inline __device__ T allreduce(T data, const Op &op) { return allreduce_(data, op); }
    template<typename Op>
    inline __device__ T reduce(T data, const Op &op) {
        #pragma unroll
        for ( int it = THREADS_PER_WARP / 2; it > 0; it /= 2 )
            data = op(data, warp_shuffle_down(data, it));
        return data;
    }
    int warp_n_;
    int lane_;
};

template<typename T, uint32_t WARPS_M, uint32_t WARPS_N>
struct Reducer<T, 1, WARPS_M, WARPS_N> : public Reducer<T, 1, WARPS_M, 1> {
    using Base = Reducer<T, 1, WARPS_M, 1>;
    using Type = T;
    enum { SMEM_BYTES = Base::SMEM_BYTES + WARPS_M * WARPS_N * sizeof(T) * 2 };
    enum { WORKSPACE_BYTES_PER_GROUP = 0 };
    enum { THREADS_PER_WARP = 32 };

    template<typename Params>
    inline __device__ Reducer(const Params & params, uint32_t bidm, uint32_t bidn, uint32_t warp_m,
                              uint32_t warp_n, uint32_t lane, void * smem)
        : Base(params, bidm, bidn, warp_m, warp_n, lane, smem)
        , use0_(true), smem0_(&(static_cast<T *>(smem)[warp_m * WARPS_N]))
        , smem1_(smem0_ + WARPS_M * WARPS_N) {}

    template<typename Op>
    inline __device__ T allreduce(T data, const Op & op) {
        T * const smem = use0_ ? smem0_ : smem1_;
        use0_ = !use0_;
        data = Base::reduce(data, op);
        if ( this->lane_ == 0 ) smem[this->warp_n_] = data;
        __syncthreads();
        T out = Zeros<T>::get();
        #pragma unroll
        for ( int it = 0; it < WARPS_N; it++ ) out = op(out, smem[it]);
        return out;
    }
    template<typename Op>
    inline __device__ T reduce(T data, const Op &op) {
        T * const smem = use0_ ? smem0_ : smem1_;
        use0_ = !use0_;
        data = Base::reduce(data, op);
        if ( this->lane_ == 0 ) smem[this->warp_n_] = data;
        __syncthreads();
        T out = Zeros<T>::get();
        if ( this->warp_n_ == 0 && this->lane_ == 0 ) {
            #pragma unroll
            for ( int it = 0; it < WARPS_N; it++ ) out = op(out, smem[it]);
        }
        return out;
    }
    T * const smem0_;
    T * const smem1_;
    bool use0_;
};

template<typename T, uint32_t WARPS_M, uint32_t WARPS_N>
struct DynamicReducer : public Reducer<T, 1, WARPS_M, WARPS_N> {
    using Base = Reducer<T, 1, WARPS_M, WARPS_N>;
    using Type = typename Base::Type;

    template<typename Params>
    inline __device__ DynamicReducer(const Params & params, uint32_t bidm, uint32_t bidn,
                                     uint32_t warp_m, uint32_t warp_n, uint32_t lane, void * smem)
        : Base(params, bidm, bidn, warp_m, warp_n, lane, smem)
        , inter_cta_(params.barrier, bidm, params.ctas_per_col, params.ctas_per_row)
        , bidn_(bidn)
        , w0_(static_cast<T*>(params.workspace) + (bidm * WARPS_M + warp_m) * params.ctas_per_row)
        , w1_(w0_ + params.ctas_per_col * WARPS_M * params.ctas_per_row) {}

    template<typename Op>
    inline __device__ T allreduce(T data, const Op &op) {
        if (inter_cta_.group_size_ == 1) return Base::allreduce(data, op);
        data = Base::reduce(data, op);
        T * const workspace = inter_cta_.phase_counter_ & 0x1 ? w1_ : w0_;
        if ( this->warp_n_ == 0 && this->lane_ == 0 ) workspace[bidn_] = data;
        inter_cta_.sync();
        T total = Zeros<T>::get();
        for ( int it = this->lane_; it < inter_cta_.group_size_; it += THREADS_PER_WARP )
            total = op(total, workspace[it]);
        total = Reducer<T, 1, 1, 1>::allreduce_(total, op);
        return total;
    }
    template<typename Op>
    inline __device__ T reduce(T data, const Op &op) { return allreduce(data, op); }

    InterCTASync inter_cta_;
    T * const w0_;
    T * const w1_;
    int bidn_;
};

}  // namespace transformer_engine
"""

_CUDA_TRAITS = r"""
namespace transformer_engine {
namespace layer_norm {

struct ParamsBase {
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

struct BwdParams : public ParamsBase {
    void *dz;
    void *dbeta_part;
    void *dgamma_part;
    void *dx;
    void *dbeta;
    void *dgamma;
};

template<typename Params>
struct LaunchParams{
    size_t workspace_bytes;
    size_t barrier_size;
    int multiprocessorCount;
    cudaStream_t stream;
    Params params;
};

template<uint32_t HIDDEN_SIZE_, typename weight_t_, typename input_t_, typename output_t_,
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

template<uint32_t HIDDEN_SIZE_, typename weight_t_, typename input_t_, typename output_t_,
         typename compute_t_, typename index_t_, uint32_t THREADS_PER_CTA_,
         uint32_t BYTES_PER_LDG_,
         typename Base = Kernel_traits_base<HIDDEN_SIZE_, weight_t_, input_t_, output_t_,
                                            compute_t_, index_t_, THREADS_PER_CTA_> >
struct Kernel_traits_finalize : public Base {
    enum { ROWS_PER_CTA = Base::THREADS_PER_CTA / Base::THREADS_PER_WARP };
    static_assert(static_cast<int>(ROWS_PER_CTA) <= static_cast<int>(Base::THREADS_PER_WARP));
    enum { BYTES_PER_LDG = BYTES_PER_LDG_ };
    enum { ELTS_PER_LDG = BYTES_PER_LDG / sizeof(compute_t_) };
    enum { BYTES_PER_STG = ELTS_PER_LDG * sizeof(weight_t_) };
    static_assert(sizeof(BYTES_PER_LDG) == 4,
                  "Conflict-free smem transpose only implemented for 4B compute type!");
    static_assert(Base::THREADS_PER_CTA == ROWS_PER_CTA * Base::THREADS_PER_WARP,
                  "We assume one warp per row!");
    enum { COLS = HIDDEN_SIZE_ * sizeof(compute_t_) / BYTES_PER_LDG };
    static_assert(COLS * BYTES_PER_LDG == HIDDEN_SIZE_ * sizeof(compute_t_));
    enum { SMEM_BYTES_TRANSPOSE = Base::THREADS_PER_CTA * BYTES_PER_LDG };
    enum { SMEM_BYTES_OUTPUT = Base::THREADS_PER_WARP * BYTES_PER_LDG };
    enum { SMEM_BYTES_PER_CTA = 2 * SMEM_BYTES_TRANSPOSE + 2 * SMEM_BYTES_OUTPUT };
    using Reducer = transformer_engine::Reducer<compute_t_, 1, 1, 1>;
    static_assert(COLS % Base::THREADS_PER_WARP == 0);
    enum { CTAS = COLS / Base::THREADS_PER_WARP };
};

template<typename weight_t_, typename input_t_, typename output_t_, typename compute_t_,
         typename index_t_, uint32_t HIDDEN_SIZE_, uint32_t CTAS_PER_ROW_, uint32_t WARPS_M_,
         uint32_t WARPS_N_, uint32_t BYTES_PER_LDG_ = 16,
         typename Base = Kernel_traits_base<HIDDEN_SIZE_, weight_t_, input_t_, output_t_,
                                            compute_t_, index_t_,
                                            WARPS_M_*WARPS_N_*THREADS_PER_WARP> >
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
};

}  // namespace layer_norm

namespace rmsnorm {

template <typename Params>
struct LaunchParams : public transformer_engine::layer_norm::LaunchParams<Params> {};
struct BwdParams : public transformer_engine::layer_norm::BwdParams {};

template <uint32_t HIDDEN_SIZE_, typename weight_t_, typename input_t_, typename output_t_,
          typename compute_t_, typename index_t_, uint32_t THREADS_PER_CTA_,
          uint32_t BYTES_PER_LDG_,
          typename Base = layer_norm::Kernel_traits_finalize<HIDDEN_SIZE_, weight_t_, input_t_,
                                                             output_t_, compute_t_, index_t_,
                                                             THREADS_PER_CTA_, BYTES_PER_LDG_> >
struct Kernel_traits_finalize : public Base {};

template <typename weight_t_, typename input_t_, typename output_t_, typename compute_t_,
          typename index_t_, uint32_t HIDDEN_SIZE_, uint32_t CTAS_PER_ROW_, uint32_t WARPS_M_,
          uint32_t WARPS_N_, uint32_t BYTES_PER_LDG_ = 16,
          typename Base = layer_norm::Kernel_traits<weight_t_, input_t_, output_t_, compute_t_,
                                                    index_t_, HIDDEN_SIZE_, CTAS_PER_ROW_, WARPS_M_,
                                                    WARPS_N_, BYTES_PER_LDG_> >
struct Kernel_traits : public Base {};

}  // namespace rmsnorm
}  // namespace transformer_engine
"""

_CUDA_KERNELS = r"""
namespace transformer_engine {
namespace rmsnorm {
using namespace transformer_engine;

template <typename Ktraits>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_bwd_tuned_kernel(
    BwdParams params) {
    enum { ROWS_PER_CTA = Ktraits::ROWS_PER_CTA };
    enum { WARPS_M = Ktraits::WARPS_M };
    enum { WARPS_N = Ktraits::WARPS_N };
    enum { THREADS_PER_ROW = Ktraits::THREADS_PER_ROW };
    enum { COLS = Ktraits::COLS };
    enum { BYTES_PER_ROW = Ktraits::BYTES_PER_ROW };
    enum { LDGS = Ktraits::LDGS };
    enum { NUM_ELTS = Ktraits::ELTS_PER_LDG };
    enum { THREADS_PER_WARP = Ktraits::THREADS_PER_WARP };
    enum { CTAS_PER_ROW = Ktraits::CTAS_PER_ROW };

    using compute_t = typename Ktraits::compute_t;
    using index_t = typename Ktraits::index_t;
    using Ivec = typename Ktraits::Ivec;
    using Ovec = typename Ktraits::Ovec;
    using Wvec = typename Ktraits::Wvec;
    using Cvec = typename Ktraits::Cvec;
    using Reducer = typename Ktraits::Reducer;
    using reduce_t = typename Reducer::Type;

    extern __shared__ char smem_[];

    const index_t tidx = threadIdx.x;
    const index_t bidn = blockIdx.x % CTAS_PER_ROW;
    const index_t bidm = blockIdx.x / CTAS_PER_ROW;
    const index_t lane = tidx % THREADS_PER_WARP;
    const index_t warp = tidx / THREADS_PER_WARP;
    const index_t warp_m = warp / Ktraits::WARPS_N;
    const index_t warp_n = warp % Ktraits::WARPS_N;
    const index_t tid_r = warp_n * THREADS_PER_WARP + lane;

    const index_t r = bidm * Ktraits::ROWS_PER_CTA + warp_m;
    const index_t c = bidn * THREADS_PER_ROW + warp_n * THREADS_PER_WARP + lane;

    static_assert(COLS == THREADS_PER_ROW * LDGS * NUM_ELTS * CTAS_PER_ROW);

    Cvec dzy_sum[LDGS];

    memset(dzy_sum, 0, sizeof(dzy_sum));

    compute_t *smem_wgrad = reinterpret_cast<compute_t *>(smem_);
    char *smem_dgrad = smem_ + Ktraits::SMEM_BYTES_WGRAD;

    Reducer reducer(params, bidm, bidn, warp_m, warp_n, lane, smem_dgrad);

    Sum<reduce_t> sum;

    constexpr float rn = 1.f / static_cast<float>(COLS);
    Wvec gamma[LDGS];
    index_t idx = c;
#pragma unroll
    for (int it = 0; it < LDGS; it++) {
        gamma[it].load_from(params.gamma, idx);
        idx += Ktraits::VEC_COLS_PER_LDG;
    }
// TODO if ROWS_PER_CTA does not divide rows, we might get divergence in the
// last blocks with syncthreads!
// grid stride over rows
#pragma unroll 1
    for (int row = r; row < params.rows; row += params.ctas_per_col * ROWS_PER_CTA) {
        const compute_t rs_r = static_cast<const compute_t *>(params.rs)[row];
        Ivec x[LDGS];
        Ovec dz[LDGS];
        index_t idx = row * Ktraits::VEC_COLS + c;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
            dz[it].load_from(params.dz, idx);
            x[it].load_from(params.x, idx);
            idx += Ktraits::VEC_COLS_PER_LDG;
        }

        compute_t dy[LDGS * NUM_ELTS];
        compute_t y[LDGS * NUM_ELTS];

        compute_t mdyy_local = 0.f;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                compute_t x_tmp = x[it].data.elt[jt];
                compute_t y_tmp = rs_r * (x_tmp);
                compute_t dy_tmp = compute_t(gamma[it].data.elt[jt]);
                dy_tmp *= compute_t(dz[it].data.elt[jt]);
                compute_t dz_tmp = dz[it].data.elt[jt];

                mdyy_local += dy_tmp * y_tmp;

                dy[it * NUM_ELTS + jt] = dy_tmp;
                y[it * NUM_ELTS + jt] = y_tmp;

                dzy_sum[it].data.elt[jt] += dz_tmp * y_tmp;
            }
        }

        reduce_t result = reducer.allreduce({0, mdyy_local}, sum);
        mdyy_local = Get<1>::of<reduce_t, compute_t>(result) * rn;

        Ivec dx[LDGS];
        idx = row * Ktraits::VEC_COLS + c;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                compute_t dy_tmp = dy[it * NUM_ELTS + jt];
                compute_t y_tmp = y[it * NUM_ELTS + jt];
                compute_t dx_tmp = rs_r * (dy_tmp - (mdyy_local * y_tmp));
                dx[it].data.elt[jt] = dx_tmp;
            }
            dx[it].store_to(params.dx, idx);
            idx += Ktraits::VEC_COLS_PER_LDG;
        }
    }  // end: grid stride loop

    if (WARPS_M == 1) {
        idx = r * Ktraits::VEC_COLS + c;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
            dzy_sum[it].store_to(params.dgamma_part, idx);
            idx += Ktraits::VEC_COLS_PER_LDG;
        }
    } else {
        static_assert(WARPS_M == 1 || Ktraits::CTAS_PER_ROW == 1,
                      "Multiple rows per CTA not supported for Multi-CTA.");
        // Finalize reduction of part dgamma and dbeta for this CTA
        // by reducing over the rows held across the WARPS_M warps

        // Assumption: blockSize divides hidden size.
        enum { NUM_RES = COLS / Ktraits::THREADS_PER_CTA };
        static_assert(NUM_RES * Ktraits::THREADS_PER_CTA == COLS, "");

        idx = warp_m * Ktraits::VEC_COLS + tid_r;
#pragma unroll
        for (int it = 0; it < LDGS; it++) {
            dzy_sum[it].store_to(smem_wgrad, idx);
            idx += THREADS_PER_ROW;
        }
        __syncthreads();
        compute_t cta_dzy_sum[NUM_RES];
        memset(cta_dzy_sum, 0, sizeof(compute_t) * NUM_RES);
        for (int it = 0; it < ROWS_PER_CTA; it++) {
            for (int jt = 0; jt < NUM_RES; jt++) {
                cta_dzy_sum[jt] += smem_wgrad[it * COLS + tidx + jt * Ktraits::THREADS_PER_CTA];
            }
        }

        compute_t *dgamma_part = static_cast<compute_t *>(params.dgamma_part) + bidm * COLS + tidx;
        for (int jt = 0; jt < NUM_RES; jt++) {
            *dgamma_part = cta_dzy_sum[jt];
            dgamma_part += Ktraits::THREADS_PER_CTA;
        }
    }
}

template <typename Kernel_traits>
__global__ __launch_bounds__(Kernel_traits::THREADS_PER_CTA) void rmsnorm_bwd_finalize_tuned_kernel(
    BwdParams params) {
    using compute_t = typename Kernel_traits::compute_t;
    using weight_t = typename Kernel_traits::weight_t;
    using index_t = typename Kernel_traits::index_t;
    using Reducer = typename Kernel_traits::Reducer;
    using reduce_t = typename Reducer::Type;

    Sum<reduce_t> sum;
    enum { NUM_ELT = Kernel_traits::ELTS_PER_LDG };
    enum { THREADS_PER_WARP = Kernel_traits::THREADS_PER_WARP };

    __shared__ char smem_[Kernel_traits::SMEM_BYTES_PER_CTA];

    constexpr uint32_t bidm = 0;

    const uint32_t bidn = blockIdx.x;
    const uint32_t tidx = threadIdx.x;
    const uint32_t warp = tidx / THREADS_PER_WARP;
    const uint32_t lane = tidx % THREADS_PER_WARP;

    Reducer reducer(params, bidm, bidn, 0, 0, lane, smem_);

    const uint32_t c = bidn * THREADS_PER_WARP + lane;
    const uint32_t c_out = bidn * THREADS_PER_WARP / 2 + lane;
    constexpr uint32_t COL_STRIDE = Kernel_traits::CTAS * THREADS_PER_WARP;
    for (uint32_t col = c, col_out = c_out; col < Kernel_traits::COLS;
         col += COL_STRIDE, col_out += COL_STRIDE / 2) {
        // Each thread sums over NUM_ELT columns.
        Vec<compute_t, NUM_ELT> dbeta_local, dgamma_local;
        memset(&dgamma_local, 0, sizeof(dgamma_local));
        for (uint32_t row = warp; row < params.ctas_per_col; row += Kernel_traits::ROWS_PER_CTA) {
            index_t idx = row * Kernel_traits::COLS + col;

            Vec<compute_t, NUM_ELT> dgamma_part;
            dgamma_part.load_from(params.dgamma_part, idx);
#pragma unroll
            for (int it = 0; it < NUM_ELT; it++) {
                dgamma_local.data.elt[it] += dgamma_part.data.elt[it];
            }
        }

        void *smem_gamma = smem_;

        const int write_row = warp;
        const int write_col = lane ^ write_row;
        const int write_idx = write_row * THREADS_PER_WARP + write_col;

        dgamma_local.store_to(smem_gamma, write_idx);

        __syncthreads();

        // It would be probably safe to reuse the first row of smem_gamma
        void *smem_gamma_out = &smem_[2 * Kernel_traits::SMEM_BYTES_TRANSPOSE];

        // More than one iter iff ROWS_PER_CTA < 32.
        for (int w = warp; w < THREADS_PER_WARP; w += Kernel_traits::ROWS_PER_CTA) {
            const int read_row = lane;
            const int read_col = w ^ read_row;
            const int read_idx = read_row * THREADS_PER_WARP + read_col;

            memset(&dgamma_local, 0, sizeof(dgamma_local));

            // Load gamma transposed
            if (read_row < Kernel_traits::ROWS_PER_CTA) {
                dgamma_local.load_from(smem_gamma, read_idx);
            }

// Call reducer on the loaded value(s) and convert.
#pragma unroll
            for (int it = 0; it < NUM_ELT; it++) {
                compute_t g_i = dgamma_local.data.elt[it];
                g_i = reducer.allreduce(g_i, sum);

                dgamma_local.data.elt[it] = g_i;
            }

            // Leader stores the result at the current column.
            if (lane == 0) {
                dgamma_local.store_to(smem_gamma_out, w);
            }
        }

        // All writes done.
        __syncthreads();

        // Pack and store: 2-wide stores with half the threads.
        if (warp == Kernel_traits::ROWS_PER_CTA - 1 && lane < THREADS_PER_WARP / 2) {
            using src_t = typename TypeToVec2<compute_t>::Type;
            using dst_t = typename TypeToVec2<weight_t>::Type;
            Vec<src_t, NUM_ELT> dgamma_vec2;
            Vec<dst_t, NUM_ELT> dgamma_out2;

            dgamma_vec2.load_from(smem_gamma_out, lane);
#pragma unroll
            for (int it = 0; it < NUM_ELT; it++) {
                dgamma_out2.data.elt[it] =
                    Converter<src_t, dst_t>::convert(dgamma_vec2.data.elt[it]);
            }
            dgamma_out2.store_to(params.dgamma, col_out);
        }
    }
}

template <typename Ktraits>
__global__ __launch_bounds__(Ktraits::THREADS_PER_CTA) void rmsnorm_bwd_general_kernel(
    BwdParams params) {
    enum { LDGS = Ktraits::LDGS };
    enum { NUM_ELTS = Ktraits::ELTS_PER_LDG };
    enum { WARPS_M = Ktraits::WARPS_M };
    enum { WARPS_N = Ktraits::WARPS_N };

    using input_t = typename Ktraits::input_t;
    using weight_t = typename Ktraits::weight_t;
    using compute_t = typename Ktraits::compute_t;
    using output_t = typename Ktraits::output_t;
    using index_t = typename Ktraits::index_t;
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

    // Objects for weight grads
    Cvec dzy_sum[LDGS];
    memset(dzy_sum, 0, sizeof(dzy_sum));

    // Objects for stats reductions
    using reduce_t = typename Ktraits::Reducer::Type;
    using Reducer = DynamicReducer<reduce_t, WARPS_M, WARPS_N>;
    constexpr int SMEM_BYTES = Reducer::SMEM_BYTES > 0 ? Reducer::SMEM_BYTES : 1;
    __shared__ char smem_[SMEM_BYTES];
    Reducer reducer(params, bidm, bidn, warp_m, warp_n, lane, smem_);
    Sum<reduce_t> sum;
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

    for (int cta_row = bidm * bdimm; cta_row < params.rows; cta_row += gdimm) {
        const int row = cta_row + warp_m;
        compute_t rs = 0.f;
        if (row < params.rows) {
            rs = static_cast<const compute_t *>(params.rs)[row];
        }

        Cvec dy[LDGS];
        Cvec y[LDGS];
        compute_t mdy = 0.f;
        compute_t mdyy = 0.f;

#pragma unroll
        for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
             it++, col += gdimn * NUM_ELTS) {
            Ivec x;
            Ovec dz;
            x.load_from_elts(params.x, row * params.cols + col, params.cols - col);
            dz.load_from_elts(params.dz, row * params.cols + col, params.cols - col);
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                compute_t x_ij = x.data.elt[jt];
                compute_t y_ij = rs * (x_ij);
                compute_t g_ij = gamma[it].data.elt[jt];
                compute_t dz_ij = dz.data.elt[jt];
                compute_t dy_ij = g_ij * dz_ij;

                y[it].data.elt[jt] = y_ij;
                dy[it].data.elt[jt] = dy_ij;

                mdy += dy_ij;
                mdyy += dy_ij * y_ij;

                dzy_sum[it].data.elt[jt] += dz_ij * y_ij;
            }
        }

        // Reduce over row
        reduce_t result = reducer.allreduce({mdy, mdyy}, sum);
        mdy = Get<0>::of<reduce_t, compute_t>(result) * rn;
        mdyy = Get<1>::of<reduce_t, compute_t>(result) * rn;

// Compute dx
#pragma unroll
        for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && row < params.rows && col < params.cols;
             it++, col += gdimn * NUM_ELTS) {
            Ivec dx;
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                compute_t dy_ij = dy[it].data.elt[jt];
                compute_t y_ij = y[it].data.elt[jt];
                dx.data.elt[jt] = rs * (dy_ij - (mdyy * y_ij));
            }
            dx.store_to_elts(params.dx, row * params.cols + col, params.cols - col);
        }
    }

    if constexpr (WARPS_M == 1) {
// Write out local weight grad contributions
#pragma unroll
        for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && col < params.cols;
             it++, col += gdimn * NUM_ELTS) {
            dzy_sum[it].store_to_elts(params.dgamma_part, bidm * params.cols + col,
                                      params.cols - col);
        }
    } else {
        // Reduce weight grad contributions within CTA before writing
        __shared__ Cvec vecs_shared[LDGS][WARPS_M][WARPS_N][THREADS_PER_WARP + 1];

        // Reduce dzy
        __syncthreads();
#pragma unroll
        for (int it = 0, col = gidn * NUM_ELTS; it < LDGS && col < params.cols;
             it++, col += gdimn * NUM_ELTS) {
            if (it != warp_m) {
                dzy_sum[it].store_to(&vecs_shared[it][warp_m][warp_n][lane]);
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = warp_m, col = (gidn + it * gdimn) * NUM_ELTS; it < LDGS && col < params.cols;
             it += WARPS_M, col += WARPS_M * gdimn * NUM_ELTS) {
#pragma unroll
            for (int kt = 0; kt < WARPS_M; kt++) {
                if (kt != warp_m) {
#pragma unroll
                    for (int jt = 0; jt < NUM_ELTS; jt++) {
                        dzy_sum[it].data.elt[jt] += vecs_shared[it][kt][warp_n][lane].data.elt[jt];
                    }
                }
            }
            dzy_sum[it].store_to_elts(params.dgamma_part, bidm * params.cols + col,
                                      params.cols - col);
        }
    }
}

template <typename weight_t, typename compute_t, uint32_t WARPS_M, uint32_t WARPS_N,
          uint32_t BYTES_PER_LDG, uint32_t THREADS_PER_WARP>
__global__ __launch_bounds__(
    WARPS_M *WARPS_N *THREADS_PER_WARP) void rmsnorm_bwd_finalize_general_kernel(BwdParams params) {
    enum { NUM_ELTS = BYTES_PER_LDG / sizeof(compute_t) };
    using Wvec = Vec<weight_t, NUM_ELTS>;
    using Cvec = Vec<compute_t, NUM_ELTS>;

    const int lane = threadIdx.x % THREADS_PER_WARP;
    const int warp_m = threadIdx.y;
    const int warp_n = threadIdx.x / THREADS_PER_WARP;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Load grad contributions and accumulate locally
    Cvec dgamma;
    dgamma.clear();
    for (int row = warp_m; row < params.ctas_per_col && col < params.cols; row += WARPS_M) {
        Cvec dgamma_part;
        dgamma_part.load_from_elts(params.dgamma_part, row * params.cols + col, params.cols - col);
#pragma unroll
        for (int jt = 0; jt < NUM_ELTS; jt++) {
            dgamma.data.elt[jt] += dgamma_part.data.elt[jt];
        }
    }

    // Reduce dgamma within CTA
    __shared__ Cvec vecs_shared[WARPS_M][WARPS_N][THREADS_PER_WARP + 1];
    dgamma.store_to(&vecs_shared[warp_m][warp_n][lane]);
#pragma unroll
    for (int nrows = WARPS_M / 2; nrows > 0; nrows /= 2) {
        __syncthreads();
        if (warp_m < nrows) {
#pragma unroll
            for (int jt = 0; jt < NUM_ELTS; jt++) {
                vecs_shared[warp_m][warp_n][lane].data.elt[jt] +=
                    vecs_shared[warp_m + nrows][warp_n][lane].data.elt[jt];
            }
        }
    }
    if (warp_m == 0 && col < params.cols) {
        Wvec dgamma_out;
        vecs_shared[warp_m][warp_n][lane].to(dgamma_out);
        dgamma_out.store_to_elts(params.dgamma, col, params.cols - col);
    }
}

}  // namespace rmsnorm
}  // namespace transformer_engine
"""

_CUDA_LAUNCH = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <ATen/ATen.h>
#include <algorithm>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

#define NVTE_CHECK_CUDA(expr)                                                        \
    do {                                                                             \
        const cudaError_t status_NVTE_CHECK_CUDA = (expr);                           \
        TORCH_CHECK(status_NVTE_CHECK_CUDA == cudaSuccess,                            \
                    "CUDA Error: ", cudaGetErrorString(status_NVTE_CHECK_CUDA));     \
    } while (false)

namespace transformer_engine {
namespace rmsnorm {

using BwdFunction = std::function<void(LaunchParams<BwdParams> &, const bool)>;
using FunctionKey = uint64_t;
using BwdTunedRegistry = std::unordered_map<FunctionKey, BwdFunction>;
using BwdGeneralRegistry = std::unordered_map<FunctionKey, std::map<uint64_t, BwdFunction>>;

BwdTunedRegistry BWD_TUNED_FUNCS;
BwdGeneralRegistry BWD_GENERAL_FUNCS;

template <typename T> struct TypeId{};
template <> struct TypeId<fp16>{ constexpr static uint32_t Value = 0; };
template <> struct TypeId<bf16>{ constexpr static uint32_t Value = 1; };
template <> struct TypeId<fp32>{ constexpr static uint32_t Value = 2; };

template <typename T, int S> struct Type2Key{
    constexpr static uint32_t Value = TypeId<T>::Value << S;
};
template <typename T> struct WeightType2Key : public Type2Key<T, 0>{};
template <typename T> struct InputType2Key : public Type2Key<T, 2>{};
template <typename T> struct OutputType2Key : public Type2Key<T, 4>{};
template <typename T> struct ComputeType2Key : public Type2Key<T, 6>{};

template <typename W, typename I, typename O, typename C>
struct Types2Key{
    constexpr static uint32_t Value = WeightType2Key<W>::Value | InputType2Key<I>::Value |
                                      OutputType2Key<O>::Value | ComputeType2Key<C>::Value;
    constexpr static inline uint64_t get(const uint64_t hidden_size){
        constexpr uint64_t type_key = Value;
        return (type_key << 32) | hidden_size;
    }
};

template <typename W, typename I, typename O, typename C, uint64_t HIDDEN_SIZE>
struct BwdTunedRegistrar {
    explicit BwdTunedRegistrar(BwdFunction f) {
        uint64_t key = Types2Key<W, I, O, C>::get(HIDDEN_SIZE);
        BWD_TUNED_FUNCS.insert({key, f});
    }
};

template <typename W, typename I, typename O, typename C, uint64_t HIDDEN_SIZE>
struct BwdGeneralRegistrar {
    explicit BwdGeneralRegistrar(BwdFunction f) {
        uint64_t key = Types2Key<W, I, O, C>::get(0);
        BWD_GENERAL_FUNCS[key].insert({HIDDEN_SIZE, f});
    }
};

// Type key without a compile-time type list: mirrors layer_norm::get_key.
enum class DType { kFloat16 = 0, kBFloat16 = 1, kFloat32 = 2 };

uint64_t get_key(DType wtype, DType itype, DType otype, DType ctype, uint64_t hidden_size) {
    uint64_t type_key = static_cast<uint32_t>(wtype) | (static_cast<uint32_t>(itype) << 2) |
                        (static_cast<uint32_t>(otype) << 4) | (static_cast<uint32_t>(ctype) << 6);
    return (type_key << 32) | hidden_size;
}

}  // namespace rmsnorm
}  // namespace transformer_engine

using namespace transformer_engine::rmsnorm;

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int CTAS_PER_ROW, int WARPS_M, int WARPS_N,
          int BYTES_PER_LDG_MAIN, int BYTES_PER_LDG_FINAL>
void launch_tuned_(LaunchParams<BwdParams> &launch_params, const bool configure_params) {
    using Kernel_traits =
        rmsnorm::Kernel_traits<weight_t, input_t, output_t, compute_t, index_t, HIDDEN_SIZE,
                               CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG_MAIN>;
    auto kernel = &rmsnorm_bwd_tuned_kernel<Kernel_traits>;

    if (configure_params) {
        int ctas_per_sm;
        cudaError status_ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &ctas_per_sm, kernel, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES);
        launch_params.params.ctas_per_row = CTAS_PER_ROW;
        launch_params.params.ctas_per_col =
            launch_params.multiprocessorCount * ctas_per_sm / launch_params.params.ctas_per_row;
        launch_params.barrier_size = 0;
        launch_params.workspace_bytes = 0;
        if (Kernel_traits::CTAS_PER_ROW > 1) {
            launch_params.barrier_size = 2 * launch_params.params.ctas_per_col;
            launch_params.workspace_bytes = launch_params.params.ctas_per_col *
                                            Kernel_traits::WARPS_M * Kernel_traits::CTAS_PER_ROW *
                                            sizeof(typename Kernel_traits::reduce_t) * 2;
        }
        return;
    }

    if (Kernel_traits::SMEM_BYTES >= 48 * 1024) {
        NVTE_CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             Kernel_traits::SMEM_BYTES));
    }
    auto stream = launch_params.stream;
    auto ctas_per_col = launch_params.params.ctas_per_col;
    auto ctas_per_row = launch_params.params.ctas_per_row;

    if (ctas_per_row == 1) {
        kernel<<<ctas_per_col, Kernel_traits::THREADS_PER_CTA, Kernel_traits::SMEM_BYTES, stream>>>(
            launch_params.params);
    } else {
        dim3 grid(ctas_per_row * ctas_per_col);
        dim3 block(Kernel_traits::THREADS_PER_CTA);
        void *params_ = reinterpret_cast<void *>(&launch_params.params);
        cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), grid, block,
                                    reinterpret_cast<void **>(&params_), Kernel_traits::SMEM_BYTES,
                                    stream);
    }

    using Kernel_traits_f =
        Kernel_traits_finalize<HIDDEN_SIZE, weight_t, input_t, output_t, compute_t, index_t,
                               32 * 32,  // THREADS_PER_CTA
                               BYTES_PER_LDG_FINAL>;

    auto kernel_f = &rmsnorm::rmsnorm_bwd_finalize_tuned_kernel<Kernel_traits_f>;
    kernel_f<<<Kernel_traits_f::CTAS, Kernel_traits_f::THREADS_PER_CTA, 0, stream>>>(
        launch_params.params);
}

template <typename weight_t, typename input_t, typename output_t, typename compute_t,
          typename index_t, int HIDDEN_SIZE, int WARPS_M, int WARPS_N, int BYTES_PER_LDG_MAIN,
          int BYTES_PER_LDG_FINAL>
void launch_general_(LaunchParams<BwdParams> &launch_params, const bool configure_params) {
    auto ceil_div = [](int x, int y) -> int { return (x + y - 1) / y; };

    // Instantiate kernel
    using Kernel_traits = Kernel_traits<weight_t, input_t, output_t, compute_t, index_t,
                                        HIDDEN_SIZE, 1, WARPS_M, WARPS_N, BYTES_PER_LDG_MAIN>;
    auto kernel = &rmsnorm_bwd_general_kernel<Kernel_traits>;

    // Configure kernel params
    const int rows = launch_params.params.rows;
    const int cols = launch_params.params.cols;
    int ctas_per_col = launch_params.params.ctas_per_col;
    int ctas_per_row = launch_params.params.ctas_per_row;
    if (configure_params) {
        int ctas_per_sm;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_per_sm, kernel,
                                                      Kernel_traits::THREADS_PER_CTA, 0);
        const int max_ctas = launch_params.multiprocessorCount * ctas_per_sm;
        ctas_per_row = ceil_div(cols, HIDDEN_SIZE);
        ctas_per_col = std::min(ceil_div(rows, WARPS_M), max_ctas / ctas_per_row);
        launch_params.params.ctas_per_row = ctas_per_row;
        launch_params.params.ctas_per_col = ctas_per_col;

        launch_params.barrier_size = 0;
        launch_params.workspace_bytes = 0;
        if (launch_params.params.ctas_per_row > 1) {
            launch_params.barrier_size = 2 * ctas_per_col;
            launch_params.workspace_bytes = (ctas_per_col * WARPS_M * ctas_per_row *
                                             sizeof(typename Kernel_traits::reduce_t) * 2);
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

    // Launch finalization kernel
    constexpr uint32_t WARPS_M_FINAL = 4;
    constexpr uint32_t WARPS_N_FINAL = 1;
    constexpr uint32_t ELTS_N_PER_CTA_FINAL =
        (Kernel_traits::THREADS_PER_WARP * WARPS_N_FINAL * BYTES_PER_LDG_FINAL / sizeof(compute_t));
    auto kernel_final =
        &rmsnorm_bwd_finalize_general_kernel<weight_t, compute_t, WARPS_M_FINAL, WARPS_N_FINAL,
                                             BYTES_PER_LDG_FINAL, Kernel_traits::THREADS_PER_WARP>;
    dim3 block_final(Kernel_traits::THREADS_PER_WARP * WARPS_N_FINAL, WARPS_M_FINAL);
    dim3 grid_final(ceil_div(cols, ELTS_N_PER_CTA_FINAL), 1);
    kernel_final<<<grid_final, block_final, 0, stream>>>(launch_params.params);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

#define REGISTER_BWD_TUNED_LAUNCHER(                                                               \
    HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW, WARPS_M, WARPS_N, BYTES_PER_LDG,        \
                                                                BYTES_PER_LDG_FINALIZE)            \
    void rmsnorm_bwd_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(                  \
            LaunchParams<BwdParams>                                                                \
            &launch_params,                                                                        \
            const bool configure_params) {                                                         \
        launch_tuned_<WTYPE, ITYPE, OTYPE, CTYPE, uint32_t, HIDDEN_SIZE, CTAS_PER_ROW,              \
                WARPS_M, WARPS_N, BYTES_PER_LDG,                                                   \
                BYTES_PER_LDG_FINALIZE>(launch_params, configure_params);                          \
    }                                                                                              \
    static BwdTunedRegistrar<WTYPE, ITYPE, OTYPE, CTYPE, HIDDEN_SIZE>                              \
                reg_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(                   \
                rmsnorm_bwd_tuned_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE)

#define REGISTER_BWD_GENERAL_LAUNCHER(                                                             \
    HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, WARPS_M, WARPS_N, BYTES_PER_LDG,                      \
                                                                BYTES_PER_LDG_FINALIZE)            \
    void rmsnorm_bwd_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(                \
            LaunchParams<BwdParams>                                                                \
            &launch_params,                                                                        \
            const bool configure_params) {                                                         \
        launch_general_<WTYPE, ITYPE, OTYPE, CTYPE, uint32_t, HIDDEN_SIZE, WARPS_M, WARPS_N,        \
                BYTES_PER_LDG,                                                                     \
                BYTES_PER_LDG_FINALIZE>(launch_params, configure_params);                          \
    }                                                                                              \
    static BwdGeneralRegistrar<WTYPE, ITYPE, OTYPE, CTYPE, HIDDEN_SIZE>                            \
                reg_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE(                 \
                rmsnorm_bwd_general_##HIDDEN_SIZE##_##WTYPE##_##ITYPE##_##OTYPE##_##CTYPE)

////////////////////////////////////////////////////////////////////////////////////////////////////

// Create rmsnorm tuned launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, CTAS_PER_ROW, ...
//                             WARPS_M, WARPS_N, BYTES_PER_LDG, BYTES_PER_LDG_FINAL

REGISTER_BWD_TUNED_LAUNCHER(512, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(512, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(512, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4);

REGISTER_BWD_TUNED_LAUNCHER(768, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(768, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(768, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4);

REGISTER_BWD_TUNED_LAUNCHER(1024, fp32, fp32, fp32, fp32, 1, 4, 1, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(1024, fp16, fp16, fp16, fp32, 1, 4, 1, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(1024, bf16, bf16, bf16, fp32, 1, 4, 1, 16, 4);

REGISTER_BWD_TUNED_LAUNCHER(2048, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(2048, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(2048, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4);

REGISTER_BWD_TUNED_LAUNCHER(4096, fp32, fp32, fp32, fp32, 1, 1, 4, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(4096, fp16, fp16, fp16, fp32, 1, 1, 4, 16, 4);
REGISTER_BWD_TUNED_LAUNCHER(4096, bf16, bf16, bf16, fp32, 1, 1, 4, 16, 4);

// Create rmsnorm general launch function and register. Macro signature:
//  HIDDEN_SIZE, WTYPE, ITYPE, OTYPE, CTYPE, ...
//                             WARPS_M, WARPS_N, BYTES_PER_LDG, BYTES_PER_LDG_FINAL

REGISTER_BWD_GENERAL_LAUNCHER(128, fp32, fp32, fp32, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(128, fp16, fp16, fp16, fp32, 4, 1, 8, 4);
REGISTER_BWD_GENERAL_LAUNCHER(128, fp16, fp32, fp16, fp32, 4, 1, 8, 4);
REGISTER_BWD_GENERAL_LAUNCHER(128, bf16, bf16, bf16, fp32, 4, 1, 8, 4);
REGISTER_BWD_GENERAL_LAUNCHER(128, bf16, fp32, bf16, fp32, 4, 1, 8, 4);

REGISTER_BWD_GENERAL_LAUNCHER(512, fp32, fp32, fp32, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(512, fp16, fp16, fp16, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(512, fp16, fp32, fp16, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(512, bf16, bf16, bf16, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(512, bf16, fp32, bf16, fp32, 4, 1, 16, 4);

REGISTER_BWD_GENERAL_LAUNCHER(1024, fp32, fp32, fp32, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(1024, fp16, fp16, fp16, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(1024, fp16, fp32, fp16, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(1024, bf16, bf16, bf16, fp32, 4, 1, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(1024, bf16, fp32, bf16, fp32, 4, 1, 16, 4);

REGISTER_BWD_GENERAL_LAUNCHER(2048, fp32, fp32, fp32, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(2048, fp16, fp16, fp16, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(2048, fp16, fp32, fp16, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(2048, bf16, bf16, bf16, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(2048, bf16, fp32, bf16, fp32, 1, 4, 16, 4);

REGISTER_BWD_GENERAL_LAUNCHER(4096, fp32, fp32, fp32, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(4096, fp16, fp16, fp16, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(4096, fp16, fp32, fp16, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(4096, bf16, bf16, bf16, fp32, 1, 4, 16, 4);
REGISTER_BWD_GENERAL_LAUNCHER(4096, bf16, fp32, bf16, fp32, 1, 4, 16, 4);

////////////////////////////////////////////////////////////////////////////////////////////////////

namespace transformer_engine {
namespace rmsnorm {

BwdFunction &get_bwd_launcher(DType wtype, DType itype, DType otype, DType ctype,
                              uint32_t hidden_size, uint32_t batch_size) {
    // Look for tuned kernel
    auto tuned_key = get_key(wtype, itype, otype, ctype, hidden_size);
    if (batch_size % 4 == 0 && BWD_TUNED_FUNCS.count(tuned_key) > 0) {
        return BWD_TUNED_FUNCS.at(tuned_key);
    }

    // Pick general kernel
    auto general_key = get_key(wtype, itype, otype, ctype, 0);
    TORCH_CHECK(BWD_GENERAL_FUNCS.count(general_key) > 0, "BWD: Unsupported types.");
    auto &general_func_map = BWD_GENERAL_FUNCS.at(general_key);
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

static DType torch_to_dtype(at::ScalarType t) {
    switch (t) {
        case at::kFloat: return DType::kFloat32;
        case at::kHalf: return DType::kFloat16;
        case at::kBFloat16: return DType::kBFloat16;
        default: TORCH_CHECK(false, "unsupported dtype");
    }
}

std::vector<at::Tensor> rmsnorm_bwd(const at::Tensor &dz, const at::Tensor &x,
                                    const at::Tensor &rsigma, const at::Tensor &gamma) {
    TORCH_CHECK(x.dim() == 2);
    TORCH_CHECK(dz.sizes() == x.sizes());
    TORCH_CHECK(rsigma.scalar_type() == at::kFloat);

    const int64_t rows = x.size(0);
    const int64_t cols = x.size(1);
    const int64_t hidden_size = gamma.size(0);
    TORCH_CHECK(hidden_size == cols);

    auto itype = torch_to_dtype(x.scalar_type());
    auto wtype = torch_to_dtype(gamma.scalar_type());
    auto otype = wtype;
    auto ctype = DType::kFloat32;

    auto dx = at::empty_like(x);
    auto dgamma = at::empty_like(gamma);

    LaunchParams<BwdParams> launch_params;
    launch_params.stream = c10::cuda::getCurrentCUDAStream();
    int device;
    NVTE_CHECK_CUDA(cudaGetDevice(&device));
    cudaDeviceProp prop;
    NVTE_CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
    launch_params.multiprocessorCount = prop.multiProcessorCount;

    auto launcher = get_bwd_launcher(wtype, itype, otype, ctype, hidden_size, rows);

    BwdParams &params = launch_params.params;
    params.rows = rows;
    params.cols = cols;
    params.x = x.data_ptr();
    params.mu = nullptr;
    params.rs = rsigma.data_ptr();
    params.gamma = gamma.data_ptr();
    params.dz = dz.data_ptr();
    params.dx = dx.data_ptr();
    params.dbeta = nullptr;
    params.dgamma = dgamma.data_ptr();
    params.dbeta_part = nullptr;
    params.dgamma_part = nullptr;
    params.workspace = nullptr;
    params.barrier = nullptr;
    params.ctas_per_col = 0;
    params.ctas_per_row = 1;

    // Query the kernel-specific launch parameters.
    launcher(launch_params, true);

    auto fp32_opts = x.options().dtype(at::kFloat);
    auto dgamma_part = at::empty({launch_params.params.ctas_per_col, hidden_size}, fp32_opts);
    params.dgamma_part = dgamma_part.data_ptr();

    at::Tensor workspace, barrier;
    if (launch_params.barrier_size > 0) {
        workspace = at::empty({static_cast<int64_t>(launch_params.workspace_bytes)},
                              x.options().dtype(at::kByte));
        barrier = at::zeros({static_cast<int64_t>(launch_params.barrier_size)},
                            x.options().dtype(at::kInt));
        params.workspace = workspace.data_ptr();
        params.barrier = reinterpret_cast<int *>(barrier.data_ptr());
    }

    // Launch the kernel.
    launcher(launch_params, false);

    return {dx, dgamma};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_bwd", &rmsnorm_bwd, "RMSNorm backward");
}
"""

_MODULE = None


def _get_module():
    global _MODULE
    if _MODULE is None:
        _MODULE = load_inline(
            name="te_rmsnorm_bwd",
            cpp_sources="",
            cuda_sources=_CUDA_UTILS + _CUDA_TRAITS + _CUDA_KERNELS + _CUDA_LAUNCH,
            functions=None,
            extra_cuda_cflags=[
                # The flags TransformerEngine's CMake applies to this
                # translation unit: -O3 and --expt-relaxed-constexpr
                # (--use_fast_math is set only on the fused_softmax sources).
                "-O3",
                "--expt-relaxed-constexpr",
                # TransformerEngine's own build does not define these; the
                # kernels rely on the implicit half/bfloat16 <-> float
                # conversions and operators that they suppress.
                "-U__CUDA_NO_HALF_OPERATORS__",
                "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_OPERATORS__",
                "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            ],
            with_cuda=True,
            verbose=False,
        )
    return _MODULE


def optimized_impl(*, dz, x, rsigma, gamma):
    """Gradients of y = x * rsigma * gamma with respect to x and gamma.

    dz, x: (N, H); rsigma: (N,) float32; gamma: (H,).
    Returns (dx, dgamma) in the dtype of x and gamma respectively.
    """
    mod = _get_module()
    dx, dgamma = mod.rmsnorm_bwd(
        dz.contiguous(), x.contiguous(), rsigma.contiguous(), gamma.contiguous()
    )
    return dx, dgamma
