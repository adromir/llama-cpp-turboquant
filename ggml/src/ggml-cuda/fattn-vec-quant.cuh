#pragma once

#include "common-reduce.cuh"
#include "common-float.cuh"
#include "common-math.cuh"

#include "fattn-common.cuh"
#include "vecdotq.cuh"
#include "turbo-quant.cuh"

typedef float (*vec_dot_KQ_t)(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds);

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f16(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const half2 * K_h2 = (const half2 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) half2 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_h2 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            ggml_cuda_mad(sum,                tmp[k_KQ_1] , ((const half2  *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            ggml_cuda_mad(sum, __half22float2(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_bf16(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8 , const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const nv_bfloat162 * K_bf16 = (const nv_bfloat162 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
        __align__(16) nv_bfloat162 tmp[cpy_ne];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_bf16 + k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
#ifdef V_DOT2_F32_F16_AVAILABLE
            // FIXME replace macros in vector FA kernel with templating and use FP32 for BF16
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), __half22float2(((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]));
#else
            ggml_cuda_mad(sum, ggml_cuda_cast<float2>(tmp[k_KQ_1]), ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_f8_e4m3(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const uint8_t * K_f8 = (const uint8_t *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D; k_KQ_0 += nthreads*4) {
        uint8_t tmp[4];
        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, K_f8 + k_KQ_0 + (threadIdx.x % nthreads)*4);
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < 4; ++k_KQ_1) {
            const float k = ggml_cuda_f8_e4m3_to_fp32(tmp[k_KQ_1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            sum += k * __half2float(((const half *) Q_v)[k_KQ_0/nthreads + k_KQ_1]);
#else
            sum += k * ((const float *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q4_0 * K_q4_0 = (const block_q4_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_0;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q4_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        sum += __half2float(K_q4_0[ib].d) * (sumi*Q_ds.x - (8/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q4_1(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q4_1 * K_q4_1 = (const block_q4_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI4_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q4_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q4_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q5_0 * K_q5_0 = (const block_q5_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_0;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int), 2>(&v, K_q5_0[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int), 2>(&vh, K_q5_0[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += __half2float(K_q5_0[ib].d) * (sumi*Q_ds.x - (16/QI8_1)*Q_ds.y);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q5_1(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q5_1 * K_q5_1 = (const block_q5_1 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib    = k_KQ /  QI8_1;
        const int iqs4  = k_KQ %  QI5_1;
        const int iqs8  = k_KQ %  QI8_1;
        const int shift = k_KQ & (QI8_1/2);

        int v;
        ggml_cuda_memcpy_1<sizeof(int)>(&v, K_q5_1[ib].qs + sizeof(int)*iqs4);
        v = (v >> shift) & 0x0F0F0F0F;

        {
            int vh;
            ggml_cuda_memcpy_1<sizeof(int)>(&vh, K_q5_1[ib].qh);
            vh >>= iqs8 * QI5_0;

            v |= (vh <<  4) & 0x00000010; // 0 ->  4
            v |= (vh << 11) & 0x00001000; // 1 -> 12
            v |= (vh << 18) & 0x00100000; // 2 -> 20
            v |= (vh << 25) & 0x10000000; // 3 -> 28
        }

        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 K_dm = __half22float2(K_q5_1[ib].dm);
        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];

        sum += K_dm.x*Q_ds.x*sumi + K_dm.y*Q_ds.y/QI8_1;
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_q8_0(
    const char * GGML_CUDA_RESTRICT K_c, const void * GGML_CUDA_RESTRICT Q_v, const int * GGML_CUDA_RESTRICT Q_q8, const void * GGML_CUDA_RESTRICT Q_ds_v) {

    const block_q8_0 * K_q8_0 = (const block_q8_0 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI8_0;
        const int iqs = k_KQ % QI8_0;

        int v;
        ggml_cuda_memcpy_1<sizeof(v), 2>(&v, K_q8_0[ib].qs + 4*iqs);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads], K_q8_0[ib].d, Q_d);
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_rocmfp4(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_rocmfp4 * K_rocmfp4 = (const block_rocmfp4 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

    if constexpr (nthreads == 1) {
#pragma unroll
        for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += QI8_1) {
            const int ib = k_KQ_0 / QI8_1;

            int sumi0 = 0;
            int sumi1 = 0;

#pragma unroll
            for (int iqs = 0; iqs < QI_ROCMFP4; ++iqs) {
                const int aux_q4 = rocmfp4_get_qs_i32(K_rocmfp4[ib].qs, iqs);
                const int2 v = rocmfp4_get_int_from_codebook_16(aux_q4, kvalues_rocmfp4);

                sumi0 = ggml_cuda_dp4a(v.x, Q_q8[k_KQ_0 + iqs], sumi0);
                sumi1 = ggml_cuda_dp4a(v.y, Q_q8[k_KQ_0 + QI_ROCMFP4 + iqs], sumi1);
            }

            const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0];
            const float d0 = rocmfp4_ue4m3_to_fp32_half_finite(K_rocmfp4[ib].e[0]);
            const float d1 = rocmfp4_ue4m3_to_fp32_half_finite(K_rocmfp4[ib].e[1]);
            sum += Q_ds.x * (d0*sumi0 + d1*sumi1);
        }

        return sum;
    }

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib   = k_KQ / QI8_1;
        const int iqs  = k_KQ % QI_ROCMFP4;
        const int half = (k_KQ / QI_ROCMFP4) & 1;

        const int aux_q4 = rocmfp4_get_qs_i32(K_rocmfp4[ib].qs, iqs);
        const int v = rocmfp4_get_low_int_from_codebook_16(aux_q4 >> (4*half), kvalues_rocmfp4);
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        const float d = rocmfp4_ue4m3_to_fp32_half_finite(K_rocmfp4[ib].e[half]);
        sum += d * Q_ds.x * sumi;
    }

    return sum;
}

template<int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_rocmfp4_fast(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_rocmfp4_fast * K_rocmfp4 = (const block_rocmfp4_fast *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

    if constexpr (nthreads == 1) {
#pragma unroll
        for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += QI8_1) {
            const int ib = k_KQ_0 / QI8_1;

            int sumi = 0;

#pragma unroll
            for (int iqs = 0; iqs < QI_ROCMFP4; ++iqs) {
                const int aux_q4 = rocmfp4_get_qs_i32(K_rocmfp4[ib].qs, iqs);
                const int2 v = rocmfp4_get_int_from_codebook_16(aux_q4, kvalues_rocmfp4);

                sumi = ggml_cuda_dp4a(v.x, Q_q8[k_KQ_0 + iqs], sumi);
                sumi = ggml_cuda_dp4a(v.y, Q_q8[k_KQ_0 + QI_ROCMFP4 + iqs], sumi);
            }

            const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0];
            const float d = rocmfp4_ue4m3_to_fp32_half_finite(K_rocmfp4[ib].e);
            sum += d * Q_ds.x * sumi;
        }

        return sum;
    }

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib   = k_KQ / QI8_1;
        const int iqs  = k_KQ % QI_ROCMFP4;
        const int half = (k_KQ / QI_ROCMFP4) & 1;

        const int aux_q4 = rocmfp4_get_qs_i32(K_rocmfp4[ib].qs, iqs);
        const int v = rocmfp4_get_low_int_from_codebook_16(aux_q4 >> (4*half), kvalues_rocmfp4);
        const int u = Q_q8[k_KQ_0/nthreads];

        const int sumi = ggml_cuda_dp4a(v, u, 0);

        const float2 Q_ds = ((const float2 *) Q_ds_v)[k_KQ_0/nthreads];
        const float d = rocmfp4_ue4m3_to_fp32_half_finite(K_rocmfp4[ib].e);
        sum += d * Q_ds.x * sumi;
    }

    return sum;
}

// Turbo3 KQ dot product: dequantize K from turbo3 blocks, dot with Q (float2/half2)
// Uses float Q path (like f16), not q8_1 integer path.
// Q_v is half2[] or float2[] with D/2 pairs, partitioned nthreads-strided.
//
// Matches the f16 pattern: outer loop steps by nthreads*cpy_ne, inner loop
// processes cpy_ne pairs per thread per iteration so Q_v and K indices stay aligned.
// elem0 = 2*k_KQ is always even, so elem0 and elem0+1 always share the same
// turbo3 block (ib), qs byte, and signs byte — loaded once per pair.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo3_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo3_0 * K_turbo = (const block_turbo3_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum       = 0.0f;
    float block_sum = 0.0f;
    float norm      = 0.0f;
    int   prev_ib   = -1;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;
            const int ib    = elem0 / QK_TURBO3;
            const int j0    = elem0 % QK_TURBO3;

            if (ib != prev_ib) {
                if (prev_ib >= 0) { sum += block_sum * norm; }
                prev_ib   = ib;
                norm      = __half2float(K_turbo[ib].norm);
                block_sum = 0.0f;
            }

            const uint8_t qs_byte  = K_turbo[ib].qs[j0 / 4];
            const uint8_t sgn_byte = K_turbo[ib].signs[j0 / 8];
            const int     shift    = (j0 % 4) * 2;
            const uint8_t idx0     = ((qs_byte >> shift)     & 0x3) | (((sgn_byte >> (j0 % 8))     & 0x1) << 2);
            const uint8_t idx1     = ((qs_byte >> (shift+2)) & 0x3) | (((sgn_byte >> (j0 % 8 + 1)) & 0x1) << 2);

            const float2 kv = make_float2(TURBO_CENTROIDS_3BIT[idx0], TURBO_CENTROIDS_3BIT[idx1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(block_sum, __float22half2_rn(kv), qv);
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            block_sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }
    if (prev_ib >= 0) { sum += block_sum * norm; }

    return sum;
}

// Turbo2 KQ dot product: dequantize K from turbo2 blocks, dot with Q (float2/half2)
// Same structure as turbo3 but reads 2-bit indices from qs only (no signs).
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo2_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo2_0 * K_turbo = (const block_turbo2_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum       = 0.0f;
    float block_sum = 0.0f;
    float norm      = 0.0f;
    int   prev_ib   = -1;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;
            const int ib    = elem0 / QK_TURBO2;
            const int j0    = elem0 % QK_TURBO2;

            if (ib != prev_ib) {
                if (prev_ib >= 0) { sum += block_sum * norm; }
                prev_ib   = ib;
                norm      = __half2float(K_turbo[ib].norm);
                block_sum = 0.0f;
            }

            const uint8_t qs_byte = K_turbo[ib].qs[j0 / 4];
            const int     shift   = (j0 % 4) * 2;
            const uint8_t idx0    = (qs_byte >> shift)     & 0x3;
            const uint8_t idx1    = (qs_byte >> (shift+2)) & 0x3;

            const float2 kv = make_float2(TURBO_CENTROIDS_2BIT[idx0], TURBO_CENTROIDS_2BIT[idx1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(block_sum, __float22half2_rn(kv), qv);
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            block_sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }
    if (prev_ib >= 0) { sum += block_sum * norm; }

    return sum;
}

// Turbo4 KQ dot product: dequantize K from turbo4 blocks, dot with Q (float2/half2)
// 4-bit nibble packed: qs[j/2] >> ((j%2)*4) & 0xF
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo4_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo4_0 * K_turbo = (const block_turbo4_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum       = 0.0f;
    float block_sum = 0.0f;
    float norm      = 0.0f;
    int   prev_ib   = -1;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;
            const int ib    = elem0 / QK_TURBO4;
            const int j0    = elem0 % QK_TURBO4;

            if (ib != prev_ib) {
                if (prev_ib >= 0) { sum += block_sum * norm; }
                prev_ib   = ib;
                norm      = __half2float(K_turbo[ib].norm);
                block_sum = 0.0f;
            }

            const uint8_t qs_byte = K_turbo[ib].qs[j0 / 2];
            const uint8_t idx0    = (qs_byte >> 0) & 0xF;
            const uint8_t idx1    = (qs_byte >> 4) & 0xF;

            const float2 kv = make_float2(TURBO_CENTROIDS_4BIT[idx0], TURBO_CENTROIDS_4BIT[idx1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(block_sum, __float22half2_rn(kv), qv);
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            block_sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }
    if (prev_ib >= 0) { sum += block_sum * norm; }

    return sum;
}

// TURBO6 KQ dot product: dequantize K from turbo6 blocks, dot with Q (float2/half2)
// 6-bit code = low nibble in qs[j/2] + high 2 bits in qh[j/4]. elem0 is even, so elem0
// and elem0+1 share one qs byte and one qh byte, same pair structure as turbo4.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo6_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo6_0 * K_turbo6 = (const block_turbo6_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum       = 0.0f;
    float block_sum = 0.0f;
    float norm      = 0.0f;
    int   prev_ib   = -1;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;
            const int ib    = elem0 / QK_TURBO6;
            const int j0    = elem0 % QK_TURBO6;

            if (ib != prev_ib) {
                if (prev_ib >= 0) { sum += block_sum * norm; }
                prev_ib   = ib;
                norm      = __half2float(K_turbo6[ib].norm);
                block_sum = 0.0f;
            }

            const uint8_t qs_byte = K_turbo6[ib].qs[j0 / 2];
            const uint8_t qh_byte = K_turbo6[ib].qh[j0 / 4];
            const int     hshift  = (j0 % 4) * 2;
            const uint8_t idx0    = ((qs_byte >> 0) & 0xF) | (((qh_byte >> hshift)       & 0x3) << 4);
            const uint8_t idx1    = ((qs_byte >> 4) & 0xF) | (((qh_byte >> (hshift + 2)) & 0x3) << 4);

            const float2 kv = make_float2(TURBO6_CENTROIDS[idx0], TURBO6_CENTROIDS[idx1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(block_sum, __float22half2_rn(kv), qv);
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            block_sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }
    if (prev_ib >= 0) { sum += block_sum * norm; }

    return sum;
}

// TURBO5 KQ dot product: dequantize K from turbo5 blocks, dot with Q (float2/half2)
// 5-bit code = low nibble in qs[j/2] + high bit in qh[j/8] (bit j%8). elem0 is even, so
// elem0 and elem0+1 share one qs byte and one qh byte, same pair structure as turbo6.
template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_turbo5_0(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_turbo5_0 * K_turbo5 = (const block_turbo5_0 *) K_c;
    GGML_UNUSED(Q_q8);
    GGML_UNUSED(Q_ds_v);

    constexpr int cpy_nb = ggml_cuda_get_max_cpy_bytes();
    constexpr int cpy_ne = cpy_nb / 4;

    float sum       = 0.0f;
    float block_sum = 0.0f;
    float norm      = 0.0f;
    int   prev_ib   = -1;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < D/2; k_KQ_0 += nthreads*cpy_ne) {
#pragma unroll
        for (int k_KQ_1 = 0; k_KQ_1 < cpy_ne; ++k_KQ_1) {
            const int k_KQ = k_KQ_0 + (threadIdx.x % nthreads)*cpy_ne + k_KQ_1;

            const int elem0 = k_KQ * 2;
            const int ib    = elem0 / QK_TURBO5;
            const int j0    = elem0 % QK_TURBO5;

            if (ib != prev_ib) {
                if (prev_ib >= 0) { sum += block_sum * norm; }
                prev_ib   = ib;
                norm      = __half2float(K_turbo5[ib].norm);
                block_sum = 0.0f;
            }

            const uint8_t qs_byte = K_turbo5[ib].qs[j0 / 2];
            const uint8_t qh_byte = K_turbo5[ib].qh[j0 / 8];
            const int     hshift  = j0 % 8;
            const uint8_t idx0    = turbo5_sm_to_code((qs_byte >> 0) & 0xF, (qh_byte >> hshift)       & 0x1);
            const uint8_t idx1    = turbo5_sm_to_code((qs_byte >> 4) & 0xF, (qh_byte >> (hshift + 1)) & 0x1);

            const float2 kv = make_float2(TURBO5_CENTROIDS[idx0], TURBO5_CENTROIDS[idx1]);
#ifdef V_DOT2_F32_F16_AVAILABLE
            const half2 qv = ((const half2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            ggml_cuda_mad(block_sum, __float22half2_rn(kv), qv);
#else
            const float2 qv = ((const float2 *) Q_v)[k_KQ_0/nthreads + k_KQ_1];
            block_sum += kv.x * qv.x + kv.y * qv.y;
#endif // V_DOT2_F32_F16_AVAILABLE
        }
    }
    if (prev_ib >= 0) { sum += block_sum * norm; }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_rocmfpx_fp3(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_rocmfp3 * K = (const block_rocmfp3 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI_ROCMFP3;
        const int iqs = k_KQ % QI_ROCMFP3;

        const int v_packed = rocmfpx_pack4_fp3_vec_cuda(K[ib].qs, iqs * 4);

        const int base     = 4 * iqs;
        const int half_idx = base < QK_ROCMFP3/2 ? 0 : 1;

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v_packed, &Q_q8[k_KQ_0/nthreads],
                 rocmfpx_ue4m3_to_fp32_finite(K[ib].e[half_idx]), Q_d);
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_rocmfpx_fp6(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_rocmfp6_device * K = (const block_rocmfp6_device *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI_ROCMFP6;
        const int iqs = k_KQ % QI_ROCMFP6;

        const int v = rocmfpx_pack4_fp6_device_vec_cuda(&K[ib], iqs * 4);
        const int half_idx = iqs / (QI_ROCMFP6/2);

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads],
                 rocmfpx_ue4m3_to_fp32_finite(K[ib].e[half_idx]), Q_d);
    }

    return sum;
}

template <int D, int nthreads>
static __device__ __forceinline__ float vec_dot_fattn_vec_KQ_rocmfpx_fp8(
    const char * __restrict__ K_c, const void * __restrict__ Q_v, const int * __restrict__ Q_q8, const void * __restrict__ Q_ds_v) {

    const block_rocmfp8 * K = (const block_rocmfp8 *) K_c;
    GGML_UNUSED(Q_v);

    float sum = 0.0f;

#pragma unroll
    for (int k_KQ_0 = 0; k_KQ_0 < int(D/sizeof(int)); k_KQ_0 += nthreads) {
        const int k_KQ = k_KQ_0 + (nthreads == WARP_SIZE ? threadIdx.x : threadIdx.x % nthreads);

        const int ib  = k_KQ / QI_ROCMFP8;
        const int iqs = k_KQ % QI_ROCMFP8;

        int v;
        memcpy(&v, K[ib].qs + 4*iqs, sizeof(v));

        const float2 * Q_ds = (const float2 *) Q_ds_v;
        const float Q_d = Q_ds[k_KQ_0/nthreads].x;

        sum += vec_dot_q8_0_q8_1_impl<float, 1>(&v, &Q_q8[k_KQ_0/nthreads],
                 rocmfpx_ue4m3_to_fp32_finite(K[ib].e), Q_d);
    }

    return sum;
}

template <typename Tds, int ni>
static __device__ __forceinline__ void quantize_q8_1_to_shared(
    const float * GGML_CUDA_RESTRICT x, const float scale, int * GGML_CUDA_RESTRICT yq32, void * GGML_CUDA_RESTRICT yds) {

    float vals[sizeof(int)] = {0.0f};
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l) {
        vals[l] = (ni == WARP_SIZE || threadIdx.x < ni) ? scale * x[4*threadIdx.x + l] : 0.0f;
    }

    float amax = fabsf(vals[0]);
    float sum  = vals[0];
#pragma unroll
    for (int l = 1; l < int(sizeof(int)); ++l) {
        amax = fmaxf(amax, fabsf(vals[l]));
        sum += vals[l];
    }
#pragma unroll
    for (int mask = QI8_1/2; mask > 0; mask >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, mask, 32));
        sum +=             ggml_cuda_shfl_xor(sum,  mask, 32);
    }

    const float d = amax / 127;
    int q32 = 0;
    int8_t * q8 = (int8_t *) &q32;

    if (d != 0.0f) {
#pragma unroll
        for (int l = 0; l < int(sizeof(int)); ++l) {
            q8[l] = roundf(vals[l] / d);
        }
    }

    yq32[threadIdx.x] = q32;
    if (threadIdx.x % QI8_1 == 0 && (ni == WARP_SIZE || threadIdx.x < ni)) {
        if (std::is_same<Tds, half2>::value) {
            ((half2  *) yds)[threadIdx.x/QI8_1] =  make_half2(d, sum);
        } else {
            ((float2 *) yds)[threadIdx.x/QI8_1] = make_float2(d, sum);
        }
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f16(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    if constexpr (std::is_same_v<T, half>) {
        ggml_cuda_memcpy_1<ne*sizeof(half)>(dst, (const half *) vx + i0);
    } else if constexpr (std::is_same_v<T, float>) {
        static_assert(ne % 2 == 0, "bad ne");
        __align__(16) half2 tmp[ne/2];
        ggml_cuda_memcpy_1<ne*sizeof(half)>(tmp, (const half *) vx + i0);
        float2 * dst_f2 = (float2 *) dst;
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            dst_f2[l] = __half22float2(tmp[l]);
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_bf16(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(std::is_same_v<T, float>, "BF16 V dequantization only supports float output");
    static_assert(ne % 2 == 0, "bad ne");
    __align__(16) nv_bfloat162 tmp[ne/2];
    ggml_cuda_memcpy_1<ne*sizeof(nv_bfloat16)>(tmp, (const nv_bfloat16 *) vx + i0);
    float2 * dst_f2 = (float2 *) dst;
#pragma unroll
    for (int l = 0; l < ne/2; ++l) {
        dst_f2[l] = ggml_cuda_cast<float2>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_f8_e4m3(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    static_assert(ne == 2 || ne == 4, "bad ne");
    static_assert(std::is_same_v<T, half> || std::is_same_v<T, float>, "unsupported type");
    ggml_fp8_e4m3_t tmp[ne];
    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, (const ggml_fp8_e4m3_t *) vx + i0);

#pragma unroll
    for (int l = 0; l < ne; ++l) {
        ((T *) dst)[l] = ggml_cuda_cast<T>(tmp[l]);
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q4_1(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q4_1 * x = (const block_q4_1 *) vx;

    const int64_t ib    =  i0          /  QK4_1;
    const int     iqs   =  i0          % (QK4_1/2);
    const int     shift = (i0 % QK4_1) / (QK4_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_0(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q5_0 * x = (const block_q5_0 *) vx;

    const int64_t ib    =  i0          /  QK5_0;
    const int     idq   =  i0          %  QK5_0;
    const int     iqs   =  i0          % (QK5_0/2);
    const int     shift = (i0 % QK5_0) / (QK5_0/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne, 2>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    q = __vsub4(q, 0x10101010);

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 d = __half2half2(x[ib].d);

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]);
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float d = x[ib].d;

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * q8[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_q5_1(const void * GGML_CUDA_RESTRICT vx, void * GGML_CUDA_RESTRICT dst, const int64_t i0) {
    const block_q5_1 * x = (const block_q5_1 *) vx;

    const int64_t ib    =  i0          /  QK5_1;
    const int     idq   =  i0          %  QK5_1;
    const int     iqs   =  i0          % (QK5_1/2);
    const int     shift = (i0 % QK5_1) / (QK5_1/2);

    int q;
    static_assert(ne == 2 || ne == 4, "bad ne");
    ggml_cuda_memcpy_1<ne>(&q, x[ib].qs + iqs);
    q >>= 4*shift;
    q &= 0x0F0F0F0F;

    {
        int qh;
        ggml_cuda_memcpy_1<ne>(&qh, x[ib].qh);
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            q |= ((qh >> (idq + l)) & 0x00000001) << (8*l + 4);
        }
    }

    const int8_t * q8 = (const int8_t *) &q;

    if constexpr (std::is_same_v<T, half>) {
#ifdef FP16_AVAILABLE
        const half2 dm = x[ib].dm;
        const half2 d  = __half2half2( __low2half(dm));
        const half2 m  = __half2half2(__high2half(dm));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(q8[l0 + 0], q8[l0 + 1]) + m;
        }
#else
        NO_DEVICE_CODE;
#endif // FP16_AVAILABLE
    } else if constexpr (std::is_same_v<T, float>) {
        const float2 dm = __half22float2(x[ib].dm);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = dm.x * q8[l] + dm.y;
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_rocmfp4(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_rocmfp4 * x = (const block_rocmfp4 *) vx;

    const int64_t ib   = i0 / QK_ROCMFP4;
    const int     pos  = i0 % QK_ROCMFP4;
    const int     iqs  = pos % (QK_ROCMFP4/2);
    const int     half_idx = pos / (QK_ROCMFP4/2);
    const int     shift = 4*half_idx;

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    int v[ne/4 > 1 ? ne/4 : 1];
#pragma unroll
    for (int l0 = 0; l0 < ne; l0 += 4) {
        int q;
        if constexpr (ne == 2) {
            ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs + l0);
        } else {
            ggml_cuda_memcpy_1<sizeof(q), 2>(&q, x[ib].qs + iqs + l0);
        }
        q = (q >> shift) & 0x0F0F0F0F;
        v[l0/4] = rocmfp4_get_low_int_from_codebook_16(q, kvalues_rocmfp4);
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 d = __float2half2_rn(rocmfp4_ue4m3_to_fp32_half_finite(x[ib].e[half_idx]));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            const int8_t * q8 = (const int8_t *) &v[l0/4];
            ((half2 *) dst)[l0/2] = d * make_half2(q8[(l0 & 3) + 0], q8[(l0 & 3) + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float d = rocmfp4_ue4m3_to_fp32_half_finite(x[ib].e[half_idx]);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            const int8_t * q8 = (const int8_t *) &v[l/4];
            ((float *) dst)[l] = d * q8[l & 3];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_rocmfp4_fast(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_rocmfp4_fast * x = (const block_rocmfp4_fast *) vx;

    const int64_t ib   = i0 / QK_ROCMFP4;
    const int     pos  = i0 % QK_ROCMFP4;
    const int     iqs  = pos % (QK_ROCMFP4/2);
    const int     half_idx = pos / (QK_ROCMFP4/2);
    const int     shift = 4*half_idx;

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    int v[ne/4 > 1 ? ne/4 : 1];
#pragma unroll
    for (int l0 = 0; l0 < ne; l0 += 4) {
        int q;
        if constexpr (ne == 2) {
            ggml_cuda_memcpy_1<ne, 2>(&q, x[ib].qs + iqs + l0);
        } else {
            ggml_cuda_memcpy_1<sizeof(q), 2>(&q, x[ib].qs + iqs + l0);
        }
        q = (q >> shift) & 0x0F0F0F0F;
        v[l0/4] = rocmfp4_get_low_int_from_codebook_16(q, kvalues_rocmfp4);
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
        const half2 d = __float2half2_rn(rocmfp4_ue4m3_to_fp32_half_finite(x[ib].e));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            const int8_t * q8 = (const int8_t *) &v[l0/4];
            ((half2 *) dst)[l0/2] = d * make_half2(q8[(l0 & 3) + 0], q8[(l0 & 3) + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
        const float d = rocmfp4_ue4m3_to_fp32_half_finite(x[ib].e);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            const int8_t * q8 = (const int8_t *) &v[l/4];
            ((float *) dst)[l] = d * q8[l & 3];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "bad type");
    }
}

// Turbo3 V dequantize: extract `ne` float/half values at position i0.
//
// Optimised for the ne==4 path (used by the VEC kernel with turbo3 V):
// i0 is always a multiple of 4 from the VEC kernel access pattern, so all 4
// elements share one qs byte and one signs byte — we load each once.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo3_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo3_0 * x = (const block_turbo3_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO3;
    const int     j0   = i0 % QK_TURBO3;
    const float   norm = __half2float(ggml_cuda_ldcs(&x[ib].norm));

    static_assert(ne == 2 || ne == 4, "bad ne");

    if constexpr (ne == 4) {
        // When j0 % 4 == 0 (always true from VEC kernel), all 4 elements share one
        // qs byte (4 elements per byte) and one signs byte (8 elements per byte).
        const uint8_t qs_byte  = ggml_cuda_ldcs(&x[ib].qs[j0 / 4]);
        const uint8_t sgn_byte = ggml_cuda_ldcs(&x[ib].signs[j0 / 8]);
        const int     shift_s  = j0 % 8;   // 0 or 4

        const uint8_t idx0 = ((qs_byte >> 0) & 0x3) | (((sgn_byte >> (shift_s+0)) & 0x1) << 2);
        const uint8_t idx1 = ((qs_byte >> 2) & 0x3) | (((sgn_byte >> (shift_s+1)) & 0x1) << 2);
        const uint8_t idx2 = ((qs_byte >> 4) & 0x3) | (((sgn_byte >> (shift_s+2)) & 0x1) << 2);
        const uint8_t idx3 = ((qs_byte >> 6) & 0x3) | (((sgn_byte >> (shift_s+3)) & 0x1) << 2);

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_3BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_3BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_3BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_3BIT[idx3] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_3BIT[idx0] * norm,
                TURBO_CENTROIDS_3BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_3BIT[idx2] * norm,
                TURBO_CENTROIDS_3BIT[idx3] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else { // ne == 2
#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            float v0 = turbo3_dequant_element(&x[ib], j0,   norm);
            float v1 = turbo3_dequant_element(&x[ib], j0+1, norm);
            ((half2 *) dst)[0] = make_half2(__float2half(v0), __float2half(v1));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float *) dst)[0] = turbo3_dequant_element(&x[ib], j0,   norm);
            ((float *) dst)[1] = turbo3_dequant_element(&x[ib], j0+1, norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }
}

// Turbo2 V dequantize: extract `ne` float/half values at position i0.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo2_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo2_0 * x = (const block_turbo2_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO2;
    const int     j0   = i0 % QK_TURBO2;
    const float   norm = __half2float(ggml_cuda_ldcs(&x[ib].norm));

    static_assert(ne == 2 || ne == 4, "bad ne");

    if constexpr (ne == 4) {
        const uint8_t qs_byte = ggml_cuda_ldcs(&x[ib].qs[j0 / 4]);

        const uint8_t idx0 = (qs_byte >> 0) & 0x3;
        const uint8_t idx1 = (qs_byte >> 2) & 0x3;
        const uint8_t idx2 = (qs_byte >> 4) & 0x3;
        const uint8_t idx3 = (qs_byte >> 6) & 0x3;

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_2BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_2BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_2BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_2BIT[idx3] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_2BIT[idx0] * norm,
                TURBO_CENTROIDS_2BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_2BIT[idx2] * norm,
                TURBO_CENTROIDS_2BIT[idx3] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else { // ne == 2
#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            float v0 = turbo2_dequant_element(&x[ib], j0,   norm);
            float v1 = turbo2_dequant_element(&x[ib], j0+1, norm);
            ((half2 *) dst)[0] = make_half2(__float2half(v0), __float2half(v1));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float *) dst)[0] = turbo2_dequant_element(&x[ib], j0,   norm);
            ((float *) dst)[1] = turbo2_dequant_element(&x[ib], j0+1, norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }
}

// Turbo4 V dequantize: extract `ne` float/half values at position i0.
// 4-bit nibble packed, block size 128.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo4_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo4_0 * x = (const block_turbo4_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO4;
    const int     j0   = i0 % QK_TURBO4;
    const float   norm = __half2float(ggml_cuda_ldcs(&x[ib].norm));

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    if constexpr (ne == 4) {
        // j0 is always a multiple of 4 from the VEC kernel access pattern.
        // 4 consecutive elements span 2 qs bytes: j0/2 and j0/2+1.
        const uint8_t qs_byte0 = ggml_cuda_ldcs(&x[ib].qs[j0 / 2]);      // elements j0, j0+1
        const uint8_t qs_byte1 = ggml_cuda_ldcs(&x[ib].qs[j0 / 2 + 1]);  // elements j0+2, j0+3

        const uint8_t idx0 = (qs_byte0 >> 0) & 0xF;
        const uint8_t idx1 = (qs_byte0 >> 4) & 0xF;
        const uint8_t idx2 = (qs_byte1 >> 0) & 0xF;
        const uint8_t idx3 = (qs_byte1 >> 4) & 0xF;

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx3] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_4BIT[idx0] * norm,
                TURBO_CENTROIDS_4BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_4BIT[idx2] * norm,
                TURBO_CENTROIDS_4BIT[idx3] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else if constexpr (ne == 8) {
        // j0 is always a multiple of 8 from the VEC kernel access pattern.
        // 8 consecutive elements span 4 qs bytes: j0/2 .. j0/2+3.
        const uint8_t qs_byte0 = ggml_cuda_ldcs(&x[ib].qs[j0 / 2]);
        const uint8_t qs_byte1 = ggml_cuda_ldcs(&x[ib].qs[j0 / 2 + 1]);
        const uint8_t qs_byte2 = ggml_cuda_ldcs(&x[ib].qs[j0 / 2 + 2]);
        const uint8_t qs_byte3 = ggml_cuda_ldcs(&x[ib].qs[j0 / 2 + 3]);

        const uint8_t idx0 = (qs_byte0 >> 0) & 0xF;
        const uint8_t idx1 = (qs_byte0 >> 4) & 0xF;
        const uint8_t idx2 = (qs_byte1 >> 0) & 0xF;
        const uint8_t idx3 = (qs_byte1 >> 4) & 0xF;
        const uint8_t idx4 = (qs_byte2 >> 0) & 0xF;
        const uint8_t idx5 = (qs_byte2 >> 4) & 0xF;
        const uint8_t idx6 = (qs_byte3 >> 0) & 0xF;
        const uint8_t idx7 = (qs_byte3 >> 4) & 0xF;

#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            ((half2 *) dst)[0] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx0] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx1] * norm));
            ((half2 *) dst)[1] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx2] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx3] * norm));
            ((half2 *) dst)[2] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx4] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx5] * norm));
            ((half2 *) dst)[3] = make_half2(
                __float2half(TURBO_CENTROIDS_4BIT[idx6] * norm),
                __float2half(TURBO_CENTROIDS_4BIT[idx7] * norm));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float2 *) dst)[0] = make_float2(
                TURBO_CENTROIDS_4BIT[idx0] * norm,
                TURBO_CENTROIDS_4BIT[idx1] * norm);
            ((float2 *) dst)[1] = make_float2(
                TURBO_CENTROIDS_4BIT[idx2] * norm,
                TURBO_CENTROIDS_4BIT[idx3] * norm);
            ((float2 *) dst)[2] = make_float2(
                TURBO_CENTROIDS_4BIT[idx4] * norm,
                TURBO_CENTROIDS_4BIT[idx5] * norm);
            ((float2 *) dst)[3] = make_float2(
                TURBO_CENTROIDS_4BIT[idx6] * norm,
                TURBO_CENTROIDS_4BIT[idx7] * norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    } else { // ne == 2
#ifdef FP16_AVAILABLE
        if constexpr (std::is_same_v<T, half>) {
            float v0 = turbo4_dequant_element(&x[ib], j0,   norm);
            float v1 = turbo4_dequant_element(&x[ib], j0+1, norm);
            ((half2 *) dst)[0] = make_half2(__float2half(v0), __float2half(v1));
        } else
#endif // FP16_AVAILABLE
        if constexpr (std::is_same_v<T, float>) {
            ((float *) dst)[0] = turbo4_dequant_element(&x[ib], j0,   norm);
            ((float *) dst)[1] = turbo4_dequant_element(&x[ib], j0+1, norm);
        } else {
            static_assert(std::is_same_v<T, void>, "unsupported type");
        }
    }
}

// TURBO5 V dequantize: extract `ne` float/half values at position i0.
// The centroid index is rebuilt per element; the 32-entry table is too big to
// materialise scaled in registers, so it is read from __constant__ and scaled inline.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo5_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo5_0 * x = (const block_turbo5_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO5;
    const int     j0   = i0 % QK_TURBO5;
    const float   norm = __half2float(ggml_cuda_ldcs(&x[ib].norm));

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    float vals[ne];
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        vals[l] = turbo5_dequant_element(&x[ib], j0 + l, norm);
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            ((half2 *) dst)[l] = make_half2(__float2half(vals[2*l]), __float2half(vals[2*l + 1]));
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = vals[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

// TURBO6 V dequantize: extract `ne` float/half values at position i0.
// The centroid index is rebuilt per element; the 64-entry table is too big to
// materialise scaled in registers, so it is read from __constant__ and scaled inline.
template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_turbo6_0(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_turbo6_0 * x = (const block_turbo6_0 *) vx;

    const int64_t ib   = i0 / QK_TURBO6;
    const int     j0   = i0 % QK_TURBO6;
    const float   norm = __half2float(ggml_cuda_ldcs(&x[ib].norm));

    static_assert(ne == 2 || ne == 4 || ne == 8, "bad ne");

    float vals[ne];
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        vals[l] = turbo6_dequant_element(&x[ib], j0 + l, norm);
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same_v<T, half>) {
#pragma unroll
        for (int l = 0; l < ne/2; ++l) {
            ((half2 *) dst)[l] = make_half2(__float2half(vals[2*l]), __float2half(vals[2*l + 1]));
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same_v<T, float>) {
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = vals[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_rocmfpx_fp3(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_rocmfp3 * x = (const block_rocmfp3 *) vx;

    const int64_t ib  = i0 / QK_ROCMFP3;
    const int     pos = i0 % QK_ROCMFP3;

    static_assert(ne % 2 == 0, "bad ne");

    float vals[ne];
    const int base0 = int((pos / 4) * 4);
    const int base1 = int(((pos + ne - 1) / 4) * 4);
    const int packed0 = rocmfpx_pack4_fp3_vec_cuda(x[ib].qs, base0);
    const int packed1 = base1 != base0 ? rocmfpx_pack4_fp3_vec_cuda(x[ib].qs, base1) : packed0;
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        const int idx  = pos + l;
        const int base = (idx / 4) * 4;
        const int packed = base == base0 ? packed0 : packed1;
        const int8_t q = ((const int8_t *) &packed)[idx % 4];
        const float  d = rocmfpx_ue4m3_to_fp32_finite(x[ib].e[idx >= QK_ROCMFP3/2]);
        vals[l] = d * q;
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same<T, half>::value) {
#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = make_half2(vals[l0 + 0], vals[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same<T, float>::value) {
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = vals[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_rocmfpx_fp6(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_rocmfp6_device * x = (const block_rocmfp6_device *) vx;

    const int64_t ib  = i0 / QK_ROCMFP6;
    const int     pos = i0 % QK_ROCMFP6;

    static_assert(ne % 2 == 0, "bad ne");

    float vals[ne];
    const int base0 = int((pos / 4) * 4);
    const int base1 = int(((pos + ne - 1) / 4) * 4);
    const int packed0 = rocmfpx_pack4_fp6_device_vec_cuda(&x[ib], base0);
    const int packed1 = base1 != base0 ? rocmfpx_pack4_fp6_device_vec_cuda(&x[ib], base1) : packed0;
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        const int idx  = pos + l;
        const int base = (idx / 4) * 4;
        const int packed = base == base0 ? packed0 : packed1;
        const int8_t q = ((const int8_t *) &packed)[idx % 4];
        const float  d = rocmfpx_ue4m3_to_fp32_finite(x[ib].e[idx >= QK_ROCMFP6/2]);
        vals[l] = d * q;
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same<T, half>::value) {
#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = make_half2(vals[l0 + 0], vals[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same<T, float>::value) {
#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = vals[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <typename T, int ne>
static __device__ __forceinline__ void dequantize_V_rocmfpx_fp8(const void * __restrict__ vx, void * __restrict__ dst, const int64_t i0) {
    const block_rocmfp8 * x = (const block_rocmfp8 *) vx;

    const int64_t ib  = i0 / QK_ROCMFP8;
    const int     iqs = i0 % QK_ROCMFP8;

    static_assert(ne % 2 == 0, "bad ne");
    int8_t qs[ne];
#pragma unroll
    for (int l = 0; l < ne; ++l) {
        qs[l] = x[ib].qs[iqs + l];
    }

#ifdef FP16_AVAILABLE
    if constexpr (std::is_same<T, half>::value) {
        const half2 d = __float2half2_rn(rocmfpx_ue4m3_to_fp32_finite(x[ib].e));

#pragma unroll
        for (int l0 = 0; l0 < ne; l0 += 2) {
            ((half2 *) dst)[l0/2] = d * make_half2(qs[l0 + 0], qs[l0 + 1]);
        }
    } else
#endif // FP16_AVAILABLE
    if constexpr (std::is_same<T, float>::value) {
        const float d = rocmfpx_ue4m3_to_fp32_finite(x[ib].e);

#pragma unroll
        for (int l = 0; l < ne; ++l) {
            ((float *) dst)[l] = d * qs[l];
        }
    } else {
        static_assert(std::is_same_v<T, void>, "unsupported type");
    }
}

template <ggml_type type_K, int D, int nthreads>
constexpr __device__ vec_dot_KQ_t get_vec_dot_KQ() {
    if constexpr (type_K == GGML_TYPE_F16) {
        return vec_dot_fattn_vec_KQ_f16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0) {
        return vec_dot_fattn_vec_KQ_q4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_1) {
        return vec_dot_fattn_vec_KQ_q4_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_0) {
        return vec_dot_fattn_vec_KQ_q5_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q5_1) {
        return vec_dot_fattn_vec_KQ_q5_1<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0) {
        return vec_dot_fattn_vec_KQ_q8_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_BF16) {
        return vec_dot_fattn_vec_KQ_bf16<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_F8_E4M3) {
        return vec_dot_fattn_vec_KQ_f8_e4m3<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0_ROCMFP4) {
        return vec_dot_fattn_vec_KQ_rocmfp4<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        return vec_dot_fattn_vec_KQ_rocmfp4_fast<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q3_0_ROCMFPX) {
        return vec_dot_fattn_vec_KQ_rocmfpx_fp3<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q6_0_ROCMFPX) {
        return vec_dot_fattn_vec_KQ_rocmfpx_fp6<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_Q8_0_ROCMFPX) {
        return vec_dot_fattn_vec_KQ_rocmfpx_fp8<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO3_0) {
        return vec_dot_fattn_vec_KQ_turbo3_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO2_0) {
        return vec_dot_fattn_vec_KQ_turbo2_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO4_0) {
        return vec_dot_fattn_vec_KQ_turbo4_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO6_0) {
        return vec_dot_fattn_vec_KQ_turbo6_0<D, nthreads>;
    } else if constexpr (type_K == GGML_TYPE_TURBO5_0) {
        return vec_dot_fattn_vec_KQ_turbo5_0<D, nthreads>;
    } else {
        static_assert(type_K == -1, "bad type");
        return nullptr;
    }
}

template <ggml_type type_V, typename T, int ne>
constexpr __device__ dequantize_V_t get_dequantize_V() {
    if constexpr (type_V == GGML_TYPE_F16) {
        return dequantize_V_f16<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0) {
        return dequantize_V_q4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_1) {
        return dequantize_V_q4_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_0) {
        return dequantize_V_q5_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q5_1) {
        return dequantize_V_q5_1<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0) {
        return dequantize_V_q8_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_BF16) {
        return dequantize_V_bf16<float, ne>;
    } else if constexpr (type_V == GGML_TYPE_F8_E4M3) {
        return dequantize_V_f8_e4m3<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0_ROCMFP4) {
        return dequantize_V_rocmfp4<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        return dequantize_V_rocmfp4_fast<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q3_0_ROCMFPX) {
        return dequantize_V_rocmfpx_fp3<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q6_0_ROCMFPX) {
        return dequantize_V_rocmfpx_fp6<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_Q8_0_ROCMFPX) {
        return dequantize_V_rocmfpx_fp8<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO3_0) {
        return dequantize_V_turbo3_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO2_0) {
        return dequantize_V_turbo2_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO4_0) {
        return dequantize_V_turbo4_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO6_0) {
        return dequantize_V_turbo6_0<T, ne>;
    } else if constexpr (type_V == GGML_TYPE_TURBO5_0) {
        return dequantize_V_turbo5_0<T, ne>;
    } else {
        static_assert(type_V == -1, "bad type");
        return nullptr;
    }
}
