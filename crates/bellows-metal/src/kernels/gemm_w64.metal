// Hand-tuned AMD Radeon Pro Vega II (gfx906, Metal wave64) GEMM kernels.
//
// Strictly separates:
// 1. Strict FP32 kernels (float global loads, float LDS, float FMA, float output)
//    covering NN (Y = X W), NT (dX = G W^T), and TN (dW = X^T G) natively without
//    external transpose copies, plus Split-K for tall-K weight-gradient reductions.
// 2. Reduced-precision F16-staged kernels (float -> half LDS staging with either
//    float2 FMA or packed half2 FMA flushed to float every BK=32) for direct
//    comparison against bellows-llama wave64 and Vega II's 2x FP16 ALU rate.

#include <metal_stdlib>
using namespace metal;

struct GemmParams {
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldb;
    uint ldc;
    uint split_k;
    uint k_slice;
    uint swizzle_w;
};

struct SplitKReduceParams {
    uint M;
    uint N;
    uint ldc;
    uint split_k;
};

struct TransposeParams {
    uint rows;
    uint cols;
    uint ld_in;
    uint ld_out;
};

struct CastParams {
    uint count;
};

static inline uint2 swizzle_tile(uint tx, uint ty, uint gx, uint gy, uint sw) {
    if (sw == 0 || gx <= sw) {
        return uint2(tx, ty);
    }
    uint lin = ty * gx + tx;
    uint bsz = sw * gy;
    uint grp = lin / bsz;
    uint x0 = grp * sw;
    uint gw = min(sw, gx - x0);
    uint rem = lin - grp * bsz;
    uint ny = rem / gw;
    uint nx = x0 + (rem - ny * gw);
    return uint2(nx, ny);
}

// ============================================================================
// 1. Strict FP32 Wave64 128x128 (BK=16, 4 waves = 256 threads, 8x8 accs/thread)
// ============================================================================
template <bool TRANS_A, bool TRANS_B>
static inline void gemm_w64_f32_128x128_impl(
    constant GemmParams &p,
    device const float *A,
    device const float *B,
    device float *C,
    threadgroup float (*As)[132],
    threadgroup float (*Bs)[132],
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr uint BM = 128;
    constexpr uint BN = 128;
    constexpr uint BK = 16;

    uint gx = (p.N + BN - 1) / BN;
    uint gy = (p.M + BM - 1) / BM;
    uint2 tile = swizzle_tile(tgpig.x, tgpig.y, gx, gy, p.swizzle_w);
    uint bm = tile.y * BM;
    uint bn = tile.x * BN;
    uint sz = tgpig.z;

    uint k_start = sz * p.k_slice;
    uint k_end = min(p.K, k_start + p.k_slice);

    uint wm = (uint(sgitg) >> 1) * 64;
    uint wn = (uint(sgitg) & 1) * 64;
    uint lane = uint(tiitg) & 63;
    uint lm = lane >> 3;
    uint ln = lane & 7;

    uint rm0 = wm + lm * 4;
    uint rm1 = rm0 + 32;
    uint rn0 = wn + ln * 4;
    uint rn1 = rn0 + 32;

    float4 c00[4], c01[4], c10[4], c11[4];
    for (uint i = 0; i < 4; ++i) {
        c00[i] = float4(0.0f);
        c01[i] = float4(0.0f);
        c10[i] = float4(0.0f);
        c11[i] = float4(0.0f);
    }

    bool full_m = (bm + BM <= p.M);
    bool full_n = (bn + BN <= p.N);
    bool aligned_a = ((p.lda & 3) == 0);
    bool aligned_b = ((p.ldb & 3) == 0);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        bool full_k = (k0 + BK <= k_end);

        // Load A tile [BM, BK] -> As[k][m]
        if (!TRANS_A) {
            uint ar = uint(tiitg) >> 2;
            uint ak = (uint(tiitg) & 3) * 4;
            uint gr0 = bm + ar;
            uint gr1 = gr0 + 64;
            if (full_m && full_k && aligned_a) {
                float4 v0 = *(device const float4 *)(A + (ulong)gr0 * p.lda + (k0 + ak));
                float4 v1 = *(device const float4 *)(A + (ulong)gr1 * p.lda + (k0 + ak));
                As[ak + 0][ar] = v0.x;
                As[ak + 1][ar] = v0.y;
                As[ak + 2][ar] = v0.z;
                As[ak + 3][ar] = v0.w;
                As[ak + 0][ar + 64] = v1.x;
                As[ak + 1][ar + 64] = v1.y;
                As[ak + 2][ar + 64] = v1.z;
                As[ak + 3][ar + 64] = v1.w;
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gk = k0 + ak + j;
                    As[ak + j][ar] = (gr0 < p.M && gk < k_end) ? A[(ulong)gr0 * p.lda + gk] : 0.0f;
                    As[ak + j][ar + 64] = (gr1 < p.M && gk < k_end) ? A[(ulong)gr1 * p.lda + gk] : 0.0f;
                }
            }
        } else {
            // Physical A is [K, M] row-major, contiguous along M.
            uint ak = uint(tiitg) >> 5;
            uint am = (uint(tiitg) & 31) * 4;
            uint gk0 = k0 + ak;
            uint gk1 = gk0 + 8;
            if (full_m && full_k && aligned_a) {
                *(threadgroup float4 *)(&As[ak][am]) =
                    *(device const float4 *)(A + (ulong)gk0 * p.lda + (bm + am));
                *(threadgroup float4 *)(&As[ak + 8][am]) =
                    *(device const float4 *)(A + (ulong)gk1 * p.lda + (bm + am));
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gm = bm + am + j;
                    As[ak][am + j] = (gk0 < k_end && gm < p.M) ? A[(ulong)gk0 * p.lda + gm] : 0.0f;
                    As[ak + 8][am + j] = (gk1 < k_end && gm < p.M) ? A[(ulong)gk1 * p.lda + gm] : 0.0f;
                }
            }
        }

        // Load B tile [BK, BN] -> Bs[k][n]
        if (!TRANS_B) {
            // Physical B is [K, N] row-major, contiguous along N.
            uint bk = uint(tiitg) >> 5;
            uint bn_c = (uint(tiitg) & 31) * 4;
            uint gk0 = k0 + bk;
            uint gk1 = gk0 + 8;
            if (full_n && full_k && aligned_b) {
                *(threadgroup float4 *)(&Bs[bk][bn_c]) =
                    *(device const float4 *)(B + (ulong)gk0 * p.ldb + (bn + bn_c));
                *(threadgroup float4 *)(&Bs[bk + 8][bn_c]) =
                    *(device const float4 *)(B + (ulong)gk1 * p.ldb + (bn + bn_c));
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gn = bn + bn_c + j;
                    Bs[bk][bn_c + j] = (gk0 < k_end && gn < p.N) ? B[(ulong)gk0 * p.ldb + gn] : 0.0f;
                    Bs[bk + 8][bn_c + j] = (gk1 < k_end && gn < p.N) ? B[(ulong)gk1 * p.ldb + gn] : 0.0f;
                }
            }
        } else {
            // Physical B is [N, K] row-major, contiguous along K.
            uint br = uint(tiitg) >> 2;
            uint bk = (uint(tiitg) & 3) * 4;
            uint gn0 = bn + br;
            uint gn1 = gn0 + 64;
            if (full_n && full_k && aligned_b) {
                float4 v0 = *(device const float4 *)(B + (ulong)gn0 * p.ldb + (k0 + bk));
                float4 v1 = *(device const float4 *)(B + (ulong)gn1 * p.ldb + (k0 + bk));
                Bs[bk + 0][br] = v0.x;
                Bs[bk + 1][br] = v0.y;
                Bs[bk + 2][br] = v0.z;
                Bs[bk + 3][br] = v0.w;
                Bs[bk + 0][br + 64] = v1.x;
                Bs[bk + 1][br + 64] = v1.y;
                Bs[bk + 2][br + 64] = v1.z;
                Bs[bk + 3][br + 64] = v1.w;
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gk = k0 + bk + j;
                    Bs[bk + j][br] = (gn0 < p.N && gk < k_end) ? B[(ulong)gn0 * p.ldb + gk] : 0.0f;
                    Bs[bk + j][br + 64] = (gn1 < p.N && gk < k_end) ? B[(ulong)gn1 * p.ldb + gk] : 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k = 0; k < BK; ++k) {
            float4 a0 = *(threadgroup const float4 *)(&As[k][rm0]);
            float4 a1 = *(threadgroup const float4 *)(&As[k][rm1]);
            float4 b0 = *(threadgroup const float4 *)(&Bs[k][rn0]);
            float4 b1 = *(threadgroup const float4 *)(&Bs[k][rn1]);

            c00[0] = fma(float4(a0.x), b0, c00[0]);
            c00[1] = fma(float4(a0.y), b0, c00[1]);
            c00[2] = fma(float4(a0.z), b0, c00[2]);
            c00[3] = fma(float4(a0.w), b0, c00[3]);

            c01[0] = fma(float4(a0.x), b1, c01[0]);
            c01[1] = fma(float4(a0.y), b1, c01[1]);
            c01[2] = fma(float4(a0.z), b1, c01[2]);
            c01[3] = fma(float4(a0.w), b1, c01[3]);

            c10[0] = fma(float4(a1.x), b0, c10[0]);
            c10[1] = fma(float4(a1.y), b0, c10[1]);
            c10[2] = fma(float4(a1.z), b0, c10[2]);
            c10[3] = fma(float4(a1.w), b0, c10[3]);

            c11[0] = fma(float4(a1.x), b1, c11[0]);
            c11[1] = fma(float4(a1.y), b1, c11[1]);
            c11[2] = fma(float4(a1.z), b1, c11[2]);
            c11[3] = fma(float4(a1.w), b1, c11[3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_ldc = (p.split_k > 1) ? p.N : p.ldc;
    device float *C_out = (p.split_k > 1) ? (C + (ulong)sz * p.M * p.N) : C;
    uint gm0 = bm + rm0;
    uint gm1 = bm + rm1;
    uint gn0 = bn + rn0;
    uint gn1 = bn + rn1;

    if (full_m && full_n && ((out_ldc & 3) == 0)) {
        for (uint i = 0; i < 4; ++i) {
            *(device float4 *)(C_out + (ulong)(gm0 + i) * out_ldc + gn0) = c00[i];
            *(device float4 *)(C_out + (ulong)(gm0 + i) * out_ldc + gn1) = c01[i];
            *(device float4 *)(C_out + (ulong)(gm1 + i) * out_ldc + gn0) = c10[i];
            *(device float4 *)(C_out + (ulong)(gm1 + i) * out_ldc + gn1) = c11[i];
        }
    } else {
        for (uint i = 0; i < 4; ++i) {
            if (gm0 + i < p.M) {
                for (uint j = 0; j < 4; ++j) {
                    if (gn0 + j < p.N) C_out[(ulong)(gm0 + i) * out_ldc + (gn0 + j)] = c00[i][j];
                    if (gn1 + j < p.N) C_out[(ulong)(gm0 + i) * out_ldc + (gn1 + j)] = c01[i][j];
                }
            }
            if (gm1 + i < p.M) {
                for (uint j = 0; j < 4; ++j) {
                    if (gn0 + j < p.N) C_out[(ulong)(gm1 + i) * out_ldc + (gn0 + j)] = c10[i][j];
                    if (gn1 + j < p.N) C_out[(ulong)(gm1 + i) * out_ldc + (gn1 + j)] = c11[i][j];
                }
            }
        }
    }
}

kernel void gemm_w64_f32_128x128_nn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][132];
    threadgroup float Bs[16][132];
    gemm_w64_f32_128x128_impl<false, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f32_128x128_nt(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][132];
    threadgroup float Bs[16][132];
    gemm_w64_f32_128x128_impl<false, true>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f32_128x128_tn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][132];
    threadgroup float Bs[16][132];
    gemm_w64_f32_128x128_impl<true, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

// ============================================================================
// 2. Strict FP32 Wave64 128x64 (BK=16, 4 waves = 256 threads, 8x4 accs/thread)
// ============================================================================
template <bool TRANS_A, bool TRANS_B>
static inline void gemm_w64_f32_128x64_impl(
    constant GemmParams &p,
    device const float *A,
    device const float *B,
    device float *C,
    threadgroup float (*As)[132],
    threadgroup float (*Bs)[68],
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr uint BM = 128;
    constexpr uint BN = 64;
    constexpr uint BK = 16;

    uint gx = (p.N + BN - 1) / BN;
    uint gy = (p.M + BM - 1) / BM;
    uint2 tile = swizzle_tile(tgpig.x, tgpig.y, gx, gy, p.swizzle_w);
    uint bm = tile.y * BM;
    uint bn = tile.x * BN;
    uint sz = tgpig.z;

    uint k_start = sz * p.k_slice;
    uint k_end = min(p.K, k_start + p.k_slice);

    uint wm = (uint(sgitg) >> 1) * 64;
    uint wn = (uint(sgitg) & 1) * 32;
    uint lane = uint(tiitg) & 63;
    uint lm = lane >> 3;
    uint ln = lane & 7;

    uint rm0 = wm + lm * 4;
    uint rm1 = rm0 + 32;
    uint rn0 = wn + ln * 4;

    float4 c0[4], c1[4];
    for (uint i = 0; i < 4; ++i) {
        c0[i] = float4(0.0f);
        c1[i] = float4(0.0f);
    }

    bool full_m = (bm + BM <= p.M);
    bool full_n = (bn + BN <= p.N);
    bool aligned_a = ((p.lda & 3) == 0);
    bool aligned_b = ((p.ldb & 3) == 0);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        bool full_k = (k0 + BK <= k_end);

        if (!TRANS_A) {
            uint ar = uint(tiitg) >> 2;
            uint ak = (uint(tiitg) & 3) * 4;
            uint gr0 = bm + ar;
            uint gr1 = gr0 + 64;
            if (full_m && full_k && aligned_a) {
                float4 v0 = *(device const float4 *)(A + (ulong)gr0 * p.lda + (k0 + ak));
                float4 v1 = *(device const float4 *)(A + (ulong)gr1 * p.lda + (k0 + ak));
                As[ak + 0][ar] = v0.x;
                As[ak + 1][ar] = v0.y;
                As[ak + 2][ar] = v0.z;
                As[ak + 3][ar] = v0.w;
                As[ak + 0][ar + 64] = v1.x;
                As[ak + 1][ar + 64] = v1.y;
                As[ak + 2][ar + 64] = v1.z;
                As[ak + 3][ar + 64] = v1.w;
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gk = k0 + ak + j;
                    As[ak + j][ar] = (gr0 < p.M && gk < k_end) ? A[(ulong)gr0 * p.lda + gk] : 0.0f;
                    As[ak + j][ar + 64] = (gr1 < p.M && gk < k_end) ? A[(ulong)gr1 * p.lda + gk] : 0.0f;
                }
            }
        } else {
            uint ak = uint(tiitg) >> 5;
            uint am = (uint(tiitg) & 31) * 4;
            uint gk0 = k0 + ak;
            uint gk1 = gk0 + 8;
            if (full_m && full_k && aligned_a) {
                *(threadgroup float4 *)(&As[ak][am]) =
                    *(device const float4 *)(A + (ulong)gk0 * p.lda + (bm + am));
                *(threadgroup float4 *)(&As[ak + 8][am]) =
                    *(device const float4 *)(A + (ulong)gk1 * p.lda + (bm + am));
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gm = bm + am + j;
                    As[ak][am + j] = (gk0 < k_end && gm < p.M) ? A[(ulong)gk0 * p.lda + gm] : 0.0f;
                    As[ak + 8][am + j] = (gk1 < k_end && gm < p.M) ? A[(ulong)gk1 * p.lda + gm] : 0.0f;
                }
            }
        }

        if (!TRANS_B) {
            uint bk = uint(tiitg) >> 4;
            uint bn_c = (uint(tiitg) & 15) * 4;
            uint gk = k0 + bk;
            if (full_n && full_k && aligned_b) {
                *(threadgroup float4 *)(&Bs[bk][bn_c]) =
                    *(device const float4 *)(B + (ulong)gk * p.ldb + (bn + bn_c));
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gn = bn + bn_c + j;
                    Bs[bk][bn_c + j] = (gk < k_end && gn < p.N) ? B[(ulong)gk * p.ldb + gn] : 0.0f;
                }
            }
        } else {
            uint br = uint(tiitg) >> 2;
            uint bk = (uint(tiitg) & 3) * 4;
            uint gn = bn + br;
            if (full_n && full_k && aligned_b) {
                float4 v0 = *(device const float4 *)(B + (ulong)gn * p.ldb + (k0 + bk));
                Bs[bk + 0][br] = v0.x;
                Bs[bk + 1][br] = v0.y;
                Bs[bk + 2][br] = v0.z;
                Bs[bk + 3][br] = v0.w;
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gk = k0 + bk + j;
                    Bs[bk + j][br] = (gn < p.N && gk < k_end) ? B[(ulong)gn * p.ldb + gk] : 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k = 0; k < BK; ++k) {
            float4 a0 = *(threadgroup const float4 *)(&As[k][rm0]);
            float4 a1 = *(threadgroup const float4 *)(&As[k][rm1]);
            float4 b0 = *(threadgroup const float4 *)(&Bs[k][rn0]);

            c0[0] = fma(float4(a0.x), b0, c0[0]);
            c0[1] = fma(float4(a0.y), b0, c0[1]);
            c0[2] = fma(float4(a0.z), b0, c0[2]);
            c0[3] = fma(float4(a0.w), b0, c0[3]);

            c1[0] = fma(float4(a1.x), b0, c1[0]);
            c1[1] = fma(float4(a1.y), b0, c1[1]);
            c1[2] = fma(float4(a1.z), b0, c1[2]);
            c1[3] = fma(float4(a1.w), b0, c1[3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_ldc = (p.split_k > 1) ? p.N : p.ldc;
    device float *C_out = (p.split_k > 1) ? (C + (ulong)sz * p.M * p.N) : C;
    uint gm0 = bm + rm0;
    uint gm1 = bm + rm1;
    uint gn0 = bn + rn0;

    if (full_m && full_n && ((out_ldc & 3) == 0)) {
        for (uint i = 0; i < 4; ++i) {
            *(device float4 *)(C_out + (ulong)(gm0 + i) * out_ldc + gn0) = c0[i];
            *(device float4 *)(C_out + (ulong)(gm1 + i) * out_ldc + gn0) = c1[i];
        }
    } else {
        for (uint i = 0; i < 4; ++i) {
            if (gm0 + i < p.M) {
                for (uint j = 0; j < 4; ++j) {
                    if (gn0 + j < p.N) C_out[(ulong)(gm0 + i) * out_ldc + (gn0 + j)] = c0[i][j];
                }
            }
            if (gm1 + i < p.M) {
                for (uint j = 0; j < 4; ++j) {
                    if (gn0 + j < p.N) C_out[(ulong)(gm1 + i) * out_ldc + (gn0 + j)] = c1[i][j];
                }
            }
        }
    }
}

kernel void gemm_w64_f32_128x64_nn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][132];
    threadgroup float Bs[16][68];
    gemm_w64_f32_128x64_impl<false, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f32_128x64_nt(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][132];
    threadgroup float Bs[16][68];
    gemm_w64_f32_128x64_impl<false, true>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f32_128x64_tn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][132];
    threadgroup float Bs[16][68];
    gemm_w64_f32_128x64_impl<true, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

// ============================================================================
// 3. Strict FP32 Wave64 64x64 (BK=16, 4 waves = 256 threads, 4x4 accs/thread)
// ============================================================================
template <bool TRANS_A, bool TRANS_B>
static inline void gemm_w64_f32_64x64_impl(
    constant GemmParams &p,
    device const float *A,
    device const float *B,
    device float *C,
    threadgroup float (*As)[68],
    threadgroup float (*Bs)[68],
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 16;

    uint gx = (p.N + BN - 1) / BN;
    uint gy = (p.M + BM - 1) / BM;
    uint2 tile = swizzle_tile(tgpig.x, tgpig.y, gx, gy, p.swizzle_w);
    uint bm = tile.y * BM;
    uint bn = tile.x * BN;
    uint sz = tgpig.z;

    uint k_start = sz * p.k_slice;
    uint k_end = min(p.K, k_start + p.k_slice);

    uint wm = (uint(sgitg) >> 1) * 32;
    uint wn = (uint(sgitg) & 1) * 32;
    uint lane = uint(tiitg) & 63;
    uint lm = lane >> 3;
    uint ln = lane & 7;

    uint rm0 = wm + lm * 4;
    uint rn0 = wn + ln * 4;

    float4 c[4];
    for (uint i = 0; i < 4; ++i) {
        c[i] = float4(0.0f);
    }

    bool full_m = (bm + BM <= p.M);
    bool full_n = (bn + BN <= p.N);
    bool aligned_a = ((p.lda & 3) == 0);
    bool aligned_b = ((p.ldb & 3) == 0);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        bool full_k = (k0 + BK <= k_end);

        if (!TRANS_A) {
            uint ar = uint(tiitg) >> 2;
            uint ak = (uint(tiitg) & 3) * 4;
            uint gr = bm + ar;
            if (full_m && full_k && aligned_a) {
                float4 v0 = *(device const float4 *)(A + (ulong)gr * p.lda + (k0 + ak));
                As[ak + 0][ar] = v0.x;
                As[ak + 1][ar] = v0.y;
                As[ak + 2][ar] = v0.z;
                As[ak + 3][ar] = v0.w;
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gk = k0 + ak + j;
                    As[ak + j][ar] = (gr < p.M && gk < k_end) ? A[(ulong)gr * p.lda + gk] : 0.0f;
                }
            }
        } else {
            uint ak = uint(tiitg) >> 4;
            uint am = (uint(tiitg) & 15) * 4;
            uint gk = k0 + ak;
            if (full_m && full_k && aligned_a) {
                *(threadgroup float4 *)(&As[ak][am]) =
                    *(device const float4 *)(A + (ulong)gk * p.lda + (bm + am));
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gm = bm + am + j;
                    As[ak][am + j] = (gk < k_end && gm < p.M) ? A[(ulong)gk * p.lda + gm] : 0.0f;
                }
            }
        }

        if (!TRANS_B) {
            uint bk = uint(tiitg) >> 4;
            uint bn_c = (uint(tiitg) & 15) * 4;
            uint gk = k0 + bk;
            if (full_n && full_k && aligned_b) {
                *(threadgroup float4 *)(&Bs[bk][bn_c]) =
                    *(device const float4 *)(B + (ulong)gk * p.ldb + (bn + bn_c));
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gn = bn + bn_c + j;
                    Bs[bk][bn_c + j] = (gk < k_end && gn < p.N) ? B[(ulong)gk * p.ldb + gn] : 0.0f;
                }
            }
        } else {
            uint br = uint(tiitg) >> 2;
            uint bk = (uint(tiitg) & 3) * 4;
            uint gn = bn + br;
            if (full_n && full_k && aligned_b) {
                float4 v0 = *(device const float4 *)(B + (ulong)gn * p.ldb + (k0 + bk));
                Bs[bk + 0][br] = v0.x;
                Bs[bk + 1][br] = v0.y;
                Bs[bk + 2][br] = v0.z;
                Bs[bk + 3][br] = v0.w;
            } else {
                for (uint j = 0; j < 4; ++j) {
                    uint gk = k0 + bk + j;
                    Bs[bk + j][br] = (gn < p.N && gk < k_end) ? B[(ulong)gn * p.ldb + gk] : 0.0f;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint k = 0; k < BK; ++k) {
            float4 a0 = *(threadgroup const float4 *)(&As[k][rm0]);
            float4 b0 = *(threadgroup const float4 *)(&Bs[k][rn0]);
            c[0] = fma(float4(a0.x), b0, c[0]);
            c[1] = fma(float4(a0.y), b0, c[1]);
            c[2] = fma(float4(a0.z), b0, c[2]);
            c[3] = fma(float4(a0.w), b0, c[3]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_ldc = (p.split_k > 1) ? p.N : p.ldc;
    device float *C_out = (p.split_k > 1) ? (C + (ulong)sz * p.M * p.N) : C;
    uint gm0 = bm + rm0;
    uint gn0 = bn + rn0;

    if (full_m && full_n && ((out_ldc & 3) == 0)) {
        for (uint i = 0; i < 4; ++i) {
            *(device float4 *)(C_out + (ulong)(gm0 + i) * out_ldc + gn0) = c[i];
        }
    } else {
        for (uint i = 0; i < 4; ++i) {
            if (gm0 + i < p.M) {
                for (uint j = 0; j < 4; ++j) {
                    if (gn0 + j < p.N) C_out[(ulong)(gm0 + i) * out_ldc + (gn0 + j)] = c[i][j];
                }
            }
        }
    }
}

kernel void gemm_w64_f32_64x64_nn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][68];
    threadgroup float Bs[16][68];
    gemm_w64_f32_64x64_impl<false, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f32_64x64_nt(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][68];
    threadgroup float Bs[16][68];
    gemm_w64_f32_64x64_impl<false, true>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f32_64x64_tn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16][68];
    threadgroup float Bs[16][68];
    gemm_w64_f32_64x64_impl<true, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

// ============================================================================
// 4. Reduced-Precision F16-Staged Wave64 128x128 (BK=32, packed half2 FMA -> f32)
// ============================================================================
template <bool TRANS_A, bool TRANS_B, bool PACKED_HALF_ACC>
static inline void gemm_w64_f16stg_128x128_impl(
    constant GemmParams &p,
    device const float *A,
    device const float *B,
    device float *C,
    threadgroup half (*As)[136],
    threadgroup half (*Bs)[136],
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr uint BM = 128;
    constexpr uint BN = 128;
    constexpr uint BK = 32;

    uint gx = (p.N + BN - 1) / BN;
    uint gy = (p.M + BM - 1) / BM;
    uint2 tile = swizzle_tile(tgpig.x, tgpig.y, gx, gy, p.swizzle_w);
    uint bm = tile.y * BM;
    uint bn = tile.x * BN;
    uint sz = tgpig.z;

    uint k_start = sz * p.k_slice;
    uint k_end = min(p.K, k_start + p.k_slice);

    uint wm = (uint(sgitg) >> 1) * 64;
    uint wn = (uint(sgitg) & 1) * 64;
    uint lane = uint(tiitg) & 63;
    uint lm = lane >> 3;
    uint ln = lane & 7;

    uint rm0 = wm + lm * 4;
    uint rm1 = rm0 + 32;
    uint rn0 = wn + ln * 4;
    uint rn1 = rn0 + 32;

    float4 c00[4], c01[4], c10[4], c11[4];
    for (uint i = 0; i < 4; ++i) {
        c00[i] = float4(0.0f);
        c01[i] = float4(0.0f);
        c10[i] = float4(0.0f);
        c11[i] = float4(0.0f);
    }

    bool full_m = (bm + BM <= p.M);
    bool full_n = (bn + BN <= p.N);
    bool aligned_a = ((p.lda & 3) == 0);
    bool aligned_b = ((p.ldb & 3) == 0);

    for (uint k0 = k_start; k0 < k_end; k0 += BK) {
        bool full_k = (k0 + BK <= k_end);

        // Load A [128, 32] = 4096 floats -> 16 floats/thread = 4 float4s/thread
        if (!TRANS_A) {
            uint ar = uint(tiitg) >> 3; // 0..32
            uint ak = (uint(tiitg) & 7) * 4; // 0,4,..,28
            for (uint rep = 0; rep < 4; ++rep) {
                uint r = ar + rep * 32;
                uint gr = bm + r;
                if (full_m && full_k && aligned_a) {
                    half4 hv = half4(*(device const float4 *)(A + (ulong)gr * p.lda + (k0 + ak)));
                    As[ak + 0][r] = hv.x;
                    As[ak + 1][r] = hv.y;
                    As[ak + 2][r] = hv.z;
                    As[ak + 3][r] = hv.w;
                } else {
                    for (uint j = 0; j < 4; ++j) {
                        uint gk = k0 + ak + j;
                        As[ak + j][r] = (gr < p.M && gk < k_end) ? half(A[(ulong)gr * p.lda + gk]) : half(0.0h);
                    }
                }
            }
        } else {
            uint ak = uint(tiitg) >> 5; // 0..8
            uint am = (uint(tiitg) & 31) * 4; // 0..124
            for (uint rep = 0; rep < 4; ++rep) {
                uint lk = ak + rep * 8;
                uint gk = k0 + lk;
                if (full_m && full_k && aligned_a) {
                    *(threadgroup half4 *)(&As[lk][am]) =
                        half4(*(device const float4 *)(A + (ulong)gk * p.lda + (bm + am)));
                } else {
                    for (uint j = 0; j < 4; ++j) {
                        uint gm = bm + am + j;
                        As[lk][am + j] = (gk < k_end && gm < p.M) ? half(A[(ulong)gk * p.lda + gm]) : half(0.0h);
                    }
                }
            }
        }

        // Load B [32, 128] = 4096 floats -> 16 floats/thread
        if (!TRANS_B) {
            uint bk = uint(tiitg) >> 5; // 0..8
            uint bn_c = (uint(tiitg) & 31) * 4;
            for (uint rep = 0; rep < 4; ++rep) {
                uint lk = bk + rep * 8;
                uint gk = k0 + lk;
                if (full_n && full_k && aligned_b) {
                    *(threadgroup half4 *)(&Bs[lk][bn_c]) =
                        half4(*(device const float4 *)(B + (ulong)gk * p.ldb + (bn + bn_c)));
                } else {
                    for (uint j = 0; j < 4; ++j) {
                        uint gn = bn + bn_c + j;
                        Bs[lk][bn_c + j] = (gk < k_end && gn < p.N) ? half(B[(ulong)gk * p.ldb + gn]) : half(0.0h);
                    }
                }
            }
        } else {
            uint br = uint(tiitg) >> 3; // 0..32
            uint bk = (uint(tiitg) & 7) * 4;
            for (uint rep = 0; rep < 4; ++rep) {
                uint r = br + rep * 32;
                uint gn = bn + r;
                if (full_n && full_k && aligned_b) {
                    half4 hv = half4(*(device const float4 *)(B + (ulong)gn * p.ldb + (k0 + bk)));
                    Bs[bk + 0][r] = hv.x;
                    Bs[bk + 1][r] = hv.y;
                    Bs[bk + 2][r] = hv.z;
                    Bs[bk + 3][r] = hv.w;
                } else {
                    for (uint j = 0; j < 4; ++j) {
                        uint gk = k0 + bk + j;
                        Bs[bk + j][r] = (gn < p.N && gk < k_end) ? half(B[(ulong)gn * p.ldb + gk]) : half(0.0h);
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (PACKED_HALF_ACC) {
            half4 p00[4], p01[4], p10[4], p11[4];
            for (uint i = 0; i < 4; ++i) {
                p00[i] = half4(0.0h);
                p01[i] = half4(0.0h);
                p10[i] = half4(0.0h);
                p11[i] = half4(0.0h);
            }
            #pragma clang loop unroll(full)
            for (uint k = 0; k < BK; ++k) {
                half4 a0 = *(threadgroup const half4 *)(&As[k][rm0]);
                half4 a1 = *(threadgroup const half4 *)(&As[k][rm1]);
                half4 b0 = *(threadgroup const half4 *)(&Bs[k][rn0]);
                half4 b1 = *(threadgroup const half4 *)(&Bs[k][rn1]);

                p00[0] = fma(half4(a0.x), b0, p00[0]);
                p00[1] = fma(half4(a0.y), b0, p00[1]);
                p00[2] = fma(half4(a0.z), b0, p00[2]);
                p00[3] = fma(half4(a0.w), b0, p00[3]);

                p01[0] = fma(half4(a0.x), b1, p01[0]);
                p01[1] = fma(half4(a0.y), b1, p01[1]);
                p01[2] = fma(half4(a0.z), b1, p01[2]);
                p01[3] = fma(half4(a0.w), b1, p01[3]);

                p10[0] = fma(half4(a1.x), b0, p10[0]);
                p10[1] = fma(half4(a1.y), b0, p10[1]);
                p10[2] = fma(half4(a1.z), b0, p10[2]);
                p10[3] = fma(half4(a1.w), b0, p10[3]);

                p11[0] = fma(half4(a1.x), b1, p11[0]);
                p11[1] = fma(half4(a1.y), b1, p11[1]);
                p11[2] = fma(half4(a1.z), b1, p11[2]);
                p11[3] = fma(half4(a1.w), b1, p11[3]);
            }
            for (uint i = 0; i < 4; ++i) {
                c00[i] += float4(p00[i]);
                c01[i] += float4(p01[i]);
                c10[i] += float4(p10[i]);
                c11[i] += float4(p11[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint k = 0; k < BK; ++k) {
                float4 a0 = float4(*(threadgroup const half4 *)(&As[k][rm0]));
                float4 a1 = float4(*(threadgroup const half4 *)(&As[k][rm1]));
                float4 b0 = float4(*(threadgroup const half4 *)(&Bs[k][rn0]));
                float4 b1 = float4(*(threadgroup const half4 *)(&Bs[k][rn1]));

                c00[0] = fma(float4(a0.x), b0, c00[0]);
                c00[1] = fma(float4(a0.y), b0, c00[1]);
                c00[2] = fma(float4(a0.z), b0, c00[2]);
                c00[3] = fma(float4(a0.w), b0, c00[3]);

                c01[0] = fma(float4(a0.x), b1, c01[0]);
                c01[1] = fma(float4(a0.y), b1, c01[1]);
                c01[2] = fma(float4(a0.z), b1, c01[2]);
                c01[3] = fma(float4(a0.w), b1, c01[3]);

                c10[0] = fma(float4(a1.x), b0, c10[0]);
                c10[1] = fma(float4(a1.y), b0, c10[1]);
                c10[2] = fma(float4(a1.z), b0, c10[2]);
                c10[3] = fma(float4(a1.w), b0, c10[3]);

                c11[0] = fma(float4(a1.x), b1, c11[0]);
                c11[1] = fma(float4(a1.y), b1, c11[1]);
                c11[2] = fma(float4(a1.z), b1, c11[2]);
                c11[3] = fma(float4(a1.w), b1, c11[3]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint out_ldc = (p.split_k > 1) ? p.N : p.ldc;
    device float *C_out = (p.split_k > 1) ? (C + (ulong)sz * p.M * p.N) : C;
    uint gm0 = bm + rm0;
    uint gm1 = bm + rm1;
    uint gn0 = bn + rn0;
    uint gn1 = bn + rn1;

    if (full_m && full_n && ((out_ldc & 3) == 0)) {
        for (uint i = 0; i < 4; ++i) {
            *(device float4 *)(C_out + (ulong)(gm0 + i) * out_ldc + gn0) = c00[i];
            *(device float4 *)(C_out + (ulong)(gm0 + i) * out_ldc + gn1) = c01[i];
            *(device float4 *)(C_out + (ulong)(gm1 + i) * out_ldc + gn0) = c10[i];
            *(device float4 *)(C_out + (ulong)(gm1 + i) * out_ldc + gn1) = c11[i];
        }
    } else {
        for (uint i = 0; i < 4; ++i) {
            if (gm0 + i < p.M) {
                for (uint j = 0; j < 4; ++j) {
                    if (gn0 + j < p.N) C_out[(ulong)(gm0 + i) * out_ldc + (gn0 + j)] = c00[i][j];
                    if (gn1 + j < p.N) C_out[(ulong)(gm0 + i) * out_ldc + (gn1 + j)] = c01[i][j];
                }
            }
            if (gm1 + i < p.M) {
                for (uint j = 0; j < 4; ++j) {
                    if (gn0 + j < p.N) C_out[(ulong)(gm1 + i) * out_ldc + (gn0 + j)] = c10[i][j];
                    if (gn1 + j < p.N) C_out[(ulong)(gm1 + i) * out_ldc + (gn1 + j)] = c11[i][j];
                }
            }
        }
    }
}

kernel void gemm_w64_f16stg_pk_128x128_nn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32][136];
    threadgroup half Bs[32][136];
    gemm_w64_f16stg_128x128_impl<false, false, true>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f16stg_pk_128x128_nt(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32][136];
    threadgroup half Bs[32][136];
    gemm_w64_f16stg_128x128_impl<false, true, true>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f16stg_pk_128x128_tn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32][136];
    threadgroup half Bs[32][136];
    gemm_w64_f16stg_128x128_impl<true, false, true>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f16stg_f32acc_128x128_nn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32][136];
    threadgroup half Bs[32][136];
    gemm_w64_f16stg_128x128_impl<false, false, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f16stg_f32acc_128x128_nt(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32][136];
    threadgroup half Bs[32][136];
    gemm_w64_f16stg_128x128_impl<false, true, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

kernel void gemm_w64_f16stg_f32acc_128x128_tn(
    constant GemmParams &p [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *C [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup half As[32][136];
    threadgroup half Bs[32][136];
    gemm_w64_f16stg_128x128_impl<true, false, false>(p, A, B, C, As, Bs, tgpig, tiitg, sgitg);
}

// ============================================================================
// 5. Split-K FP32 Reduction, 2D Transpose, and F32<->F16 Cast Helpers
// ============================================================================
kernel void gemm_splitk_reduce_f32(
    constant SplitKReduceParams &p [[buffer(0)]],
    device const float *partial [[buffer(1)]],
    device float *C [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = (ulong)p.M * p.N;
    if ((ulong)gid >= total) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0; s < p.split_k; ++s) {
        acc += partial[(ulong)s * total + gid];
    }
    uint r = (uint)((ulong)gid / p.N);
    uint c = (uint)((ulong)gid % p.N);
    C[(ulong)r * p.ldc + c] = acc;
}

kernel void transpose_f32_2d(
    constant TransposeParams &p [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 titg [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 32;
    threadgroup float tile[TILE][TILE + 1];

    uint x = tgpig.x * TILE + titg.x;
    uint y = tgpig.y * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (x < p.cols && (y + i) < p.rows) {
            tile[titg.y + i][titg.x] = src[(ulong)(y + i) * p.ld_in + x];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = tgpig.y * TILE + titg.x;
    uint oy = tgpig.x * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (ox < p.rows && (oy + i) < p.cols) {
            dst[(ulong)(oy + i) * p.ld_out + ox] = tile[titg.x][titg.y + i];
        }
    }
}

kernel void cast_f32_to_f16(
    constant CastParams &p [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device half *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (idx + 3 < p.count) {
        *(device half4 *)(dst + idx) = half4(*(device const float4 *)(src + idx));
    } else {
        for (uint i = 0; i < 4 && idx + i < p.count; ++i) {
            dst[idx + i] = half(src[idx + i]);
        }
    }
}

kernel void cast_f16_to_f32(
    constant CastParams &p [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (idx + 3 < p.count) {
        *(device float4 *)(dst + idx) = float4(*(device const half4 *)(src + idx));
    } else {
        for (uint i = 0; i < 4 && idx + i < p.count; ++i) {
            dst[idx + i] = float(src[idx + i]);
        }
    }
}
