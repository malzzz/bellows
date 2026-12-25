// Standalone extraction of bellows-llama's wave64 F32->F16-staged GEMM kernels
// audited from bellows-llama/ggml/src/ggml-metal/kernels/mul_mm_w64.metal (commit 6edb92360):
//   - kernel_mul_mm_f32_f32_w64       (NK=32, 64x64 tile, 4 waves, F16-staged)
//   - kernel_mul_mm_f32_f32_bk64_w64  (C7 BK=64, 64x64 tile, 4 waves, XOR LDS, L2 swz, F16-staged)
//   - kernel_mul_mm_f32_f32_bk64m_w64 (C7 BK=64, 128x64 tile, 4 waves, XOR LDS, L2 swz, F16-staged)
//
// Convention (exact GGML mul_mm):
//   src0: [ne0, ne00] row-major (K = ne00 contiguous along dim 0), row stride nb01 bytes
//   src1: [ne1, ne00] row-major (K = ne00 contiguous along dim 0), row stride nb11 bytes
//   dst:  [ne1, ne0]  row-major (dst[row + col * ne0] = sum_k src0[row, k] * src1[col, k])
// Both variants stage FP32 operands through IEEE-754 half in threadgroup memory.

#include <metal_stdlib>
using namespace metal;

struct BellowsLlamaMulMmArgs {
    int32_t  ne00; // K
    int32_t  ne0;  // N_out (rows of src0)
    int32_t  ne1;  // M_out (rows of src1)
    uint64_t nb01; // src0 row stride in bytes
    uint64_t nb11; // src1 row stride in bytes
    int32_t  swz;  // X-strip L2 swizzle width (0 = disabled, e.g. 8)
    int32_t  acc_f32; // 1 = unpack half->float2 FMA, 0 = packed half2 FMA flushed per tile
};

static inline uint4 c7_f32_f8_to_h8(device const float4 *p) {
    const half4 h0 = half4(p[0]);
    const half4 h1 = half4(p[1]);
    return uint4(as_type<uint2>(h0), as_type<uint2>(h1));
}

static inline void c7_fetch_b16_f32(device const float *y, thread uint4 &b0, thread uint4 &b1) {
    const half4 h0 = half4(*(device const float4 *)(y + 0));
    const half4 h1 = half4(*(device const float4 *)(y + 4));
    const half4 h2 = half4(*(device const float4 *)(y + 8));
    const half4 h3 = half4(*(device const float4 *)(y + 12));
    b0 = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
    b1 = uint4(as_type<uint2>(h2), as_type<uint2>(h3));
}

static inline void c7_store_b16_u4(
    threadgroup uint4 *sb4,
    int col,
    int k_chunk,
    int stride_u4,
    bool use_xor,
    uint4 b0,
    uint4 b1
) {
    const int c0 = 2 * k_chunk;
    const int c1 = c0 + 1;
    const int sw = use_xor ? (col & 7) : 0;
    sb4[col * stride_u4 + (c0 ^ sw)] = b0;
    sb4[col * stride_u4 + (c1 ^ sw)] = b1;
}

template <short NLR, short NCC>
static inline void c7_mma_half_u4(
    threadgroup const uint4 *lsma,
    threadgroup const uint4 *lsmb,
    short c_start,
    short c_count,
    short stride_u4,
    bool use_xor,
    short lr,
    short lc,
    thread float (&acc)[NLR][NCC]
) {
    half2 pacc[NLR][NCC];
    for (short rr = 0; rr < NLR; ++rr) {
        for (short cc = 0; cc < NCC; ++cc) {
            pacc[rr][cc] = half2(0.0h);
        }
    }

    #pragma clang loop unroll(disable)
    for (short i = 0; i < c_count; ++i) {
        const short c = c_start + i;
        const short sw_b = use_xor ? (c ^ lc) : c;
        const short sw_a = use_xor ? (c ^ lr) : c;

        uint4 bv[NCC];
        for (short cc = 0; cc < NCC; ++cc) {
            bv[cc] = lsmb[cc * (8 * stride_u4) + sw_b];
        }

        for (short rr = 0; rr < NLR; ++rr) {
            const uint4 av = lsma[rr * (8 * stride_u4) + sw_a];
            const half2 a0 = as_type<half2>(av.x);
            const half2 a1 = as_type<half2>(av.y);
            const half2 a2 = as_type<half2>(av.z);
            const half2 a3 = as_type<half2>(av.w);

            for (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a0, as_type<half2>(bv[cc].x), pacc[rr][cc]);
            }
            for (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a1, as_type<half2>(bv[cc].y), pacc[rr][cc]);
            }
            for (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a2, as_type<half2>(bv[cc].z), pacc[rr][cc]);
            }
            for (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a3, as_type<half2>(bv[cc].w), pacc[rr][cc]);
            }
        }
    }

    for (short rr = 0; rr < NLR; ++rr) {
        for (short cc = 0; cc < NCC; ++cc) {
            acc[rr][cc] += float(pacc[rr][cc][0]) + float(pacc[rr][cc][1]);
        }
    }
}

template <short NLR, short NCC>
static inline void c7_mma_f32_bk64(
    threadgroup const uint4 *lsma,
    threadgroup const uint4 *lsmb,
    short stride_u4,
    bool use_xor,
    short lr,
    short lc,
    thread float (&acc)[NLR][NCC]
) {
    float2 pacc[NLR][NCC];
    for (short rr = 0; rr < NLR; ++rr) {
        for (short cc = 0; cc < NCC; ++cc) {
            pacc[rr][cc] = float2(0.0f);
        }
    }

    #pragma clang loop unroll(disable)
    for (short c = 0; c < 8; ++c) {
        const short sw_b = use_xor ? (c ^ lc) : c;
        const short sw_a = use_xor ? (c ^ lr) : c;

        uint4 bv[NCC];
        for (short cc = 0; cc < NCC; ++cc) {
            bv[cc] = lsmb[cc * (8 * stride_u4) + sw_b];
        }

        for (short rr = 0; rr < NLR; ++rr) {
            const uint4 av = lsma[rr * (8 * stride_u4) + sw_a];
            const float2 a0 = float2(as_type<half2>(av.x));
            const float2 a1 = float2(as_type<half2>(av.y));
            const float2 a2 = float2(as_type<half2>(av.z));
            const float2 a3 = float2(as_type<half2>(av.w));

            for (short cc = 0; cc < NCC; ++cc) {
                pacc[rr][cc] = fma(a0, float2(as_type<half2>(bv[cc].x)), pacc[rr][cc]);
                pacc[rr][cc] = fma(a1, float2(as_type<half2>(bv[cc].y)), pacc[rr][cc]);
                pacc[rr][cc] = fma(a2, float2(as_type<half2>(bv[cc].z)), pacc[rr][cc]);
                pacc[rr][cc] = fma(a3, float2(as_type<half2>(bv[cc].w)), pacc[rr][cc]);
            }
        }
    }

    for (short rr = 0; rr < NLR; ++rr) {
        for (short cc = 0; cc < NCC; ++cc) {
            acc[rr][cc] += pacc[rr][cc][0] + pacc[rr][cc][1];
        }
    }
}

// ============================================================================
// C7 BK=64 Wave64 (exact bellows-llama kernel_mul_mm_w64_bk64 for float4x4)
// Requires ne00 % 64 == 0 (same precondition as bellows-llama C7 dispatch).
// ============================================================================
template <short NR0, short NR1, short NLR, short NCC, short NSG>
static inline void llama_mul_mm_w64_bk64_impl(
    constant BellowsLlamaMulMmArgs &args,
    device const char *src0,
    device const char *src1,
    device char *dst,
    threadgroup char *shmem,
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr int BK = 64;
    constexpr int NTG = 64 * NSG;
    constexpr int A_TPR = NTG / NR0;
    constexpr int B_TPC = NTG / NR1;
    constexpr bool use_xor = true;
    constexpr short stride_u4 = 8;

    threadgroup uint4 *sa4 = (threadgroup uint4 *)shmem;
    threadgroup uint4 *sb4 = sa4 + NR0 * (int)stride_u4;

    int tx = (int)tgpig.x;
    int ty = (int)tgpig.y;
    if (args.swz > 0) {
        const int gx = (args.ne1 + NR1 - 1) / NR1;
        const int sw = args.swz;
        if (gx > sw) {
            const int gy = (args.ne0 + NR0 - 1) / NR0;
            const int lin = ty * gx + tx;
            const int bsz = sw * gy;
            const int grp = lin / bsz;
            const int x0 = grp * sw;
            const int gw = min(sw, gx - x0);
            const int rem = lin - grp * bsz;
            ty = rem / gw;
            tx = x0 + (rem - ty * gw);
        }
    }

    const int r0 = ty * NR0;
    const int r1 = tx * NR1;
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    const short a_row = (short)(tiitg / A_TPR);
    const short a_c = (short)(tiitg % A_TPR);
    const short lr0 = a_row < nr0 ? a_row : (nr0 - 1);

    const short b_col = (short)(tiitg / B_TPC);
    const short b_c = (short)(tiitg % B_TPC);
    const short lr1 = b_col < nr1 ? b_col : (nr1 - 1);

    const int x_elem_off = (A_TPR == 4 ? 16 : 32) * (int)a_c;
    device const float *x = (device const float *)(src0 + args.nb01 * (uint64_t)(r0 + lr0)) + x_elem_off;

    const int iy = (B_TPC == 4 ? 16 : 32) * (int)b_c;
    device const float *y = (device const float *)(src1 + args.nb11 * (uint64_t)(r1 + lr1)) + iy;

    const short lane = (short)(tiitg & 63);
    const short lr = lane & 7;
    const short lc = lane >> 3;
    const short wave_r = (NR0 == 8 * NLR) ? 0 : (short)((8 * NLR) * (sgitg & 1));
    const short wave_c = (NR1 == 8 * NCC) ? 0 : (short)((8 * NCC) * (NR0 == 8 * NLR ? sgitg : (sgitg >> 1)));

    threadgroup const uint4 *lsma4 = sa4 + (wave_r + lr) * stride_u4;
    threadgroup const uint4 *lsmb4 = sb4 + (wave_c + lc) * stride_u4;

    float acc[NLR][NCC];
    for (short rr = 0; rr < NLR; ++rr) {
        for (short cc = 0; cc < NCC; ++cc) {
            acc[rr][cc] = 0.0f;
        }
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += BK) {
        uint4 b0, b1, b2, b3;
        if (B_TPC == 4) {
            c7_fetch_b16_f32(y, b0, b1);
        } else {
            c7_fetch_b16_f32(y, b0, b1);
            c7_fetch_b16_f32(y + 16, b2, b3);
        }

        device const float4 *xf = (device const float4 *)x;
        if (A_TPR == 4) {
            const uint4 a0 = c7_f32_f8_to_h8(xf + 0);
            const uint4 a1 = c7_f32_f8_to_h8(xf + 2);
            if (loop_k > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const int c0 = 2 * a_c;
            const int sw = a_row & 7;
            sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
            sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
        } else {
            const uint4 a0 = c7_f32_f8_to_h8(xf + 0);
            const uint4 a1 = c7_f32_f8_to_h8(xf + 2);
            const uint4 a2 = c7_f32_f8_to_h8(xf + 4);
            const uint4 a3 = c7_f32_f8_to_h8(xf + 6);
            if (loop_k > 0) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const int c0 = 4 * a_c;
            const int sw = a_row & 7;
            sa4[a_row * stride_u4 + ((c0 + 0) ^ sw)] = a0;
            sa4[a_row * stride_u4 + ((c0 + 1) ^ sw)] = a1;
            sa4[a_row * stride_u4 + ((c0 + 2) ^ sw)] = a2;
            sa4[a_row * stride_u4 + ((c0 + 3) ^ sw)] = a3;
        }

        if (B_TPC == 4) {
            c7_store_b16_u4(sb4, b_col, b_c, stride_u4, use_xor, b0, b1);
        } else {
            c7_store_b16_u4(sb4, b_col, 2 * b_c, stride_u4, use_xor, b0, b1);
            c7_store_b16_u4(sb4, b_col, 2 * b_c + 1, stride_u4, use_xor, b2, b3);
        }

        x += BK;
        y += BK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (args.acc_f32 != 0) {
            c7_mma_f32_bk64<NLR, NCC>(lsma4, lsmb4, stride_u4, use_xor, lr, lc, acc);
        } else {
            c7_mma_half_u4<NLR, NCC>(lsma4, lsmb4, 0, 4, stride_u4, use_xor, lr, lc, acc);
            c7_mma_half_u4<NLR, NCC>(lsma4, lsmb4, 4, 4, stride_u4, use_xor, lr, lc, acc);
        }
    }

    const int base_row = r0 + (int)wave_r;
    const int base_col = r1 + (int)wave_c;
    device float *Dbase = (device float *)dst;

    for (short rr = 0; rr < NLR; ++rr) {
        for (short cc = 0; cc < NCC; ++cc) {
            const int row = base_row + 8 * rr + lr;
            const int col = base_col + 8 * cc + lc;
            if (row < args.ne0 && col < args.ne1) {
                Dbase[row + (int64_t)col * args.ne0] = acc[rr][cc];
            }
        }
    }
}

kernel void llama_mul_mm_f32_f32_bk64_w64(
    constant BellowsLlamaMulMmArgs &args [[buffer(0)]],
    device const char *src0 [[buffer(1)]],
    device const char *src1 [[buffer(2)]],
    device char *dst [[buffer(3)]],
    threadgroup char *shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    llama_mul_mm_w64_bk64_impl<64, 64, 4, 4, 4>(args, src0, src1, dst, shmem, tgpig, tiitg, sgitg);
}

kernel void llama_mul_mm_f32_f32_bk64m_w64(
    constant BellowsLlamaMulMmArgs &args [[buffer(0)]],
    device const char *src0 [[buffer(1)]],
    device const char *src1 [[buffer(2)]],
    device char *dst [[buffer(3)]],
    threadgroup char *shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    llama_mul_mm_w64_bk64_impl<128, 64, 8, 4, 4>(args, src0, src1, dst, shmem, tgpig, tiitg, sgitg);
}

// ============================================================================
// Baseline bellows-llama NK=32 Wave64 (exact kernel_mul_mm_f32_f32_w64 logic)
// Handles arbitrary K tails safely via bounds-checked input loading.
// ============================================================================
kernel void llama_mul_mm_f32_f32_nk32_w64(
    constant BellowsLlamaMulMmArgs &args [[buffer(0)]],
    device const char *src0 [[buffer(1)]],
    device const char *src1 [[buffer(2)]],
    device char *dst [[buffer(3)]],
    threadgroup char *shmem [[threadgroup(0)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    constexpr int NR0 = 64;
    constexpr int NR1 = 64;
    constexpr int NK = 32;
    constexpr int NL0 = NK / 16; // 2
    constexpr int NL1 = NK / 8;  // 4
    constexpr short NLR = 4;
    constexpr short NCC = 4;

    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    const short lr0 = ((short)(tiitg / NL0)) < nr0 ? ((short)(tiitg / NL0)) : (nr0 - 1);
    const short lr1 = ((short)(tiitg / NL1)) < nr1 ? ((short)(tiitg / NL1)) : (nr1 - 1);
    const short il0 = (short)(tiitg % NL0);
    const short iy = (short)(8 * (tiitg % NL1));

    device const float *x = (device const float *)(src0 + args.nb01 * (uint64_t)(r0 + lr0)) + 16 * il0;
    device const float *y = (device const float *)(src1 + args.nb11 * (uint64_t)(r1 + lr1)) + iy;

    const short lane = (short)(tiitg & 63);
    const short lr = lane & 7;
    const short lc = lane >> 3;

    float acc[NLR][NCC];
    for (short i = 0; i < NLR; ++i) {
        for (short j = 0; j < NCC; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const bool loadA = tiitg < 128;
    threadgroup half *sa = (threadgroup half *)(shmem);
    threadgroup half *sb = (threadgroup half *)(shmem + 4096);

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (loadA) {
            const short sy = (tiitg / NL0) / 8;
            const short lx = (tiitg / NL0) % 8;
            for (short i = 0; i < 16; ++i) {
                const short sx = 2 * il0 + i / 8;
                const short ly = i & 7;
                const short ib = 8 * sx + sy;
                const int gk = loop_k + 16 * il0 + i;
                sa[64 * ib + 8 * lx + ly] = (gk < args.ne00) ? half(x[i]) : half(0.0h);
            }
        }

        {
            const short sx = (tiitg % NL1);
            const short sy = (tiitg / NL1) / 8;
            const short ly = (tiitg / NL1) % 8;
            const short ib = 8 * sx + sy;
            for (short i = 0; i < 8; ++i) {
                const int gk = loop_k + iy + i;
                sb[64 * ib + 8 * ly + i] = (gk < args.ne00) ? half(y[i]) : half(0.0h);
            }
        }

        x += NK;
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half *lsma = sa + 4 * 64 * (sgitg & 1);
        threadgroup const half *lsmb = sb + 4 * 64 * (sgitg >> 1);

        if (args.acc_f32 != 0) {
            float2 pacc[NLR][NCC];
            for (short rr = 0; rr < NLR; ++rr) {
                for (short cc = 0; cc < NCC; ++cc) {
                    pacc[rr][cc] = float2(0.0f);
                }
            }
            for (short ik = 0; ik < NK / 8; ++ik) {
                for (short k = 0; k < 8; k += 2) {
                    half2 av[NLR];
                    half2 bv[NCC];
                    for (short rr = 0; rr < NLR; ++rr) {
                        av[rr] = *(threadgroup const half2 *)(lsma + 64 * rr + 8 * lr + k);
                    }
                    for (short cc = 0; cc < NCC; ++cc) {
                        bv[cc] = *(threadgroup const half2 *)(lsmb + 64 * cc + 8 * lc + k);
                    }
                    for (short rr = 0; rr < NLR; ++rr) {
                        for (short cc = 0; cc < NCC; ++cc) {
                            pacc[rr][cc] = fma(float2(av[rr]), float2(bv[cc]), pacc[rr][cc]);
                        }
                    }
                }
                lsma += 8 * 64;
                lsmb += 8 * 64;
            }
            for (short rr = 0; rr < NLR; ++rr) {
                for (short cc = 0; cc < NCC; ++cc) {
                    acc[rr][cc] += pacc[rr][cc][0] + pacc[rr][cc][1];
                }
            }
        } else {
            half2 pacc[NLR][NCC];
            for (short rr = 0; rr < NLR; ++rr) {
                for (short cc = 0; cc < NCC; ++cc) {
                    pacc[rr][cc] = half2(0.0h);
                }
            }
            for (short ik = 0; ik < NK / 8; ++ik) {
                for (short k = 0; k < 8; k += 2) {
                    half2 av[NLR];
                    half2 bv[NCC];
                    for (short rr = 0; rr < NLR; ++rr) {
                        av[rr] = *(threadgroup const half2 *)(lsma + 64 * rr + 8 * lr + k);
                    }
                    for (short cc = 0; cc < NCC; ++cc) {
                        bv[cc] = *(threadgroup const half2 *)(lsmb + 64 * cc + 8 * lc + k);
                    }
                    for (short rr = 0; rr < NLR; ++rr) {
                        for (short cc = 0; cc < NCC; ++cc) {
                            pacc[rr][cc] = fma(av[rr], bv[cc], pacc[rr][cc]);
                        }
                    }
                }
                lsma += 8 * 64;
                lsmb += 8 * 64;
            }
            for (short rr = 0; rr < NLR; ++rr) {
                for (short cc = 0; cc < NCC; ++cc) {
                    acc[rr][cc] += float(pacc[rr][cc][0]) + float(pacc[rr][cc][1]);
                }
            }
        }
    }

    const int base_row = r0 + 32 * (sgitg & 1);
    const int base_col = r1 + 32 * (sgitg >> 1);
    device float *Dbase = (device float *)dst;
    for (short rr = 0; rr < NLR; ++rr) {
        for (short cc = 0; cc < NCC; ++cc) {
            const int row = base_row + 8 * rr + lr;
            const int col = base_col + 8 * cc + lc;
            if (row < args.ne0 && col < args.ne1) {
                Dbase[row + (int64_t)col * args.ne0] = acc[rr][cc];
            }
        }
    }
}
