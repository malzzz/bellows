#include <metal_stdlib>
using namespace metal;

#include "fa_prefill_sparse_kargs.h"

constant bool FC_per_head_mask [[function_constant(0)]];

// Wave64 sparse-index-list prefill Flash Attention for AMD gfx906 (DK=256, DV=256, F16 K/V).
// Consumes indexer_top_k [n_top_k, n_batch] (int32) directly, bypassing TOP_K_MASK and
// dense 64K mask scanning. Supports both:
//   - has_mask == 0: zero-mask-read exact causal check (i11 <= causal_q_base + iq1)
//   - has_mask == 1: exact base F16 mask check at selected indices (multi-slot / SWA / bias)

// -----------------------------------------------------------------------------
// Variant family 1: Single-wave64 per TG (NT = 64, BQ = 4, SUBW = 16, BK in {8, 16})
// Zero threadgroup_barrier (intra-wave simdgroup_barrier only), register-resident sIdx/sMask
// via simd_shuffle, 16B coalesced uint4 K/V loads (32 lanes = 512B row), 8 KiB LDS/TG.
// -----------------------------------------------------------------------------
template <short BK, bool FP32_QK, bool OVERLAP_V>
kernel void kernel_fa_prefill_sparse_1w_dk256(
        constant fa_prefill_sparse_kargs & args [[buffer(0)]],
        device const char * q                   [[buffer(1)]],
        device const char * k                   [[buffer(2)]],
        device const char * v                   [[buffer(3)]],
        device const char * mask                [[buffer(4)]],
        device const char * sinks               [[buffer(5)]],
        device const char * topk_idx            [[buffer(6)]],
        device       char * dst                 [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr short DK     = 256;
    constexpr short DV     = 256;
    constexpr short DK4    = DK / 4;   // 64
    constexpr short DV4    = DV / 4;   // 64
    constexpr short DK8    = DK / 8;   // 32 uint4s per row (512 bytes)
    constexpr short BQ     = 4;
    constexpr short SUBW   = 16;
    constexpr short QTR    = SUBW / 4; // 4
    constexpr short NCK    = DK4 / SUBW; // 4
    constexpr short NCV    = DV4 / SUBW; // 4
    constexpr short STEPS  = BK / 2;     // 64 lanes load 2 rows of 32 uint4s per step
    constexpr float LOG2E  = 1.4426950408889634f;

    // For BK=8 + OVERLAP_V: separate 4 KiB sK + 4 KiB sV = 8 KiB total (8 waves/CU).
    // For BK=16 + !OVERLAP_V: shared 8 KiB sKV (8 waves/CU).
    constexpr int SKV_U4 = OVERLAP_V ? (BK * DK8 * 2) : (BK * DK8);
    threadgroup uint4 sKV_u4[SKV_U4];
    threadgroup half4 * sK = (threadgroup half4 *) sKV_u4;
    threadgroup half4 * sV = OVERLAP_V
        ? (threadgroup half4 *) (sKV_u4 + BK * DK8)
        : (threadgroup half4 *) sKV_u4;

    const int iq1    = (int) tgpig.x / args.n_q_tiles;
    const int g_tile = (int) tgpig.x % args.n_q_tiles;
    const int g_base = g_tile * BQ;
    if (iq1 >= args.ne01 || g_base >= args.gqa) {
        return;
    }

    const int ikv2 = (int) tgpig.y;
    const int iq3  = (int) tgpig.z / args.nwg;
    const int iwg  = (args.nwg == 1) ? 0 : ((int) tgpig.z % args.nwg);
    const int ikv3 = iq3 / args.n_kv_batch_div;

    const short sw  = (short) (tiisg >> 4); // 0..3
    const short lch = (short) (tiisg & 15); // 0..15
    const short g   = (short) (g_base + sw);
    const bool  valid_sw = (g < args.gqa);
    const int   iq2      = ikv2 * args.gqa + g;

    using q_vec_t = typename conditional<FP32_QK, float4, half4>::type;
    q_vec_t myq[NCK];
    if (valid_sw) {
        device const float4 * q4 = (device const float4 *)
            (q + (uint64_t) iq1 * args.nb01 + (uint64_t) iq2 * args.nb02 + (uint64_t) iq3 * args.nb03);
        #pragma unroll
        for (short c = 0; c < NCK; ++c) {
            const float4 qv = q4[lch + c * SUBW];
            myq[c] = q_vec_t(qv);
        }
    } else {
        #pragma unroll
        for (short c = 0; c < NCK; ++c) {
            myq[c] = q_vec_t(0);
        }
    }

    device const char * kp = k + (uint64_t) ikv2 * args.nb12 + (uint64_t) ikv3 * args.nb13;
    device const char * vp = v + (uint64_t) ikv2 * args.nb22 + (uint64_t) ikv3 * args.nb23;

    const bool has_mask        = (args.has_mask != 0);
    const bool shared_head_msk = has_mask && !FC_per_head_mask;
    const bool per_head_msk    = has_mask && FC_per_head_mask;

    device const half * pm_shared = shared_head_msk
        ? (device const half *) (mask + (uint64_t) (iq1 % args.ne31) * args.nb31
                                      + (uint64_t) (iq3 % args.ne33) * args.nb33)
        : nullptr;
    device const half * pm_sw = (per_head_msk && valid_sw)
        ? (device const half *) (mask + (uint64_t) (iq1 % args.ne31) * args.nb31
                                      + (uint64_t) (iq2 % args.ne32) * args.nb32
                                      + (uint64_t) (iq3 % args.ne33) * args.nb33)
        : nullptr;

    device const int32_t * pidx = (device const int32_t *)
        (topk_idx + (uint64_t) iq1 * args.nbk1 + (uint64_t) iq3 * args.nbk2);

    float4 acc[NCV];
    #pragma unroll
    for (short c = 0; c < NCV; ++c) {
        acc[c] = float4(0.0f);
    }
    float m = -FLT_MAX / 2;
    float s = 0.0f;

    const int n_tiles   = (args.n_top_k + BK - 1) / BK;
    const int tiles_per = (n_tiles + args.nwg - 1) / args.nwg;
    const int t_start   = iwg * tiles_per;
    const int t_end     = min(t_start + tiles_per, n_tiles);

    const short half_wave = (short) (tiisg >> 5); // 0 or 1
    const short u4_col    = (short) (tiisg & 31); // 0..31
    const short qtr_id    = (short) (lch / QTR);  // 0..3
    const short qtr_off   = (short) (lch & (QTR - 1));
    const short t_my      = (qtr_off < (BK / 4)) ? (short) ((qtr_off << 2) + qtr_id) : BK;
    const ushort sub_base = (ushort) (tiisg & ~(SUBW - 1));
    const int causal_lim  = (args.causal_q_base >= 0) ? (args.causal_q_base + iq1) : INT_MAX;

    for (int tile = t_start; tile < t_end; ++tile) {
        const int j0 = tile * BK;

        int   idx_reg  = -1;
        float mask_reg = -INFINITY;
        if (tiisg < (ushort) BK) {
            const int j = j0 + (int) tiisg;
            if (j < args.n_top_k) {
                const int i11 = pidx[j];
                if (i11 >= 0 && i11 < args.ne11) {
                    if (shared_head_msk) {
                        const float mv = (float) pm_shared[i11];
                        if (isfinite(mv) && mv > -1e30f) {
                            idx_reg  = i11;
                            mask_reg = mv;
                        }
                    } else if (per_head_msk) {
                        idx_reg  = i11;
                        mask_reg = 0.0f;
                    } else {
                        if (i11 <= causal_lim) {
                            idx_reg  = i11;
                            mask_reg = 0.0f;
                        }
                    }
                }
            }
        }

        if (simd_max(idx_reg) < 0) {
            continue;
        }

        // Cooperative coalesced 16B K loads (32 lanes = 512B full row)
        #pragma unroll
        for (short u = 0; u < STEPS; ++u) {
            const short r   = (short) (2 * u + half_wave);
            const int   i11 = simd_shuffle(idx_reg, (ushort) r);
            uint4 kv = uint4(0);
            if (i11 >= 0) {
                kv = ((device const uint4 *) (kp + (uint64_t) i11 * args.nb11))[u4_col];
            }
            sKV_u4[r * DK8 + u4_col] = kv;
        }

        // Overlap V global loads in registers while computing Q.K + softmax (BK=8 path)
        uint4 tv_reg[OVERLAP_V ? STEPS : 1];
        if (OVERLAP_V) {
            #pragma unroll
            for (short u = 0; u < STEPS; ++u) {
                const short r   = (short) (2 * u + half_wave);
                const int   i11 = simd_shuffle(idx_reg, (ushort) r);
                uint4 vv = uint4(0);
                if (i11 >= 0) {
                    vv = ((device const uint4 *) (vp + (uint64_t) i11 * args.nb21))[u4_col];
                }
                tv_reg[u] = vv;
            }
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Score 4 keys per step with 4-key butterfly reduce-scatter
        float sc_my = -INFINITY;
        for (short t0 = 0; t0 < BK; t0 += 4) {
            float d0, d1, d2, d3;
            if (FP32_QK) {
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                #pragma unroll
                for (short c = 0; c < NCK; ++c) {
                    const short  ch = lch + c * SUBW;
                    const float4 qv = float4(myq[c]);
                    p0 += dot(qv, float4(sK[(t0 + 0) * DK4 + ch]));
                    p1 += dot(qv, float4(sK[(t0 + 1) * DK4 + ch]));
                    p2 += dot(qv, float4(sK[(t0 + 2) * DK4 + ch]));
                    p3 += dot(qv, float4(sK[(t0 + 3) * DK4 + ch]));
                }
                d0 = p0; d1 = p1; d2 = p2; d3 = p3;
            } else {
                half2 p0 = half2(0.0h), p1 = half2(0.0h), p2 = half2(0.0h), p3 = half2(0.0h);
                #pragma unroll
                for (short c = 0; c < NCK; ++c) {
                    const short ch = lch + c * SUBW;
                    const half4 qv = half4(myq[c]);
                    const half4 k0 = sK[(t0 + 0) * DK4 + ch];
                    const half4 k1 = sK[(t0 + 1) * DK4 + ch];
                    const half4 k2 = sK[(t0 + 2) * DK4 + ch];
                    const half4 k3 = sK[(t0 + 3) * DK4 + ch];
                    p0 = fma(qv.xy, k0.xy, fma(qv.zw, k0.zw, p0));
                    p1 = fma(qv.xy, k1.xy, fma(qv.zw, k1.zw, p1));
                    p2 = fma(qv.xy, k2.xy, fma(qv.zw, k2.zw, p2));
                    p3 = fma(qv.xy, k3.xy, fma(qv.zw, k3.zw, p3));
                }
                d0 = (float) p0.x + (float) p0.y;
                d1 = (float) p1.x + (float) p1.y;
                d2 = (float) p2.x + (float) p2.y;
                d3 = (float) p3.x + (float) p3.y;
            }

            const bool b_hi = (lch & (SUBW / 2)) != 0;
            d0 = (b_hi ? d2 : d0) + simd_shuffle_xor(b_hi ? d0 : d2, (ushort) (SUBW / 2));
            d1 = (b_hi ? d3 : d1) + simd_shuffle_xor(b_hi ? d1 : d3, (ushort) (SUBW / 2));
            const bool b_lo = (lch & (SUBW / 4)) != 0;
            d0 = (b_lo ? d1 : d0) + simd_shuffle_xor(b_lo ? d0 : d1, (ushort) (SUBW / 4));
            d0 += simd_shuffle_xor(d0, 2);
            d0 += simd_shuffle_xor(d0, 1);

            if (qtr_off == (t0 >> 2)) {
                sc_my = d0 * args.scale;
            }
        }

        const ushort shuf_lane = (t_my < BK) ? (ushort) t_my : (ushort) 0;
        const int    i11_shuf  = simd_shuffle(idx_reg,  shuf_lane);
        const float  mv_shuf   = simd_shuffle(mask_reg, shuf_lane);
        const int    i11_my    = (t_my < BK) ? i11_shuf : -1;
        float        mv_my     = (t_my < BK) ? mv_shuf  : -INFINITY;
        bool         ok_my     = valid_sw && (t_my < BK) && (i11_my >= 0);

        if (per_head_msk) {
            if (ok_my) {
                mv_my = (float) pm_sw[i11_my];
                ok_my = isfinite(mv_my) && (mv_my > -1e30f);
            } else {
                mv_my = -INFINITY;
            }
        } else {
            ok_my = ok_my && isfinite(mv_my) && (mv_my > -1e30f);
        }

        float pp = ok_my
            ? ((args.logit_softcap != 0.0f ? args.logit_softcap * precise::tanh(sc_my) : sc_my) + mv_my)
            : -INFINITY;
        if (pp <= -1e30f) {
            pp = -INFINITY;
        }

        float m_pg = pp;
        #pragma unroll
        for (ushort o = 1; o < SUBW; o <<= 1) {
            m_pg = max(m_pg, simd_shuffle_xor(m_pg, o));
        }

        const bool  row_has = valid_sw && (m_pg > -1e30f);
        const float nm      = row_has ? max(m, m_pg) : m;
        const float corr    = (row_has && m > -1e30f) ? exp2((m - nm) * LOG2E) : (row_has ? 0.0f : 1.0f);
        const float w_my    = (row_has && pp > -1e30f) ? exp2((pp - nm) * LOG2E) : 0.0f;

        float psum = w_my;
        #pragma unroll
        for (ushort o = 1; o < SUBW; o <<= 1) {
            psum += simd_shuffle_xor(psum, o);
        }

        if (row_has) {
            s = s * corr + psum;
            m = nm;
            #pragma unroll
            for (short c = 0; c < NCV; ++c) {
                acc[c] *= corr;
            }
        }

        if (OVERLAP_V) {
            #pragma unroll
            for (short u = 0; u < STEPS; ++u) {
                const short r = (short) (2 * u + half_wave);
                sKV_u4[(BK + r) * DK8 + u4_col] = tv_reg[u];
            }
        } else {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (short u = 0; u < STEPS; ++u) {
                const short r   = (short) (2 * u + half_wave);
                const int   i11 = simd_shuffle(idx_reg, (ushort) r);
                uint4 vv = uint4(0);
                if (i11 >= 0) {
                    vv = ((device const uint4 *) (vp + (uint64_t) i11 * args.nb21))[u4_col];
                }
                sKV_u4[r * DK8 + u4_col] = vv;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_max(row_has ? 1.0f : 0.0f) > 0.0f) {
            for (short t = 0; t < BK; ++t) {
                const ushort lane_t = (ushort) ((t & 3) * QTR + (t >> 2));
                const float  pt     = simd_shuffle(w_my, (ushort) (sub_base + lane_t));
                #pragma unroll
                for (short c = 0; c < NCV; ++c) {
                    const short ch = lch + c * SUBW;
                    const float4 vv = float4(sV[t * DV4 + ch]);
                    if (FC_per_head_mask) {
                        acc[c] = (pt > 0.0f) ? fma(pt, vv, acc[c]) : acc[c];
                    } else {
                        acc[c] = fma(pt, vv, acc[c]);
                    }
                }
            }
        }
        if (!OVERLAP_V) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!valid_sw) {
        return;
    }

    float scorr = 1.0f;
    if (args.has_sinks && (args.nwg == 1 || iwg == 0)) {
        const float sk = ((device const float *) sinks)[iq2];
        const float nm = max(m, sk);
        scorr = (m > -1e30f) ? exp2((m - nm) * LOG2E) : 0.0f;
        s     = s * scorr + exp2((sk - nm) * LOG2E);
        m     = nm;
    }

    const int64_t nrows = (int64_t) args.ne1 * args.ne2 * args.ne3;
    const int64_t rid   = (int64_t) iq3 * args.ne2 * args.ne1 + iq2 + (int64_t) iq1 * args.ne1;
    device float4 * dst4    = (device float4 *) dst;
    device float2 * part_sm = (device float2 *) ((device float *) dst + (uint64_t) nrows * (uint64_t) args.nwg * DV);

    if (args.nwg == 1) {
        const float inv = (s > 0.0f ? (1.0f / s) : 0.0f) * scorr;
        #pragma unroll
        for (short c = 0; c < NCV; ++c) {
            dst4[rid * DV4 + lch + c * SUBW] = acc[c] * inv;
        }
    } else {
        #pragma unroll
        for (short c = 0; c < NCV; ++c) {
            dst4[(rid * args.nwg + iwg) * DV4 + lch + c * SUBW] = acc[c] * scorr;
        }
        if (lch == 0) {
            part_sm[rid * args.nwg + iwg] = float2(s, m);
        }
    }
}

// -----------------------------------------------------------------------------
// Variant family 2: Multi-wave64 pipelined TG
//   - BQ=4,  SUBW=32, NT=128 (2 waves/TG), BK=16: 16 KiB LDS (sK+sV), 2 barriers/tile, V overlapped!
//   - BQ=16, SUBW=16, NT=256 (4 waves/TG), BK=16: 16 KiB LDS (sK+sV), 16x KV reuse for 1-die MQA!
// -----------------------------------------------------------------------------
template <short BQ, short BK, short SUBW, bool FP32_QK, bool SHARED_KV = false>
kernel void kernel_fa_prefill_sparse_mw_dk256(
        constant fa_prefill_sparse_kargs & args [[buffer(0)]],
        device const char * q                   [[buffer(1)]],
        device const char * k                   [[buffer(2)]],
        device const char * v                   [[buffer(3)]],
        device const char * mask                [[buffer(4)]],
        device const char * sinks               [[buffer(5)]],
        device const char * topk_idx            [[buffer(6)]],
        device       char * dst                 [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr short DK            = 256;
    constexpr short DV            = 256;
    constexpr short DK4           = DK / 4;          // 64
    constexpr short DV4           = DV / 4;          // 64
    constexpr short DK8           = DK / 8;          // 32 uint4s per row
    constexpr short NT            = BQ * SUBW;       // 128 or 256
    constexpr short QTR           = SUBW / 4;        // 8 or 4
    constexpr short NCK           = DK4 / SUBW;      // 2 or 4
    constexpr short NCV           = DV4 / SUBW;      // 2 or 4
    constexpr short ROWS_PER_STEP = NT / 32;         // 4 or 8
    constexpr short LOAD_STEPS    = BK / ROWS_PER_STEP; // 4 or 2
    constexpr float LOG2E         = 1.4426950408889634f;

    // When SHARED_KV=true, K and V reuse one 8 KiB LDS slab (+272B meta = 8464B <= 16 KiB)
    // so NT=128 fits 4 full TGs/CU (512 threads/CU = 8 waves/CU) instead of 3 TGs/CU.
    constexpr int SKV_U4 = SHARED_KV ? (BK * DK8) : (BK * DK8 * 2);
    threadgroup uint4 sKV_u4[SKV_U4];
    threadgroup int   sIdx[2][BK];
    threadgroup float sMask[2][BK];
    threadgroup int   sh_any[2];

    threadgroup half4 * sK = (threadgroup half4 *) sKV_u4;
    threadgroup half4 * sV = SHARED_KV
        ? (threadgroup half4 *) sKV_u4
        : (threadgroup half4 *) (sKV_u4 + BK * DK8);

    const int iq1    = (int) tgpig.x / args.n_q_tiles;
    const int g_tile = (int) tgpig.x % args.n_q_tiles;
    const int g_base = g_tile * BQ;
    if (iq1 >= args.ne01 || g_base >= args.gqa) {
        return;
    }

    const int ikv2 = (int) tgpig.y;
    const int iq3  = (int) tgpig.z / args.nwg;
    const int iwg  = (args.nwg == 1) ? 0 : ((int) tgpig.z % args.nwg);
    const int ikv3 = iq3 / args.n_kv_batch_div;

    const short sw  = (short) (tiitg / SUBW);
    const short lch = (short) (tiitg % SUBW);
    const short g   = (short) (g_base + sw);
    const bool  valid_sw = (g < args.gqa);
    const int   iq2      = ikv2 * args.gqa + g;

    using q_vec_t = typename conditional<FP32_QK, float4, half4>::type;
    q_vec_t myq[NCK];
    if (valid_sw) {
        device const float4 * q4 = (device const float4 *)
            (q + (uint64_t) iq1 * args.nb01 + (uint64_t) iq2 * args.nb02 + (uint64_t) iq3 * args.nb03);
        #pragma unroll
        for (short c = 0; c < NCK; ++c) {
            const float4 qv = q4[lch + c * SUBW];
            myq[c] = q_vec_t(qv);
        }
    } else {
        #pragma unroll
        for (short c = 0; c < NCK; ++c) {
            myq[c] = q_vec_t(0);
        }
    }

    device const char * kp = k + (uint64_t) ikv2 * args.nb12 + (uint64_t) ikv3 * args.nb13;
    device const char * vp = v + (uint64_t) ikv2 * args.nb22 + (uint64_t) ikv3 * args.nb23;

    const bool has_mask        = (args.has_mask != 0);
    const bool shared_head_msk = has_mask && !FC_per_head_mask;
    const bool per_head_msk    = has_mask && FC_per_head_mask;

    device const half * pm_shared = shared_head_msk
        ? (device const half *) (mask + (uint64_t) (iq1 % args.ne31) * args.nb31
                                      + (uint64_t) (iq3 % args.ne33) * args.nb33)
        : nullptr;
    device const half * pm_sw = (per_head_msk && valid_sw)
        ? (device const half *) (mask + (uint64_t) (iq1 % args.ne31) * args.nb31
                                      + (uint64_t) (iq2 % args.ne32) * args.nb32
                                      + (uint64_t) (iq3 % args.ne33) * args.nb33)
        : nullptr;

    device const int32_t * pidx = (device const int32_t *)
        (topk_idx + (uint64_t) iq1 * args.nbk1 + (uint64_t) iq3 * args.nbk2);

    float4 acc[NCV];
    #pragma unroll
    for (short c = 0; c < NCV; ++c) {
        acc[c] = float4(0.0f);
    }
    float m = -FLT_MAX / 2;
    float s = 0.0f;

    const int n_tiles   = (args.n_top_k + BK - 1) / BK;
    const int tiles_per = (n_tiles + args.nwg - 1) / args.nwg;
    const int t_start   = iwg * tiles_per;
    const int t_end     = min(t_start + tiles_per, n_tiles);

    const short row_grp   = (short) (tiitg >> 5); // 0..ROWS_PER_STEP-1
    const short u4_col    = (short) (tiitg & 31); // 0..31
    const short qtr_id    = (short) (lch / QTR);  // 0..3
    const short qtr_off   = (short) (lch & (QTR - 1));
    const short t_my      = (qtr_off < (BK / 4)) ? (short) ((qtr_off << 2) + qtr_id) : BK;
    const ushort sub_base = (ushort) (tiisg & ~(SUBW - 1));
    const int causal_lim  = (args.causal_q_base >= 0) ? (args.causal_q_base + iq1) : INT_MAX;

    // Prologue: load first tile's indices into slot 0 (wave 0 lanes 0..BK-1)
    if (t_start < t_end) {
        if (tiitg < 64) {
            int   idx_v = -1;
            float msk_v = -INFINITY;
            if (tiitg < (ushort) BK) {
                const int j = t_start * BK + (int) tiitg;
                if (j < args.n_top_k) {
                    const int i11 = pidx[j];
                    if (i11 >= 0 && i11 < args.ne11) {
                        if (shared_head_msk) {
                            const float mv = (float) pm_shared[i11];
                            if (isfinite(mv) && mv > -1e30f) {
                                idx_v = i11;
                                msk_v = mv;
                            }
                        } else if (per_head_msk) {
                            idx_v = i11;
                            msk_v = 0.0f;
                        } else if (i11 <= causal_lim) {
                            idx_v = i11;
                            msk_v = 0.0f;
                        }
                    }
                }
                sIdx[0][tiitg]  = idx_v;
                sMask[0][tiitg] = msk_v;
            }
            const int any0 = (simd_max(idx_v) >= 0) ? 1 : 0;
            if (tiitg == 0) {
                sh_any[0] = any0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int tile = t_start; tile < t_end; ++tile) {
        const int cur = (tile - t_start) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (tile + 1) < t_end;

        if (sh_any[cur] == 0) {
            if (has_next && tiitg < 64) {
                int   idx_v = -1;
                float msk_v = -INFINITY;
                if (tiitg < (ushort) BK) {
                    const int j = (tile + 1) * BK + (int) tiitg;
                    if (j < args.n_top_k) {
                        const int i11 = pidx[j];
                        if (i11 >= 0 && i11 < args.ne11) {
                            if (shared_head_msk) {
                                const float mv = (float) pm_shared[i11];
                                if (isfinite(mv) && mv > -1e30f) {
                                    idx_v = i11;
                                    msk_v = mv;
                                }
                            } else if (per_head_msk) {
                                idx_v = i11;
                                msk_v = 0.0f;
                            } else if (i11 <= causal_lim) {
                                idx_v = i11;
                                msk_v = 0.0f;
                            }
                        }
                    }
                    sIdx[nxt][tiitg]  = idx_v;
                    sMask[nxt][tiitg] = msk_v;
                }
                const int anyn = (simd_max(idx_v) >= 0) ? 1 : 0;
                if (tiitg == 0) {
                    sh_any[nxt] = anyn;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // Step 1: Load K tile into sK (16B coalesced uint4 loads)
        int row_i11[LOAD_STEPS];
        #pragma unroll
        for (short u = 0; u < LOAD_STEPS; ++u) {
            const short r   = (short) (u * ROWS_PER_STEP + row_grp);
            const int   i11 = sIdx[cur][r];
            row_i11[u] = i11;
            uint4 kv = uint4(0);
            if (i11 >= 0) {
                kv = ((device const uint4 *) (kp + (uint64_t) i11 * args.nb11))[u4_col];
            }
            sKV_u4[r * DK8 + u4_col] = kv;
        }

        // Barrier A: sK ready for Q.K, and prior tile's P.V finished reading sV
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 2: Issue V loads into registers while Q.K + softmax execute
        uint4 tv_reg[LOAD_STEPS];
        #pragma unroll
        for (short u = 0; u < LOAD_STEPS; ++u) {
            const int i11 = row_i11[u];
            uint4 vv = uint4(0);
            if (i11 >= 0) {
                vv = ((device const uint4 *) (vp + (uint64_t) i11 * args.nb21))[u4_col];
            }
            tv_reg[u] = vv;
        }

        // Step 3: Q @ sK^T (4-key butterfly reduce-scatter)
        float sc_my = -INFINITY;
        #pragma unroll
        for (short t0 = 0; t0 < BK; t0 += 4) {
            float d0, d1, d2, d3;
            if (FP32_QK) {
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                #pragma unroll
                for (short c = 0; c < NCK; ++c) {
                    const short  ch = lch + c * SUBW;
                    const float4 qv = float4(myq[c]);
                    p0 += dot(qv, float4(sK[(t0 + 0) * DK4 + ch]));
                    p1 += dot(qv, float4(sK[(t0 + 1) * DK4 + ch]));
                    p2 += dot(qv, float4(sK[(t0 + 2) * DK4 + ch]));
                    p3 += dot(qv, float4(sK[(t0 + 3) * DK4 + ch]));
                }
                d0 = p0; d1 = p1; d2 = p2; d3 = p3;
            } else {
                half2 p0 = half2(0.0h), p1 = half2(0.0h), p2 = half2(0.0h), p3 = half2(0.0h);
                #pragma unroll
                for (short c = 0; c < NCK; ++c) {
                    const short ch = lch + c * SUBW;
                    const half4 qv = half4(myq[c]);
                    const half4 k0 = sK[(t0 + 0) * DK4 + ch];
                    const half4 k1 = sK[(t0 + 1) * DK4 + ch];
                    const half4 k2 = sK[(t0 + 2) * DK4 + ch];
                    const half4 k3 = sK[(t0 + 3) * DK4 + ch];
                    p0 = fma(qv.xy, k0.xy, fma(qv.zw, k0.zw, p0));
                    p1 = fma(qv.xy, k1.xy, fma(qv.zw, k1.zw, p1));
                    p2 = fma(qv.xy, k2.xy, fma(qv.zw, k2.zw, p2));
                    p3 = fma(qv.xy, k3.xy, fma(qv.zw, k3.zw, p3));
                }
                d0 = (float) p0.x + (float) p0.y;
                d1 = (float) p1.x + (float) p1.y;
                d2 = (float) p2.x + (float) p2.y;
                d3 = (float) p3.x + (float) p3.y;
            }

            const bool b_hi = (lch & (SUBW / 2)) != 0;
            d0 = (b_hi ? d2 : d0) + simd_shuffle_xor(b_hi ? d0 : d2, (ushort) (SUBW / 2));
            d1 = (b_hi ? d3 : d1) + simd_shuffle_xor(b_hi ? d1 : d3, (ushort) (SUBW / 2));
            const bool b_lo = (lch & (SUBW / 4)) != 0;
            d0 = (b_lo ? d1 : d0) + simd_shuffle_xor(b_lo ? d0 : d1, (ushort) (SUBW / 4));
            #pragma unroll
            for (ushort o = 1; o < QTR; o <<= 1) {
                d0 += simd_shuffle_xor(d0, o);
            }

            if (qtr_off == (t0 >> 2)) {
                sc_my = d0 * args.scale;
            }
        }

        const int i11_my = (t_my < BK) ? sIdx[cur][t_my]  : -1;
        float     mv_my  = (t_my < BK) ? sMask[cur][t_my] : -INFINITY;
        bool      ok_my  = valid_sw && (t_my < BK) && (i11_my >= 0);

        if (per_head_msk) {
            if (ok_my) {
                mv_my = (float) pm_sw[i11_my];
                ok_my = isfinite(mv_my) && (mv_my > -1e30f);
            } else {
                mv_my = -INFINITY;
            }
        } else {
            ok_my = ok_my && isfinite(mv_my) && (mv_my > -1e30f);
        }

        float pp = ok_my
            ? ((args.logit_softcap != 0.0f ? args.logit_softcap * precise::tanh(sc_my) : sc_my) + mv_my)
            : -INFINITY;
        if (pp <= -1e30f) {
            pp = -INFINITY;
        }

        float m_pg = pp;
        #pragma unroll
        for (ushort o = 1; o < SUBW; o <<= 1) {
            m_pg = max(m_pg, simd_shuffle_xor(m_pg, o));
        }

        const bool  row_has = valid_sw && (m_pg > -1e30f);
        const float nm      = row_has ? max(m, m_pg) : m;
        const float corr    = (row_has && m > -1e30f) ? exp2((m - nm) * LOG2E) : (row_has ? 0.0f : 1.0f);
        const float w_my    = (row_has && pp > -1e30f) ? exp2((pp - nm) * LOG2E) : 0.0f;

        float psum = w_my;
        #pragma unroll
        for (ushort o = 1; o < SUBW; o <<= 1) {
            psum += simd_shuffle_xor(psum, o);
        }

        if (row_has) {
            s = s * corr + psum;
            m = nm;
            #pragma unroll
            for (short c = 0; c < NCV; ++c) {
                acc[c] *= corr;
            }
        }

        // Step 4: Store prefetched V registers into sV and preload next tile's indices
        if (SHARED_KV) {
            // Ensure all waves finished reading sK before reusing sKV_u4 for V
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma unroll
        for (short u = 0; u < LOAD_STEPS; ++u) {
            const short r = (short) (u * ROWS_PER_STEP + row_grp);
            sKV_u4[(SHARED_KV ? r : (BK + r)) * DK8 + u4_col] = tv_reg[u];
        }

        if (has_next && tiitg < 64) {
            int   idx_v = -1;
            float msk_v = -INFINITY;
            if (tiitg < (ushort) BK) {
                const int j = (tile + 1) * BK + (int) tiitg;
                if (j < args.n_top_k) {
                    const int i11 = pidx[j];
                    if (i11 >= 0 && i11 < args.ne11) {
                        if (shared_head_msk) {
                            const float mv = (float) pm_shared[i11];
                            if (isfinite(mv) && mv > -1e30f) {
                                idx_v = i11;
                                msk_v = mv;
                            }
                        } else if (per_head_msk) {
                            idx_v = i11;
                            msk_v = 0.0f;
                        } else if (i11 <= causal_lim) {
                            idx_v = i11;
                            msk_v = 0.0f;
                        }
                    }
                }
                sIdx[nxt][tiitg]  = idx_v;
                sMask[nxt][tiitg] = msk_v;
            }
            const int anyn = (simd_max(idx_v) >= 0) ? 1 : 0;
            if (tiitg == 0) {
                sh_any[nxt] = anyn;
            }
        }

        // Barrier B: sV ready for P.V, sIdx[nxt] ready, and all waves finished reading sK
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step 5: P @ sV
        if (simd_max(row_has ? 1.0f : 0.0f) > 0.0f) {
            #pragma unroll
            for (short t = 0; t < BK; ++t) {
                const ushort lane_t = (ushort) ((t & 3) * QTR + (t >> 2));
                const float  pt     = simd_shuffle(w_my, (ushort) (sub_base + lane_t));
                #pragma unroll
                for (short c = 0; c < NCV; ++c) {
                    const short ch = lch + c * SUBW;
                    const float4 vv = float4(sV[t * DV4 + ch]);
                    if (FC_per_head_mask) {
                        acc[c] = (pt > 0.0f) ? fma(pt, vv, acc[c]) : acc[c];
                    } else {
                        acc[c] = fma(pt, vv, acc[c]);
                    }
                }
            }
        }
        if (SHARED_KV) {
            // Ensure all waves finished reading sV before next tile writes sK into sKV_u4
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!valid_sw) {
        return;
    }

    float scorr = 1.0f;
    if (args.has_sinks && (args.nwg == 1 || iwg == 0)) {
        const float sk = ((device const float *) sinks)[iq2];
        const float nm = max(m, sk);
        scorr = (m > -1e30f) ? exp2((m - nm) * LOG2E) : 0.0f;
        s     = s * scorr + exp2((sk - nm) * LOG2E);
        m     = nm;
    }

    const int64_t nrows = (int64_t) args.ne1 * args.ne2 * args.ne3;
    const int64_t rid   = (int64_t) iq3 * args.ne2 * args.ne1 + iq2 + (int64_t) iq1 * args.ne1;
    device float4 * dst4    = (device float4 *) dst;
    device float2 * part_sm = (device float2 *) ((device float *) dst + (uint64_t) nrows * (uint64_t) args.nwg * DV);

    if (args.nwg == 1) {
        const float inv = (s > 0.0f ? (1.0f / s) : 0.0f) * scorr;
        #pragma unroll
        for (short c = 0; c < NCV; ++c) {
            dst4[rid * DV4 + lch + c * SUBW] = acc[c] * inv;
        }
    } else {
        #pragma unroll
        for (short c = 0; c < NCV; ++c) {
            dst4[(rid * args.nwg + iwg) * DV4 + lch + c * SUBW] = acc[c] * scorr;
        }
        if (lch == 0) {
            part_sm[rid * args.nwg + iwg] = float2(s, m);
        }
    }
}

// -----------------------------------------------------------------------------
// Split-KV reduction kernel (1 wave64 per output row, nwg in 2..128, zero LDS)
// -----------------------------------------------------------------------------
kernel void kernel_fa_prefill_sparse_reduce_w64(
        constant fa_prefill_sparse_reduce_kargs & args [[buffer(0)]],
        device const char * tmp                        [[buffer(1)]],
        device       char * dst                        [[buffer(2)]],
        uint   tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint64_t rid = tgpig;
    if ((int64_t) rid >= args.nrows) {
        return;
    }

    const int    nwg  = args.nwg;
    const int    dv   = args.dv;
    const ushort lane = tiisg;
    constexpr float LOG2E = 1.4426950408889634f;

    device const float2 * part_sm = (device const float2 *)
        ((device const float *) tmp + (uint64_t) args.nrows * (uint64_t) nwg * (uint64_t) dv);

    const float2 sm0    = (lane < (ushort) nwg) ? part_sm[rid * (uint64_t) nwg + lane] : float2(0.0f, -INFINITY);
    const bool   valid0 = (lane < (ushort) nwg) && (sm0.x > 0.0f) && isfinite(sm0.y);
    const float  m0     = valid0 ? sm0.y : -INFINITY;

    const int    lane1  = (int) lane + 64;
    const float2 sm1    = (lane1 < nwg) ? part_sm[rid * (uint64_t) nwg + (uint64_t) lane1] : float2(0.0f, -INFINITY);
    const bool   valid1 = (lane1 < nwg) && (sm1.x > 0.0f) && isfinite(sm1.y);
    const float  m1     = valid1 ? sm1.y : -INFINITY;

    const float m_max = simd_max(max(m0, m1));
    const float ms0   = (valid0 && isfinite(m_max)) ? exp2((sm0.y - m_max) * LOG2E) : 0.0f;
    const float ms1   = (valid1 && isfinite(m_max)) ? exp2((sm1.y - m_max) * LOG2E) : 0.0f;
    const float denom = simd_sum(sm0.x * ms0 + sm1.x * ms1);
    const float inv   = denom > 0.0f ? (1.0f / denom) : 0.0f;
    const float w_lo  = ms0 * inv;
    const float w_hi  = ms1 * inv;

    device const float4 * po4 = (device const float4 *) ((device const float *) tmp + rid * (uint64_t) nwg * (uint64_t) dv);
    device       float4 * d4  = (device       float4 *) ((device       float *) dst + rid * (uint64_t) dv);

    const int n0 = min(nwg, 64);
    float4 acc = float4(0.0f);
    for (int sp = 0; sp < n0; ++sp) {
        const float w = simd_shuffle(w_lo, (ushort) sp);
        if (w > 0.0f) {
            acc = fma(w, po4[sp * 64 + lane], acc);
        }
    }
    for (int sp = 64; sp < nwg; ++sp) {
        const float w = simd_shuffle(w_hi, (ushort) (sp - 64));
        if (w > 0.0f) {
            acc = fma(w, po4[sp * 64 + lane], acc);
        }
    }
    d4[lane] = acc;
}

// -----------------------------------------------------------------------------
// Diagnostic skeleton: pure global K+V gather ceiling (no LDS, no Q.K/softmax/P.V)
// Preserves live dependency to global dst to prevent compiler DCE.
// -----------------------------------------------------------------------------
kernel void kernel_fa_prefill_sparse_skel_load_dk256(
        constant fa_prefill_sparse_kargs & args [[buffer(0)]],
        device const char * k                   [[buffer(2)]],
        device const char * v                   [[buffer(3)]],
        device const char * topk_idx            [[buffer(6)]],
        device       char * dst                 [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int iq1 = (int) tgpig.x;
    if (iq1 >= args.ne01) {
        return;
    }
    const int iq3  = (int) tgpig.z / args.nwg;
    const int iwg  = (args.nwg == 1) ? 0 : ((int) tgpig.z % args.nwg);
    const int ikv2 = (int) tgpig.y;
    const int ikv3 = iq3 / args.n_kv_batch_div;

    device const char * kp = k + (uint64_t) ikv2 * args.nb12 + (uint64_t) ikv3 * args.nb13;
    device const char * vp = v + (uint64_t) ikv2 * args.nb22 + (uint64_t) ikv3 * args.nb23;
    device const int32_t * pidx = (device const int32_t *)
        (topk_idx + (uint64_t) iq1 * args.nbk1 + (uint64_t) iq3 * args.nbk2);

    const short row_grp = (short) (tiitg >> 5); // 0..3 (128 threads = 4 rows/step)
    const short u4_col  = (short) (tiitg & 31); // 0..31

    const int chunk = (args.n_top_k + args.nwg - 1) / args.nwg;
    const int j_beg = iwg * chunk;
    const int j_end = min(j_beg + chunk, args.n_top_k);

    uint4 sum_k = uint4(0);
    uint4 sum_v = uint4(0);
    for (int j = j_beg + row_grp; j < j_end; j += 4) {
        const int i11 = pidx[j];
        if (i11 >= 0 && i11 < args.ne11) {
            sum_k ^= ((device const uint4 *) (kp + (uint64_t) i11 * args.nb11))[u4_col];
            sum_v ^= ((device const uint4 *) (vp + (uint64_t) i11 * args.nb21))[u4_col];
        }
    }

    uint xor_all = (sum_k.x ^ sum_k.y ^ sum_k.z ^ sum_k.w) ^ (sum_v.x ^ sum_v.y ^ sum_v.z ^ sum_v.w);
    // Reduce across all 64 lanes per wave and both waves so no thread's loads can be DCE'd.
    #pragma unroll
    for (ushort o = 1; o < 64; o <<= 1) {
        xor_all ^= simd_shuffle_xor(xor_all, o);
    }
    threadgroup uint sh_xor[2];
    if (tiisg == 0) {
        sh_xor[sgitg] = xor_all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        ((device uint *) dst)[iq1 * args.nwg + iwg] = sh_xor[0] ^ sh_xor[1];
    }
}

// Explicit template instantiations
typedef decltype(kernel_fa_prefill_sparse_1w_dk256<8, true, true>)        fa_sp_1w_t;
typedef decltype(kernel_fa_prefill_sparse_mw_dk256<4, 16, 32, true, false>) fa_sp_mw_t;

template [[host_name("kernel_fa_sp_1w_q4_k8_f32")]]     kernel fa_sp_1w_t kernel_fa_prefill_sparse_1w_dk256< 8, true,  true>;
template [[host_name("kernel_fa_sp_1w_q4_k8_f16")]]     kernel fa_sp_1w_t kernel_fa_prefill_sparse_1w_dk256< 8, false, true>;
template [[host_name("kernel_fa_sp_1w_q4_k16_f32")]]    kernel fa_sp_1w_t kernel_fa_prefill_sparse_1w_dk256<16, true,  false>;
template [[host_name("kernel_fa_sp_1w_q4_k16_f16")]]    kernel fa_sp_1w_t kernel_fa_prefill_sparse_1w_dk256<16, false, false>;

template [[host_name("kernel_fa_sp_2w_q4_k8_f32")]]     kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256< 4,  8, 32, true,  false>;
template [[host_name("kernel_fa_sp_2w_q4_k8_f16")]]     kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256< 4,  8, 32, false, false>;
template [[host_name("kernel_fa_sp_2w_q4_k16_f32")]]    kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256< 4, 16, 32, true,  false>;
template [[host_name("kernel_fa_sp_2w_q4_k16_f16")]]    kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256< 4, 16, 32, false, false>;
template [[host_name("kernel_fa_sp_2w_q4_k16_sh_f32")]] kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256< 4, 16, 32, true,  true>;
template [[host_name("kernel_fa_sp_2w_q4_k16_sh_f16")]] kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256< 4, 16, 32, false, true>;
template [[host_name("kernel_fa_sp_4w_q16_k16_f32")]]   kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256<16, 16, 16, true,  false>;
template [[host_name("kernel_fa_sp_4w_q16_k16_f16")]]   kernel fa_sp_mw_t kernel_fa_prefill_sparse_mw_dk256<16, 16, 16, false, false>;
