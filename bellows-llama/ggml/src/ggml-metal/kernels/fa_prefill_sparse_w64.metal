#include "common.h"

constant bool FC_fa_sp_per_head_mask [[function_constant(FC_FLASH_ATTN_EXT_PREFILL_SPARSE + 0)]];

// Wave64 sparse-index-list Flash Attention for AMD gfx906 (DK=256, DV=256, F16 K/V).
// Consumes per-query top_k [n_top_k, ne01, 1, nek3] (int32) directly, bypassing TOP_K_MASK
// and dense full-cache mask scanning. 1 wave64/TG (NT=64, BQ=4, SUBW=16, BK=8), 8 KiB LDS,
// coalesced 16B uint4 K/V gathers with V loads overlapped across Q.K + online softmax,
// and strict FP32 Q.K/P.V accumulation. Split-KV (nwg > 1) reduces via kernel_flash_attn_ext_reduce_w64.
kernel void kernel_fa_prefill_sparse_1w_q4_k8_f32(
        constant ggml_metal_kargs_flash_attn_ext_prefill_sparse_w64 & args [[buffer(0)]],
        device const char * q                                              [[buffer(1)]],
        device const char * k                                              [[buffer(2)]],
        device const char * v                                              [[buffer(3)]],
        device const char * mask                                           [[buffer(4)]],
        device const char * sinks                                          [[buffer(5)]],
        device const char * topk_idx                                       [[buffer(6)]],
        device       char * dst                                            [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]]) {
    constexpr short DK     = 256;
    constexpr short DV     = 256;
    constexpr short DK4    = DK / 4;     // 64
    constexpr short DV4    = DV / 4;     // 64
    constexpr short DK8    = DK / 8;     // 32 uint4s per row (512 bytes)
    constexpr short BQ     = 4;
    constexpr short BK     = 8;
    constexpr short SUBW   = 16;
    constexpr short QTR    = SUBW / 4;   // 4
    constexpr short NCK    = DK4 / SUBW; // 4
    constexpr short NCV    = DV4 / SUBW; // 4
    constexpr short STEPS  = BK / 2;     // 4 (64 lanes load 2 rows of 32 uint4s per step)
    constexpr float LOG2E  = 1.4426950408889634f;

    // Separate 4 KiB sK + 4 KiB sV = 8 KiB total LDS (8 full waves/CU on gfx906).
    threadgroup uint4 sKV_u4[BK * DK8 * 2];
    threadgroup half4 * sK = (threadgroup half4 *) sKV_u4;
    threadgroup half4 * sV = (threadgroup half4 *) (sKV_u4 + BK * DK8);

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

    float4 myq[NCK];
    if (valid_sw) {
        device const float4 * q4 = (device const float4 *)
            (q + (uint64_t) iq1 * args.nb01 + (uint64_t) iq2 * args.nb02 + (uint64_t) iq3 * args.nb03);
        #pragma unroll
        for (short c = 0; c < NCK; ++c) {
            myq[c] = q4[lch + c * SUBW];
        }
    } else {
        #pragma unroll
        for (short c = 0; c < NCK; ++c) {
            myq[c] = float4(0.0f);
        }
    }

    device const char * kp = k + (uint64_t) ikv2 * args.nb12 + (uint64_t) ikv3 * args.nb13;
    device const char * vp = v + (uint64_t) ikv2 * args.nb22 + (uint64_t) ikv3 * args.nb23;

    const bool has_mask        = (args.has_mask != 0);
    const bool shared_head_msk = has_mask && !FC_fa_sp_per_head_mask;
    const bool per_head_msk    = has_mask && FC_fa_sp_per_head_mask;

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
        (topk_idx + (uint64_t) iq1 * args.nbk1 + (uint64_t) (iq3 % args.nek3) * args.nbk3);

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
                    } else {
                        idx_reg  = i11;
                        mask_reg = 0.0f;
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

        // Overlap V global loads in registers while computing Q.K + softmax
        uint4 tv_reg[STEPS];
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

        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Score 4 keys per step with 4-key butterfly reduce-scatter
        float sc_my = -INFINITY;
        for (short t0 = 0; t0 < BK; t0 += 4) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (short c = 0; c < NCK; ++c) {
                const short  ch = lch + c * SUBW;
                const float4 qv = myq[c];
                p0 += dot(qv, float4(sK[(t0 + 0) * DK4 + ch]));
                p1 += dot(qv, float4(sK[(t0 + 1) * DK4 + ch]));
                p2 += dot(qv, float4(sK[(t0 + 2) * DK4 + ch]));
                p3 += dot(qv, float4(sK[(t0 + 3) * DK4 + ch]));
            }
            float d0 = p0, d1 = p1, d2 = p2, d3 = p3;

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

        #pragma unroll
        for (short u = 0; u < STEPS; ++u) {
            const short r = (short) (2 * u + half_wave);
            sKV_u4[(BK + r) * DK8 + u4_col] = tv_reg[u];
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
                    if (FC_fa_sp_per_head_mask) {
                        acc[c] = (pt > 0.0f) ? fma(pt, vv, acc[c]) : acc[c];
                    } else {
                        acc[c] = fma(pt, vv, acc[c]);
                    }
                }
            }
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
