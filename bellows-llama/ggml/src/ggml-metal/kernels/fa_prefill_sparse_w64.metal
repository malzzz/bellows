#include "common.h"
#include "dequantize.h"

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

// Wave64 sparse-index-list Flash Attention for AMD gfx906 MLA (DK=576, DV=512, F16 K/V).
// NW wave64/TG (NT=64*NW, BQ=2*NW GQA heads sharing one 4.5 KiB sK LDS tile, SUBW=32, BK=4).
// When V_IS_K is true (MLA V view of first 512 dims of K), shares 4.5 KiB sK LDS with zero V
// global loads; otherwise loads V separately (8.5 KiB LDS).
// Split-KV (nwg > 1) reduces via kernel_flash_attn_ext_reduce_w64 (dv == 512 fast path).
template<bool V_IS_K, short NW>
kernel void kernel_fa_prefill_sparse_dk576_dv512_impl(
        constant ggml_metal_kargs_flash_attn_ext_prefill_sparse_w64 & args [[buffer(0)]],
        device const char * q                                              [[buffer(1)]],
        device const char * k                                              [[buffer(2)]],
        device const char * v                                              [[buffer(3)]],
        device const char * mask                                           [[buffer(4)]],
        device const char * sinks                                          [[buffer(5)]],
        device const char * topk_idx                                       [[buffer(6)]],
        device       char * dst                                            [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = 576;
    constexpr short DV    = 512;
    constexpr short DK4   = DK / 4;     // 144 half4 / float4
    constexpr short DV4   = DV / 4;     // 128 half4 / float4
    constexpr short DK8   = DK / 8;     // 72 uint4 (1152 bytes per K row)
    constexpr short DV8   = DV / 8;     // 64 uint4 (1024 bytes per V row)
    constexpr short BQ    = 2 * NW;
    constexpr short BK    = 4;
    constexpr short SUBW  = 32;
    constexpr short NCV   = DV4 / SUBW; // 4
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup uint4 sK_u4[BK * DK8];
    threadgroup uint4 sV_u4[V_IS_K ? 1 : (BK * DV8)];
    threadgroup half4 * sK = (threadgroup half4 *) sK_u4;
    threadgroup half4 * sV = (threadgroup half4 *) sV_u4;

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

    const short  iw       = (NW == 1) ? 0 : (short) sgitg;
    const short  sw       = (short) (tiisg >> 5); // 0 or 1
    const short  lch      = (short) (tiisg & 31); // 0..31
    const ushort sub_base = (ushort) (tiisg & ~31);
    const short  g        = (short) (g_base + iw * 2 + sw);
    const bool   valid_sw = (g < args.gqa);
    const int    iq2      = ikv2 * args.gqa + g;

    float4 myq[5];
    if (valid_sw) {
        device const float4 * q4 = (device const float4 *)
            (q + (uint64_t) iq1 * args.nb01 + (uint64_t) iq2 * args.nb02 + (uint64_t) iq3 * args.nb03);
        #pragma unroll
        for (short c = 0; c < 4; ++c) {
            myq[c] = q4[lch + c * SUBW];
        }
        myq[4] = (lch < 16) ? q4[128 + lch] : float4(0.0f);
    } else {
        #pragma unroll
        for (short c = 0; c < 5; ++c) {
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

    const short  qtr_id   = (short) (lch >> 3); // 0..3
    const short  qtr_off  = (short) (lch & 7);  // 0..7
    const short  t_my     = (qtr_off == 0) ? qtr_id : BK;
    const ushort tail_tr  = (ushort) ((tiisg >> 3) & 3);
    const short  tail_tc  = (short) (tiisg & 7);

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

        // Cooperative coalesced 16B K/V loads shared across all NW waves in the threadgroup.
        if (NW == 1) {
            for (short r = 0; r < BK; ++r) {
                const int i11 = simd_shuffle(idx_reg, (ushort) r);
                uint4 kv = uint4(0);
                if (i11 >= 0) {
                    kv = ((device const uint4 *) (kp + (uint64_t) i11 * args.nb11))[tiisg];
                }
                sK_u4[r * DK8 + tiisg] = kv;
            }
            const int i11_tail = simd_shuffle(idx_reg, tail_tr);
            if (tiisg < 32) {
                uint4 kvt = uint4(0);
                if (i11_tail >= 0) {
                    kvt = ((device const uint4 *) (kp + (uint64_t) i11_tail * args.nb11))[64 + tail_tc];
                }
                sK_u4[(short) tail_tr * DK8 + 64 + tail_tc] = kvt;
            }
            if (!V_IS_K) {
                for (short r = 0; r < BK; ++r) {
                    const int i11 = simd_shuffle(idx_reg, (ushort) r);
                    uint4 vv = uint4(0);
                    if (i11 >= 0) {
                        vv = ((device const uint4 *) (vp + (uint64_t) i11 * args.nb21))[tiisg];
                    }
                    sV_u4[r * DV8 + tiisg] = vv;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else if (NW == 4) {
            // 4 waves cooperatively load BK=4 rows in parallel (1 row per wave).
            const int i11_w = simd_shuffle(idx_reg, (ushort) iw);
            uint4 kv = uint4(0);
            if (i11_w >= 0) {
                kv = ((device const uint4 *) (kp + (uint64_t) i11_w * args.nb11))[tiisg];
            }
            sK_u4[iw * DK8 + tiisg] = kv;
            if (tiisg < 8) {
                uint4 kvt = uint4(0);
                if (i11_w >= 0) {
                    kvt = ((device const uint4 *) (kp + (uint64_t) i11_w * args.nb11))[64 + tiisg];
                }
                sK_u4[iw * DK8 + 64 + tiisg] = kvt;
            }
            if (!V_IS_K) {
                uint4 vv = uint4(0);
                if (i11_w >= 0) {
                    vv = ((device const uint4 *) (vp + (uint64_t) i11_w * args.nb21))[tiisg];
                }
                sV_u4[iw * DV8 + tiisg] = vv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // NW == 8: waves 0..3 load K dims 0..511; waves 4..7 load K RoPE tails 512..575 (+ V if !V_IS_K).
            const short r_w  = iw & 3;
            const short hi_w = iw >> 2;
            const int i11_w  = simd_shuffle(idx_reg, (ushort) r_w);
            if (hi_w == 0) {
                uint4 kv = uint4(0);
                if (i11_w >= 0) {
                    kv = ((device const uint4 *) (kp + (uint64_t) i11_w * args.nb11))[tiisg];
                }
                sK_u4[r_w * DK8 + tiisg] = kv;
            } else {
                if (tiisg < 8) {
                    uint4 kvt = uint4(0);
                    if (i11_w >= 0) {
                        kvt = ((device const uint4 *) (kp + (uint64_t) i11_w * args.nb11))[64 + tiisg];
                    }
                    sK_u4[r_w * DK8 + 64 + tiisg] = kvt;
                }
                if (!V_IS_K) {
                    uint4 vv = uint4(0);
                    if (i11_w >= 0) {
                        vv = ((device const uint4 *) (vp + (uint64_t) i11_w * args.nb21))[tiisg];
                    }
                    sV_u4[r_w * DV8 + tiisg] = vv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Score all BK=4 keys and butterfly reduce-scatter across SUBW=32 lanes
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        #pragma unroll
        for (short c = 0; c < 4; ++c) {
            const short  ch = lch + c * SUBW;
            const float4 qv = myq[c];
            p0 += dot(qv, float4(sK[0 * DK4 + ch]));
            p1 += dot(qv, float4(sK[1 * DK4 + ch]));
            p2 += dot(qv, float4(sK[2 * DK4 + ch]));
            p3 += dot(qv, float4(sK[3 * DK4 + ch]));
        }
        if (lch < 16) {
            const short  ch = 128 + lch;
            const float4 qv = myq[4];
            p0 += dot(qv, float4(sK[0 * DK4 + ch]));
            p1 += dot(qv, float4(sK[1 * DK4 + ch]));
            p2 += dot(qv, float4(sK[2 * DK4 + ch]));
            p3 += dot(qv, float4(sK[3 * DK4 + ch]));
        }

        const bool  b_hi = (lch & 16) != 0;
        float d0 = (b_hi ? p2 : p0) + simd_shuffle_xor(b_hi ? p0 : p2, (ushort) 16);
        float d1 = (b_hi ? p3 : p1) + simd_shuffle_xor(b_hi ? p1 : p3, (ushort) 16);
        const bool  b_lo = (lch & 8) != 0;
        d0 = (b_lo ? d1 : d0) + simd_shuffle_xor(b_lo ? d0 : d1, (ushort) 8);
        d0 += simd_shuffle_xor(d0, (ushort) 4);
        d0 += simd_shuffle_xor(d0, (ushort) 2);
        d0 += simd_shuffle_xor(d0, (ushort) 1);

        const float  sc_my     = (qtr_off == 0) ? (d0 * args.scale) : -INFINITY;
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
        m_pg = max(m_pg, simd_shuffle_xor(m_pg, (ushort) 8));
        m_pg = max(m_pg, simd_shuffle_xor(m_pg, (ushort) 16));
        m_pg = simd_shuffle(m_pg, sub_base);

        const bool  row_has = valid_sw && (m_pg > -1e30f);
        const float nm      = row_has ? max(m, m_pg) : m;
        const float corr    = (row_has && m > -1e30f) ? exp2((m - nm) * LOG2E) : (row_has ? 0.0f : 1.0f);
        const float w_my    = (row_has && pp > -1e30f) ? exp2((pp - nm) * LOG2E) : 0.0f;

        float psum = w_my;
        psum += simd_shuffle_xor(psum, (ushort) 8);
        psum += simd_shuffle_xor(psum, (ushort) 16);
        psum  = simd_shuffle(psum, sub_base);

        if (row_has) {
            s = s * corr + psum;
            m = nm;
            #pragma unroll
            for (short c = 0; c < NCV; ++c) {
                acc[c] *= corr;
            }
        }

        if (V_IS_K) {
            // Prevent LLVM GVN from keeping all 16 Q.K half4 loads from sK live in VGPRs across softmax
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (simd_max(row_has ? 1.0f : 0.0f) > 0.0f) {
            for (short t = 0; t < BK; ++t) {
                const float pt = simd_shuffle(w_my, (ushort) (sub_base + (t << 3)));
                #pragma unroll
                for (short c = 0; c < NCV; ++c) {
                    const short  ch = lch + c * SUBW;
                    const float4 vv = V_IS_K ? float4(sK[t * DK4 + ch]) : float4(sV[t * DV4 + ch]);
                    if (FC_fa_sp_per_head_mask) {
                        acc[c] = (pt > 0.0f) ? fma(pt, vv, acc[c]) : acc[c];
                    } else {
                        acc[c] = fma(pt, vv, acc[c]);
                    }
                }
            }
        }

        if (NW > 1) {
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

typedef decltype(kernel_fa_prefill_sparse_dk576_dv512_impl<true, 1>) kernel_fa_prefill_sparse_dk576_dv512_t;
template [[host_name("kernel_fa_prefill_sparse_dk576_dv512_vk_1w_q2_k4_f32")]]  kernel kernel_fa_prefill_sparse_dk576_dv512_t kernel_fa_prefill_sparse_dk576_dv512_impl<true,  1>;
template [[host_name("kernel_fa_prefill_sparse_dk576_dv512_1w_q2_k4_f32")]]     kernel kernel_fa_prefill_sparse_dk576_dv512_t kernel_fa_prefill_sparse_dk576_dv512_impl<false, 1>;
template [[host_name("kernel_fa_prefill_sparse_dk576_dv512_vk_4w_q8_k4_f32")]]  kernel kernel_fa_prefill_sparse_dk576_dv512_t kernel_fa_prefill_sparse_dk576_dv512_impl<true,  4>;
template [[host_name("kernel_fa_prefill_sparse_dk576_dv512_4w_q8_k4_f32")]]     kernel kernel_fa_prefill_sparse_dk576_dv512_t kernel_fa_prefill_sparse_dk576_dv512_impl<false, 4>;
template [[host_name("kernel_fa_prefill_sparse_dk576_dv512_vk_8w_q16_k4_f32")]] kernel kernel_fa_prefill_sparse_dk576_dv512_t kernel_fa_prefill_sparse_dk576_dv512_impl<true,  8>;
template [[host_name("kernel_fa_prefill_sparse_dk576_dv512_8w_q16_k4_f32")]]    kernel kernel_fa_prefill_sparse_dk576_dv512_t kernel_fa_prefill_sparse_dk576_dv512_impl<false, 8>;

inline void fa_sp_unpack_turbo4_u32(uint32_t qword, float norm, thread float4 & f0, thread float4 & f1) {
    f0 = float4(
        turbo_centroids_4bit[(qword >>  0) & 0xfu],
        turbo_centroids_4bit[(qword >>  4) & 0xfu],
        turbo_centroids_4bit[(qword >>  8) & 0xfu],
        turbo_centroids_4bit[(qword >> 12) & 0xfu]) * norm;
    f1 = float4(
        turbo_centroids_4bit[(qword >> 16) & 0xfu],
        turbo_centroids_4bit[(qword >> 20) & 0xfu],
        turbo_centroids_4bit[(qword >> 24) & 0xfu],
        turbo_centroids_4bit[(qword >> 28) & 0xfu]) * norm;
}

inline void fa_sp_load_turbo4_640_wave(
        device const char * base_ptr, uint64_t row_stride, int i11,
        threadgroup float4 * dst_row, ushort tiisg) {
    const short b = (short) (tiisg >> 4); // 0..3
    const short w = (short) (tiisg & 15); // 0..15
    if (i11 >= 0) {
        device const block_turbo4_0 * brow = (device const block_turbo4_0 *) (base_ptr + (uint64_t) i11 * row_stride);
        const float    norm_b = (float) brow[b].norm;
        const uint32_t qw     = ((device const uint32_t *) brow[b].qs)[w];
        float4 f0, f1;
        fa_sp_unpack_turbo4_u32(qw, norm_b, f0, f1);
        dst_row[b * 32 + 2 * w + 0] = f0;
        dst_row[b * 32 + 2 * w + 1] = f1;
        if (tiisg < 16) {
            const float    norm_4 = (float) brow[4].norm;
            const uint32_t qw4    = ((device const uint32_t *) brow[4].qs)[tiisg];
            float4 g0, g1;
            fa_sp_unpack_turbo4_u32(qw4, norm_4, g0, g1);
            dst_row[128 + 2 * tiisg + 0] = g0;
            dst_row[128 + 2 * tiisg + 1] = g1;
        }
    } else {
        dst_row[b * 32 + 2 * w + 0] = float4(0.0f);
        dst_row[b * 32 + 2 * w + 1] = float4(0.0f);
        if (tiisg < 16) {
            dst_row[128 + 2 * tiisg + 0] = float4(0.0f);
            dst_row[128 + 2 * tiisg + 1] = float4(0.0f);
        }
    }
}

// Wave64 sparse-index-list Flash Attention for AMD gfx906 (DK=256, DV=256, TURBO4_0 K/V).
// 1 wave64/TG (NT=64, BQ=4, SUBW=16, BK=8), 16 KiB LDS (float4 exact dequant in rotated domain).
kernel void kernel_fa_prefill_sparse_dk256_dv256_turbo4_1w_q4_k8_f32(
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
    constexpr short BQ     = 4;
    constexpr short BK     = 8;
    constexpr short SUBW   = 16;
    constexpr short QTR    = SUBW / 4;   // 4
    constexpr short NCK    = DK4 / SUBW; // 4
    constexpr short NCV    = DV4 / SUBW; // 4
    constexpr short STEPS  = BK / 2;     // 4 (64 lanes load 2 rows of 2 turbo4 blocks per step)
    constexpr float LOG2E  = 1.4426950408889634f;

    threadgroup float4 sK[BK * DK4];
    threadgroup float4 sV[BK * DV4];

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
    const short lane32    = (short) (tiisg & 31); // 0..31
    const short tb        = (short) (lane32 >> 4); // 0 or 1
    const short tw        = (short) (lane32 & 15); // 0..15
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

        #pragma unroll
        for (short u = 0; u < STEPS; ++u) {
            const short r   = (short) (2 * u + half_wave);
            const int   i11 = simd_shuffle(idx_reg, (ushort) r);
            float4 k0 = float4(0.0f), k1 = float4(0.0f);
            if (i11 >= 0) {
                device const block_turbo4_0 * brow = (device const block_turbo4_0 *) (kp + (uint64_t) i11 * args.nb11);
                const float    norm_b = (float) brow[tb].norm;
                const uint32_t qw     = ((device const uint32_t *) brow[tb].qs)[tw];
                fa_sp_unpack_turbo4_u32(qw, norm_b, k0, k1);
            }
            sK[r * DK4 + tb * 32 + 2 * tw + 0] = k0;
            sK[r * DK4 + tb * 32 + 2 * tw + 1] = k1;
        }

        // Overlap V global loads in registers while computing Q.K + softmax
        uint32_t vq_reg[STEPS];
        float    vn_reg[STEPS];
        #pragma unroll
        for (short u = 0; u < STEPS; ++u) {
            const short r   = (short) (2 * u + half_wave);
            const int   i11 = simd_shuffle(idx_reg, (ushort) r);
            if (i11 >= 0) {
                device const block_turbo4_0 * brow = (device const block_turbo4_0 *) (vp + (uint64_t) i11 * args.nb21);
                vn_reg[u] = (float) brow[tb].norm;
                vq_reg[u] = ((device const uint32_t *) brow[tb].qs)[tw];
            } else {
                vn_reg[u] = 0.0f;
                vq_reg[u] = 0u;
            }
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);

        float sc_my = -INFINITY;
        for (short t0 = 0; t0 < BK; t0 += 4) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (short c = 0; c < NCK; ++c) {
                const short  ch = lch + c * SUBW;
                const float4 qv = myq[c];
                p0 += dot(qv, sK[(t0 + 0) * DK4 + ch]);
                p1 += dot(qv, sK[(t0 + 1) * DK4 + ch]);
                p2 += dot(qv, sK[(t0 + 2) * DK4 + ch]);
                p3 += dot(qv, sK[(t0 + 3) * DK4 + ch]);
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
            float4 v0, v1;
            fa_sp_unpack_turbo4_u32(vq_reg[u], vn_reg[u], v0, v1);
            sV[r * DV4 + tb * 32 + 2 * tw + 0] = v0;
            sV[r * DV4 + tb * 32 + 2 * tw + 1] = v1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_max(row_has ? 1.0f : 0.0f) > 0.0f) {
            for (short t = 0; t < BK; ++t) {
                const ushort lane_t = (ushort) ((t & 3) * QTR + (t >> 2));
                const float  pt     = simd_shuffle(w_my, (ushort) (sub_base + lane_t));
                #pragma unroll
                for (short c = 0; c < NCV; ++c) {
                    const short  ch = lch + c * SUBW;
                    const float4 vv = sV[t * DV4 + ch];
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

// Wave64 sparse-index-list Flash Attention for AMD gfx906 Turbo4 MLA (DK=640, DV=640, TURBO4_0 K/V).
// NW wave64/TG (NT=64*NW, BQ=2*NW GQA heads sharing one 10 KiB float4 sK LDS tile, SUBW=32, BK=4).
// 640 / 4 = 160 = 5 * 32 divides evenly across SUBW=32 lanes with zero tail branching.
// When V_IS_K is true (MLA V view of K), shares sK LDS with zero V global loads (10 KiB LDS);
// otherwise loads V separately (20 KiB LDS).
template<bool V_IS_K, short NW>
kernel void kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl(
        constant ggml_metal_kargs_flash_attn_ext_prefill_sparse_w64 & args [[buffer(0)]],
        device const char * q                                              [[buffer(1)]],
        device const char * k                                              [[buffer(2)]],
        device const char * v                                              [[buffer(3)]],
        device const char * mask                                           [[buffer(4)]],
        device const char * sinks                                          [[buffer(5)]],
        device const char * topk_idx                                       [[buffer(6)]],
        device       char * dst                                            [[buffer(7)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = 640;
    constexpr short DV    = 640;
    constexpr short DK4   = DK / 4;     // 160 float4 (5 * 32)
    constexpr short DV4   = DV / 4;     // 160 float4 (5 * 32)
    constexpr short BQ    = 2 * NW;
    constexpr short BK    = 4;
    constexpr short SUBW  = 32;
    constexpr short NCK   = DK4 / SUBW; // 5
    constexpr short NCV   = DV4 / SUBW; // 5
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup float4 sK[BK * DK4];
    threadgroup float4 sV[V_IS_K ? 1 : (BK * DV4)];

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

    const short  iw       = (NW == 1) ? 0 : (short) sgitg;
    const short  sw       = (short) (tiisg >> 5); // 0 or 1
    const short  lch      = (short) (tiisg & 31); // 0..31
    const ushort sub_base = (ushort) (tiisg & ~31);
    const short  g        = (short) (g_base + iw * 2 + sw);
    const bool   valid_sw = (g < args.gqa);
    const int    iq2      = ikv2 * args.gqa + g;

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

    const short qtr_id  = (short) (lch >> 3); // 0..3
    const short qtr_off = (short) (lch & 7);  // 0..7
    const short t_my    = (qtr_off == 0) ? qtr_id : BK;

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

        if (NW == 1) {
            for (short r = 0; r < BK; ++r) {
                const int i11 = simd_shuffle(idx_reg, (ushort) r);
                fa_sp_load_turbo4_640_wave(kp, args.nb11, i11, sK + r * DK4, tiisg);
                if (!V_IS_K) {
                    fa_sp_load_turbo4_640_wave(vp, args.nb21, i11, sV + r * DV4, tiisg);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else if (NW == 4) {
            const int i11_w = simd_shuffle(idx_reg, (ushort) iw);
            fa_sp_load_turbo4_640_wave(kp, args.nb11, i11_w, sK + iw * DK4, tiisg);
            if (!V_IS_K) {
                fa_sp_load_turbo4_640_wave(vp, args.nb21, i11_w, sV + iw * DV4, tiisg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            const short r_w  = iw & 3;
            const short hi_w = iw >> 2;
            const int i11_w  = simd_shuffle(idx_reg, (ushort) r_w);
            if (hi_w == 0) {
                fa_sp_load_turbo4_640_wave(kp, args.nb11, i11_w, sK + r_w * DK4, tiisg);
            } else if (!V_IS_K) {
                fa_sp_load_turbo4_640_wave(vp, args.nb21, i11_w, sV + r_w * DV4, tiisg);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        #pragma unroll
        for (short c = 0; c < NCK; ++c) {
            const short  ch = lch + c * SUBW;
            const float4 qv = myq[c];
            p0 += dot(qv, sK[0 * DK4 + ch]);
            p1 += dot(qv, sK[1 * DK4 + ch]);
            p2 += dot(qv, sK[2 * DK4 + ch]);
            p3 += dot(qv, sK[3 * DK4 + ch]);
        }

        const bool  b_hi = (lch & 16) != 0;
        float d0 = (b_hi ? p2 : p0) + simd_shuffle_xor(b_hi ? p0 : p2, (ushort) 16);
        float d1 = (b_hi ? p3 : p1) + simd_shuffle_xor(b_hi ? p1 : p3, (ushort) 16);
        const bool  b_lo = (lch & 8) != 0;
        d0 = (b_lo ? d1 : d0) + simd_shuffle_xor(b_lo ? d0 : d1, (ushort) 8);
        d0 += simd_shuffle_xor(d0, (ushort) 4);
        d0 += simd_shuffle_xor(d0, (ushort) 2);
        d0 += simd_shuffle_xor(d0, (ushort) 1);

        const float  sc_my     = (qtr_off == 0) ? (d0 * args.scale) : -INFINITY;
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
        m_pg = max(m_pg, simd_shuffle_xor(m_pg, (ushort) 8));
        m_pg = max(m_pg, simd_shuffle_xor(m_pg, (ushort) 16));
        m_pg = simd_shuffle(m_pg, sub_base);

        const bool  row_has = valid_sw && (m_pg > -1e30f);
        const float nm      = row_has ? max(m, m_pg) : m;
        const float corr    = (row_has && m > -1e30f) ? exp2((m - nm) * LOG2E) : (row_has ? 0.0f : 1.0f);
        const float w_my    = (row_has && pp > -1e30f) ? exp2((pp - nm) * LOG2E) : 0.0f;

        float psum = w_my;
        psum += simd_shuffle_xor(psum, (ushort) 8);
        psum += simd_shuffle_xor(psum, (ushort) 16);
        psum  = simd_shuffle(psum, sub_base);

        if (row_has) {
            s = s * corr + psum;
            m = nm;
            #pragma unroll
            for (short c = 0; c < NCV; ++c) {
                acc[c] *= corr;
            }
        }

        if (V_IS_K) {
            // Prevent LLVM GVN from keeping Q.K sK loads live in VGPRs across softmax
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (simd_max(row_has ? 1.0f : 0.0f) > 0.0f) {
            #pragma clang loop unroll(disable)
            for (short t = 0; t < BK; ++t) {
                const float pt = simd_shuffle(w_my, (ushort) (sub_base + (t << 3)));
                #pragma unroll
                for (short c = 0; c < NCV; ++c) {
                    const short  ch = lch + c * SUBW;
                    const float4 vv = V_IS_K ? sK[t * DK4 + ch] : sV[t * DV4 + ch];
                    if (FC_fa_sp_per_head_mask) {
                        acc[c] = (pt > 0.0f) ? fma(pt, vv, acc[c]) : acc[c];
                    } else {
                        acc[c] = fma(pt, vv, acc[c]);
                    }
                }
            }
        }

        if (NW > 1) {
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

typedef decltype(kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl<true, 1>) kernel_fa_prefill_sparse_dk640_dv640_turbo4_t;
template [[host_name("kernel_fa_prefill_sparse_dk640_dv640_turbo4_vk_1w_q2_k4_f32")]]  kernel kernel_fa_prefill_sparse_dk640_dv640_turbo4_t kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl<true,  1>;
template [[host_name("kernel_fa_prefill_sparse_dk640_dv640_turbo4_1w_q2_k4_f32")]]     kernel kernel_fa_prefill_sparse_dk640_dv640_turbo4_t kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl<false, 1>;
template [[host_name("kernel_fa_prefill_sparse_dk640_dv640_turbo4_vk_4w_q8_k4_f32")]]  kernel kernel_fa_prefill_sparse_dk640_dv640_turbo4_t kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl<true,  4>;
template [[host_name("kernel_fa_prefill_sparse_dk640_dv640_turbo4_4w_q8_k4_f32")]]     kernel kernel_fa_prefill_sparse_dk640_dv640_turbo4_t kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl<false, 4>;
template [[host_name("kernel_fa_prefill_sparse_dk640_dv640_turbo4_vk_8w_q16_k4_f32")]] kernel kernel_fa_prefill_sparse_dk640_dv640_turbo4_t kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl<true,  8>;
template [[host_name("kernel_fa_prefill_sparse_dk640_dv640_turbo4_8w_q16_k4_f32")]]    kernel kernel_fa_prefill_sparse_dk640_dv640_turbo4_t kernel_fa_prefill_sparse_dk640_dv640_turbo4_impl<false, 8>;
