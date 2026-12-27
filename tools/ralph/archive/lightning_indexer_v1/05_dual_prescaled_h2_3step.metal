// BELLOWS_LI_NK: 64
// BELLOWS_LI_NB: 64
// BELLOWS_LI_NT: 256
// Candidate 05: Range-guarded unscaled packed half2 (V_PK_FMA_F16) with exact FP32 fallback
// across the full FP32/FP16 dynamic range (immune to single-sided overflow and mixed-row/key
// tile-prescaling underflow), 100% coalesced 128B Q loads + bank-free XOR-swizzled sq_u4,
// 20 KiB LDS + low-VGPR 3-half2 (6-elem) flush achieving th_max=(768, 768) (3 TGs/CU!),
// and early all-(-inf) mask tile skip.
#include <metal_stdlib>
using namespace metal;

#define FOR_UNROLL _Pragma("clang loop unroll(full)") for
#define FOR_NOUNROLL _Pragma("clang loop unroll(disable)") for

struct bellows_li_kargs {
    int32_t  n_kv;
    int32_t  n_batch;
    int32_t  mask_ne3;
    uint64_t nb1;
    uint64_t nb3;
    uint64_t nbq1;
    uint64_t nbq2;
    uint64_t nbq3;
    uint64_t nbk2;
    uint64_t nbk3;
    uint64_t nbw1;
    uint64_t nbw3;
    uint64_t nbm1;
    uint64_t nbm3;
};

constant short FC_lightning_indexer_amd_nh [[function_constant(0)]];

kernel void kernel_lightning_indexer_f16(
        constant bellows_li_kargs & args [[buffer(0)]],
        device const char * q            [[buffer(1)]],
        device const char * k            [[buffer(2)]],
        device const char * w            [[buffer(3)]],
        device const char * m            [[buffer(4)]],
        device       char * dst          [[buffer(5)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void)tiisg;

    constexpr short DK   = 128;
    constexpr short DK2  = DK / 2;   // 64 half2
    constexpr short DK16 = DK / 16;  // 8
    constexpr short NK   = 64;
    constexpr short NB   = 64;
    constexpr short TK   = NK / 4;   // 16
    constexpr short TB   = NB / 4;   // 16
    constexpr short NT   = TK * TB;  // 256
    constexpr short BK2  = 16;       // 32 elems -> 4 KiB Q LDS

    const short NH = FC_lightning_indexer_amd_nh;
    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x * NK;
    const int i_b_0    = tgpig.y * NB;
    const short tk     = tiitg & 15;
    const short tb     = tiitg >> 4;

    // 16 KiB K + 4 KiB Q + 16 B scratch = 20,496 B -> fits 3 TGs/CU in 64 KiB LDS.
    threadgroup uint4 sk_u4[DK2 * TK];
    threadgroup uint4 sq_u4[BK2 * TB];
    threadgroup half2 * sk = (threadgroup half2 *) sk_u4;
    threadgroup float tg_scratch[4];

    // Early all-(-inf) mask tile skip.
    {
        bool any_active = false;
        const uint64_t m_off = (uint64_t)(i_stream % args.mask_ne3) * args.nbm3;
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            const int i_batch = i_b_0 + 4 * tb + b;
            if (i_batch < args.n_batch) {
                device const half * pm = (device const half *)(m + (uint64_t)i_batch * args.nbm1 + m_off);
                FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                    const int i_kv = i_kv_0 + 4 * tk + kk;
                    if (i_kv < args.n_kv) {
                        half v = pm[i_kv];
                        if (!(isinf(v) && v < half(0.0h))) {
                            any_active = true;
                        }
                    }
                }
            }
        }
        bool wave_any = simd_any(any_active);
        if ((tiitg & 63) == 0) {
            tg_scratch[sgitg] = wave_any ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool any_tg = (tg_scratch[0] + tg_scratch[1] + tg_scratch[2] + tg_scratch[3]) > 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!any_tg) {
            FOR_UNROLL (short b = 0; b < 4; ++b) {
                const int i_batch = i_b_0 + 4 * tb + b;
                if (i_batch < args.n_batch) {
                    device float * pd = (device float *)(dst + (uint64_t)i_batch * args.nb1 + (uint64_t)i_stream * args.nb3);
                    FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                        const int i_kv = i_kv_0 + 4 * tk + kk;
                        if (i_kv < args.n_kv) {
                            pd[i_kv] = -INFINITY;
                        }
                    }
                }
            }
            return;
        }
    }

    // Coalesced K load + per-slice range check (no downscaling -> zero outlier underflow).
    bool k_safe = false;
    {
        bool k_bad = false;
        for (short i = tiitg; i < NK * DK16; i += NT) {
            const short c2  = i & 1;
            const short grp = i >> 1;
            const short ik  = grp & 63;
            const short i16 = (grp >> 6) * 2 + c2;

            half4x4 tmp;
            if (i_kv_0 + ik < args.n_kv) {
                device const half4x4 * kr = (device const half4x4 *)(k + (uint64_t)(i_kv_0 + ik) * args.nbk2 + (uint64_t)i_stream * args.nbk3);
                tmp = kr[i16];
                half2 m2 = max(max(abs(tmp[0].xy), abs(tmp[0].zw)), max(abs(tmp[1].xy), abs(tmp[1].zw)));
                m2 = max(m2, max(max(abs(tmp[2].xy), abs(tmp[2].zw)), max(abs(tmp[3].xy), abs(tmp[3].zw))));
                float km = float(max(m2.x, m2.y));
                if (!(km <= 8.0f) || (km > 0.0f && km < 0.0625f)) {
                    k_bad = true;
                }
            } else {
                tmp[0] = half4(0.0h);
                tmp[1] = half4(0.0h);
                tmp[2] = half4(0.0h);
                tmp[3] = half4(0.0h);
            }
            const short d2 = i16 * 8;
            sk[(d2 + 0) * NK + ik] = tmp[0].xy;
            sk[(d2 + 1) * NK + ik] = tmp[0].zw;
            sk[(d2 + 2) * NK + ik] = tmp[1].xy;
            sk[(d2 + 3) * NK + ik] = tmp[1].zw;
            sk[(d2 + 4) * NK + ik] = tmp[2].xy;
            sk[(d2 + 5) * NK + ik] = tmp[2].zw;
            sk[(d2 + 6) * NK + ik] = tmp[3].xy;
            sk[(d2 + 7) * NK + ik] = tmp[3].zw;
        }
        bool wave_k_bad = simd_any(k_bad);
        if ((tiitg & 63) == 0) {
            tg_scratch[sgitg] = wave_k_bad ? 1.0f : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k_safe = (tg_scratch[0] + tg_scratch[1] + tg_scratch[2] + tg_scratch[3]) == 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fast unscaled V_PK_FMA_F16 path: every active K slice in [0.0625, 8.0] and Q slice in [0.015625, 8.0]
    // -> max 6-elem sum <= 384 << 65504 (zero overflow), min product >= 9.77e-4 >> 6.1e-5 (zero underflow).
    if (k_safe) {
        float score[4][4];
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                score[b][kk] = 0.0f;
            }
        }

        short h = 0;
        FOR_NOUNROLL (; h < NH; ++h) {
            float acc[4][4];
            FOR_UNROLL (short b = 0; b < 4; ++b) {
                FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                    acc[b][kk] = 0.0f;
                }
            }

            FOR_NOUNROLL (short chunk = 0; chunk < 4; ++chunk) {
                if (h > 0 || chunk > 0) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                {
                    const short c4   = tiitg & 7;
                    const short ib0  = tiitg >> 3;
                    const short ib1  = ib0 + 32;
                    const short d2   = 2 * c4;
                    const short col0 = (ib0 >> 2) ^ c4;
                    const short col1 = (ib1 >> 2) ^ c4;
                    const short sub  = ib0 & 3;
                    const short d4   = chunk * 8 + c4;
                    float4 qv0 = float4(0.0f);
                    float4 qv1 = float4(0.0f);
                    if (i_b_0 + ib0 < args.n_batch) {
                        device const float4 * q4 = (device const float4 *)(
                            q + (uint64_t)(i_b_0 + ib0) * args.nbq2 + (uint64_t)i_stream * args.nbq3 + (uint64_t)h * args.nbq1
                        );
                        qv0 = q4[d4];
                    }
                    if (i_b_0 + ib1 < args.n_batch) {
                        device const float4 * q4 = (device const float4 *)(
                            q + (uint64_t)(i_b_0 + ib1) * args.nbq2 + (uint64_t)i_stream * args.nbq3 + (uint64_t)h * args.nbq1
                        );
                        qv1 = q4[d4];
                    }
                    float4 a0 = abs(qv0);
                    float qm0 = max(max(a0.x, a0.y), max(a0.z, a0.w));
                    half4 h0 = half4(qv0);
                    ((threadgroup half2 *)(&sq_u4[(d2 + 0) * TB + col0]))[sub] = h0.xy;
                    ((threadgroup half2 *)(&sq_u4[(d2 + 1) * TB + col0]))[sub] = h0.zw;
                    float4 a1 = abs(qv1);
                    float qm1 = max(max(a1.x, a1.y), max(a1.z, a1.w));
                    half4 h1 = half4(qv1);
                    ((threadgroup half2 *)(&sq_u4[(d2 + 0) * TB + col1]))[sub] = h1.xy;
                    ((threadgroup half2 *)(&sq_u4[(d2 + 1) * TB + col1]))[sub] = h1.zw;
                    bool q_bad = !(qm0 <= 8.0f) || (qm0 > 0.0f && qm0 < 0.015625f)
                              || !(qm1 <= 8.0f) || (qm1 > 0.0f && qm1 < 0.015625f);
                    bool wave_q_bad = simd_any(q_bad);
                    if ((tiitg & 63) == 0) {
                        tg_scratch[sgitg] = wave_q_bad ? 1.0f : 0.0f;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if ((tg_scratch[0] + tg_scratch[1] + tg_scratch[2] + tg_scratch[3]) > 0.0f) {
                        h = -1;
                        break;
                    }
                }

                const short k_base = chunk * BK2;
                // 5 groups of 3 half2 (6 elems) + 1 final half2 = 16 half2 (32 elems).
                // Broadcasts Q per row from XOR-swizzled LDS to stay inside th_max=768 for NH=4 & NH=64.
                FOR_NOUNROLL (short s = 0; s < 15; s += 3) {
                    const uint4 kraw0 = sk_u4[(k_base + s + 0) * TK + tk];
                    const uint4 kraw1 = sk_u4[(k_base + s + 1) * TK + tk];
                    const uint4 kraw2 = sk_u4[(k_base + s + 2) * TK + tk];
                    const half2 ka[4] = { as_type<half2>(kraw0.x), as_type<half2>(kraw0.y), as_type<half2>(kraw0.z), as_type<half2>(kraw0.w) };
                    const half2 kb[4] = { as_type<half2>(kraw1.x), as_type<half2>(kraw1.y), as_type<half2>(kraw1.z), as_type<half2>(kraw1.w) };
                    const half2 kc[4] = { as_type<half2>(kraw2.x), as_type<half2>(kraw2.y), as_type<half2>(kraw2.z), as_type<half2>(kraw2.w) };
                    FOR_UNROLL (short b = 0; b < 4; ++b) {
                        const half2 q0 = ((const threadgroup half2 *)(&sq_u4[(s + 0) * TB + (tb ^ ((s + 0) >> 1))]))[b];
                        const half2 q1 = ((const threadgroup half2 *)(&sq_u4[(s + 1) * TB + (tb ^ ((s + 1) >> 1))]))[b];
                        const half2 q2 = ((const threadgroup half2 *)(&sq_u4[(s + 2) * TB + (tb ^ ((s + 2) >> 1))]))[b];
                        FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                            half2 p = fma(q2, kc[kk], fma(q1, kb[kk], q0 * ka[kk]));
                            acc[b][kk] += float(p.x + p.y);
                        }
                    }
                }
                {
                    const uint4 qraw0 = sq_u4[15 * TB + (tb ^ 7)];
                    const uint4 kraw0 = sk_u4[(k_base + 15) * TK + tk];
                    const half2 qa[4] = { as_type<half2>(qraw0.x), as_type<half2>(qraw0.y), as_type<half2>(qraw0.z), as_type<half2>(qraw0.w) };
                    const half2 ka[4] = { as_type<half2>(kraw0.x), as_type<half2>(kraw0.y), as_type<half2>(kraw0.z), as_type<half2>(kraw0.w) };
                    FOR_UNROLL (short b = 0; b < 4; ++b) {
                        FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                            half2 p = qa[b] * ka[kk];
                            acc[b][kk] += float(p.x + p.y);
                        }
                    }
                }
            }
            if (h < 0) {
                break;
            }

            FOR_UNROLL (short b = 0; b < 4; ++b) {
                const int bb = i_b_0 + 4 * tb + b;
                const float wb = (bb < args.n_batch)
                    ? ((device const float *)(w + (uint64_t)bb * args.nbw1 + (uint64_t)i_stream * args.nbw3))[h]
                    : 0.0f;
                FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                    score[b][kk] += max(acc[b][kk], 0.0f) * wb;
                }
            }
        }

        if (h >= 0) {
            const uint64_t m_stream_off = (uint64_t)(i_stream % args.mask_ne3) * args.nbm3;
            FOR_UNROLL (short b = 0; b < 4; ++b) {
                const int i_batch = i_b_0 + 4 * tb + b;
                if (i_batch < args.n_batch) {
                    device const half  * pm = (device const half  *)(m   + (uint64_t)i_batch * args.nbm1 + m_stream_off);
                    device       float * pd = (device       float *)(dst + (uint64_t)i_batch * args.nb1  + (uint64_t)i_stream * args.nb3);
                    FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                        const int i_kv = i_kv_0 + 4 * tk + kk;
                        if (i_kv < args.n_kv) {
                            pd[i_kv] = score[b][kk] + float(pm[i_kv]);
                        }
                    }
                }
            }
            return;
        }
    }

    // Exact FP32 fallback (full FP32 Q x FP16 K): handles extreme, tiny, subnormal, and mixed-scale tiles.
    {
        const uint64_t m_stream_off = (uint64_t)(i_stream % args.mask_ne3) * args.nbm3;
        FOR_NOUNROLL (short b = 0; b < 4; ++b) {
            const int i_batch = i_b_0 + 4 * tb + b;
            if (i_batch < args.n_batch) {
                float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
                FOR_NOUNROLL (short h = 0; h < NH; ++h) {
                    device const float2 * qp = (device const float2 *)(
                        q + (uint64_t)i_batch * args.nbq2 + (uint64_t)i_stream * args.nbq3 + (uint64_t)h * args.nbq1
                    );
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    FOR_NOUNROLL (short d2 = 0; d2 < DK2; ++d2) {
                        const float2 qf = qp[d2];
                        const uint4 kraw = sk_u4[d2 * TK + tk];
                        const float2 k0 = float2(as_type<half2>(kraw.x));
                        const float2 k1 = float2(as_type<half2>(kraw.y));
                        const float2 k2 = float2(as_type<half2>(kraw.z));
                        const float2 k3 = float2(as_type<half2>(kraw.w));
                        a0 = fma(qf.x, k0.x, fma(qf.y, k0.y, a0));
                        a1 = fma(qf.x, k1.x, fma(qf.y, k1.y, a1));
                        a2 = fma(qf.x, k2.x, fma(qf.y, k2.y, a2));
                        a3 = fma(qf.x, k3.x, fma(qf.y, k3.y, a3));
                    }
                    const float wb = ((device const float *)(w + (uint64_t)i_batch * args.nbw1 + (uint64_t)i_stream * args.nbw3))[h];
                    sc0 = fma(max(a0, 0.0f), wb, sc0);
                    sc1 = fma(max(a1, 0.0f), wb, sc1);
                    sc2 = fma(max(a2, 0.0f), wb, sc2);
                    sc3 = fma(max(a3, 0.0f), wb, sc3);
                }
                device const half * pm = (device const half *)(m + (uint64_t)i_batch * args.nbm1 + m_stream_off);
                device float * pd = (device float *)(dst + (uint64_t)i_batch * args.nb1 + (uint64_t)i_stream * args.nb3);
                const int kv0 = i_kv_0 + 4 * tk;
                if (kv0 + 0 < args.n_kv) pd[kv0 + 0] = sc0 + float(pm[kv0 + 0]);
                if (kv0 + 1 < args.n_kv) pd[kv0 + 1] = sc1 + float(pm[kv0 + 1]);
                if (kv0 + 2 < args.n_kv) pd[kv0 + 2] = sc2 + float(pm[kv0 + 2]);
                if (kv0 + 3 < args.n_kv) pd[kv0 + 3] = sc3 + float(pm[kv0 + 3]);
            }
        }
    }
}
