// BELLOWS_LI_NK: 64
// BELLOWS_LI_NB: 64
// BELLOWS_LI_NT: 256
// Candidate 02 (Ralph Iter 2): Pure packed half2 V_PK_FMA_F16 with pairwise-cancelled flush
// (flush every 2 half2 = 4 elems using half2 p = fma(q1, k1, q0*k0); acc += float(p.x) + float(p.y)),
// ZERO extra ah[4][4] register array -> preserves th_max=768, exact 32 KiB XOR LDS, and causal tile skip!
#include <metal_stdlib>
using namespace metal;

#define FOR_UNROLL _Pragma("clang loop unroll(full)") for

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

    const short NH = FC_lightning_indexer_amd_nh;
    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x * NK;
    const int i_b_0    = tgpig.y * NB;
    const short tk     = tiitg & 15;
    const short tb     = tiitg >> 4;

    threadgroup uint4 sk_u4[DK2 * TK];
    threadgroup uint4 sq_u4[DK2 * TB];

    bool any_active = false;
    const uint64_t m_stream_off = (uint64_t)(i_stream % args.mask_ne3) * args.nbm3;
    FOR_UNROLL (short b = 0; b < 4; ++b) {
        const int i_batch = i_b_0 + 4 * tb + b;
        if (i_batch < args.n_batch) {
            device const half * pm = (device const half *)(m + (uint64_t)i_batch * args.nbm1 + m_stream_off);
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

    threadgroup uint * sg_active = (threadgroup uint *)sk_u4;
    bool wave_any = simd_any(any_active);
    if ((tiitg & 63) == 0) {
        sg_active[sgitg] = wave_any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint any_tg = sg_active[0] | sg_active[1] | sg_active[2] | sg_active[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (any_tg == 0u) {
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

    for (short i = tiitg; i < NK * DK16; i += NT) {
        const short ik  = i >> 3;
        const short i16 = i & 7;
        half4x4 tmp;
        if (i_kv_0 + ik < args.n_kv) {
            device const half4x4 * kr = (device const half4x4 *)(k + (uint64_t)(i_kv_0 + ik) * args.nbk2 + (uint64_t)i_stream * args.nbk3);
            tmp = kr[i16];
        } else {
            tmp[0] = half4(0.0h);
            tmp[1] = half4(0.0h);
            tmp[2] = half4(0.0h);
            tmp[3] = half4(0.0h);
        }
        const short d2 = i16 * 8;
        const short col = ik >> 2;
        const short sub = ik & 3;
        ((threadgroup half2 *)(&sk_u4[(d2 + 0) * TK + (col ^ ((d2 + 0) & 15))]))[sub] = tmp[0].xy;
        ((threadgroup half2 *)(&sk_u4[(d2 + 1) * TK + (col ^ ((d2 + 1) & 15))]))[sub] = tmp[0].zw;
        ((threadgroup half2 *)(&sk_u4[(d2 + 2) * TK + (col ^ ((d2 + 2) & 15))]))[sub] = tmp[1].xy;
        ((threadgroup half2 *)(&sk_u4[(d2 + 3) * TK + (col ^ ((d2 + 3) & 15))]))[sub] = tmp[1].zw;
        ((threadgroup half2 *)(&sk_u4[(d2 + 4) * TK + (col ^ ((d2 + 4) & 15))]))[sub] = tmp[2].xy;
        ((threadgroup half2 *)(&sk_u4[(d2 + 5) * TK + (col ^ ((d2 + 5) & 15))]))[sub] = tmp[2].zw;
        ((threadgroup half2 *)(&sk_u4[(d2 + 6) * TK + (col ^ ((d2 + 6) & 15))]))[sub] = tmp[3].xy;
        ((threadgroup half2 *)(&sk_u4[(d2 + 7) * TK + (col ^ ((d2 + 7) & 15))]))[sub] = tmp[3].zw;
    }

    float score[4][4];
    FOR_UNROLL (short b = 0; b < 4; ++b) {
        FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
            score[b][kk] = 0.0f;
        }
    }

    for (short h = 0; h < NH; ++h) {
        if (h > 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (short i = tiitg; i < NB * 32; i += NT) {
            const short ib = i >> 5;
            const short i4 = i & 31;
            const int   bb = i_b_0 + ib;
            half4 v = half4(0.0h);
            if (bb < args.n_batch) {
                device const float4 * q4 = (device const float4 *)(
                    q + (uint64_t)bb * args.nbq2 + (uint64_t)i_stream * args.nbq3 + (uint64_t)h * args.nbq1
                );
                v = half4(q4[i4]);
            }
            const short d2  = 2 * i4;
            const short col = ib >> 2;
            const short sub = ib & 3;
            ((threadgroup half2 *)(&sq_u4[(d2 + 0) * TB + (col ^ ((d2 + 0) & 15))]))[sub] = v.xy;
            ((threadgroup half2 *)(&sq_u4[(d2 + 1) * TB + (col ^ ((d2 + 1) & 15))]))[sub] = v.zw;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float wv[4];
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            const int bb = i_b_0 + 4 * tb + b;
            wv[b] = (bb < args.n_batch)
                ? ((device const float *)(w + (uint64_t)bb * args.nbw1 + (uint64_t)i_stream * args.nbw3))[h]
                : 0.0f;
        }

        float acc[4][4];
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                acc[b][kk] = 0.0f;
            }
        }

        for (short d2 = 0; d2 < DK2; d2 += 2) {
            const uint4 qraw0 = sq_u4[(d2 + 0) * TB + (tb ^ ((d2 + 0) & 15))];
            const uint4 kraw0 = sk_u4[(d2 + 0) * TK + (tk ^ ((d2 + 0) & 15))];
            const uint4 qraw1 = sq_u4[(d2 + 1) * TB + (tb ^ ((d2 + 1) & 15))];
            const uint4 kraw1 = sk_u4[(d2 + 1) * TK + (tk ^ ((d2 + 1) & 15))];

            const half2 qa[4] = {
                as_type<half2>(qraw0.x), as_type<half2>(qraw0.y),
                as_type<half2>(qraw0.z), as_type<half2>(qraw0.w)
            };
            const half2 ka[4] = {
                as_type<half2>(kraw0.x), as_type<half2>(kraw0.y),
                as_type<half2>(kraw0.z), as_type<half2>(kraw0.w)
            };
            const half2 qb[4] = {
                as_type<half2>(qraw1.x), as_type<half2>(qraw1.y),
                as_type<half2>(qraw1.z), as_type<half2>(qraw1.w)
            };
            const half2 kb[4] = {
                as_type<half2>(kraw1.x), as_type<half2>(kraw1.y),
                as_type<half2>(kraw1.z), as_type<half2>(kraw1.w)
            };

            FOR_UNROLL (short b = 0; b < 4; ++b) {
                FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                    half2 p = fma(qb[b], kb[kk], qa[b] * ka[kk]);
                    acc[b][kk] += float(p.x) + float(p.y);
                }
            }
        }

        FOR_UNROLL (short b = 0; b < 4; ++b) {
            FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                score[b][kk] += max(acc[b][kk], 0.0f) * wv[b];
            }
        }
    }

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
}
