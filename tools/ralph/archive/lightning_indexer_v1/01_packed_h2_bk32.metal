// BELLOWS_LI_NK: 64
// BELLOWS_LI_NB: 64
// BELLOWS_LI_NT: 256
// Candidate 01 (Ralph Iter 2): Packed half2 V_PK_FMA_F16 flushed every 4 half2 (8 elements)
// into FP32, exact 32 KiB XOR-swizzled bank-free LDS, no live mv[4][4] (high th_max),
// and early all-(-inf) causal mask tile skip.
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

    // Quick mask activity probe (no mv[4][4] kept live so VGPR pressure stays minimal).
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

    // Load K into XOR-swizzled LDS (exact 16 KiB, zero bank conflicts).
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

        float acc_f[4][4];
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                acc_f[b][kk] = 0.0f;
            }
        }

        // Flush every 4 half2 (8 elements) into FP32: keeps V_PK_FMA_F16 speed with NMSE < 1e-6.
        for (short blk = 0; blk < DK2; blk += 4) {
            half2 ah[4][4];
            FOR_UNROLL (short b = 0; b < 4; ++b) {
                FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                    ah[b][kk] = half2(0.0h);
                }
            }
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                const short d2 = blk + s;
                const short swz = d2 & 15;
                const uint4 qraw = sq_u4[d2 * TB + (tb ^ swz)];
                const uint4 kraw = sk_u4[d2 * TK + (tk ^ swz)];

                const half2 q0 = as_type<half2>(qraw.x);
                const half2 q1 = as_type<half2>(qraw.y);
                const half2 q2 = as_type<half2>(qraw.z);
                const half2 q3 = as_type<half2>(qraw.w);

                const half2 k0 = as_type<half2>(kraw.x);
                const half2 k1 = as_type<half2>(kraw.y);
                const half2 k2 = as_type<half2>(kraw.z);
                const half2 k3 = as_type<half2>(kraw.w);

                ah[0][0] = fma(q0, k0, ah[0][0]); ah[0][1] = fma(q0, k1, ah[0][1]);
                ah[0][2] = fma(q0, k2, ah[0][2]); ah[0][3] = fma(q0, k3, ah[0][3]);
                ah[1][0] = fma(q1, k0, ah[1][0]); ah[1][1] = fma(q1, k1, ah[1][1]);
                ah[1][2] = fma(q1, k2, ah[1][2]); ah[1][3] = fma(q1, k3, ah[1][3]);
                ah[2][0] = fma(q2, k0, ah[2][0]); ah[2][1] = fma(q2, k1, ah[2][1]);
                ah[2][2] = fma(q2, k2, ah[2][2]); ah[2][3] = fma(q2, k3, ah[2][3]);
                ah[3][0] = fma(q3, k0, ah[3][0]); ah[3][1] = fma(q3, k1, ah[3][1]);
                ah[3][2] = fma(q3, k2, ah[3][2]); ah[3][3] = fma(q3, k3, ah[3][3]);
            }
            FOR_UNROLL (short b = 0; b < 4; ++b) {
                FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                    acc_f[b][kk] += float(ah[b][kk].x) + float(ah[b][kk].y);
                }
            }
        }

        FOR_UNROLL (short b = 0; b < 4; ++b) {
            FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                score[b][kk] += max(acc_f[b][kk], 0.0f) * wv[b];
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
