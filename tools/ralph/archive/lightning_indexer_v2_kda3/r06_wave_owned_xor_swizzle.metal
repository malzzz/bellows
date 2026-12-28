// BELLOWS_LI_NK: 64
// BELLOWS_LI_NB: 64
// BELLOWS_LI_NT: 256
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

// Transpose four half4 rows into two packed half2 planes.
static inline void li_store_rows(
        threadgroup uint4 * base,
        const uint index,
        const half4 a,
        const half4 b,
        const half4 c,
        const half4 d) {
    const uint2 ra = as_type<uint2>(a);
    const uint2 rb = as_type<uint2>(b);
    const uint2 rc = as_type<uint2>(c);
    const uint2 rd = as_type<uint2>(d);
    base[index]      = uint4(ra.x, rb.x, rc.x, rd.x);
    base[index + 16] = uint4(ra.y, rb.y, rc.y, rd.y);
}

// Preserve the exact y-then-x FP32 FMA chain for every output.
static inline void li_accumulate_pair(
        const uint4 qr,
        const uint4 kr,
        thread float4 * acc) {
    const float2 k0 = float2(as_type<half2>(kr.x));
    const float2 k1 = float2(as_type<half2>(kr.y));
    const float2 k2 = float2(as_type<half2>(kr.z));
    const float2 k3 = float2(as_type<half2>(kr.w));
    const float4 kx = float4(k0.x, k1.x, k2.x, k3.x);
    const float4 ky = float4(k0.y, k1.y, k2.y, k3.y);

    const float2 q0 = float2(as_type<half2>(qr.x));
    const float2 q1 = float2(as_type<half2>(qr.y));
    const float2 q2 = float2(as_type<half2>(qr.z));
    const float2 q3 = float2(as_type<half2>(qr.w));

    acc[0] = fma(float4(q0.x), kx, fma(float4(q0.y), ky, acc[0]));
    acc[1] = fma(float4(q1.x), kx, fma(float4(q1.y), ky, acc[1]));
    acc[2] = fma(float4(q2.x), kx, fma(float4(q2.y), ky, acc[2]));
    acc[3] = fma(float4(q3.x), kx, fma(float4(q3.y), ky, acc[3]));
}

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
    (void)tiitg;

    constexpr int NK = 64;
    constexpr int NB = 64;
    constexpr int DK2 = 64;
    constexpr int TK = 16;
    constexpr int TB = 16;
    const short NH = FC_lightning_indexer_amd_nh;

    threadgroup uint4 sk[DK2 * TK];
    threadgroup uint4 sq[DK2 * TB];

    const int i_stream = int(tgpig.z);
    const int i_kv_0 = int(tgpig.x) * NK;
    const int i_b_0 = int(tgpig.y) * NB;

    // Uniform across the entire threadgroup, before any barrier.
    if (i_kv_0 >= args.n_kv || i_b_0 >= args.n_batch) {
        return;
    }

    const int last_kv = args.n_kv - 1;
    const int last_batch = args.n_batch - 1;

    // Wave s produces logical row groups 2*s, 2*s+1, 2*s+8 and 2*s+9.
    // Its four 16-lane consumer regions own precisely those groups.
    // Each region covers every key group once. The plane-wise XOR is
    // bijective, so distinct waves never access the same query location.
    const uint wave_base = uint(sgitg) << 1;
    const uint wave_lane = uint(tiisg);
    const int tk = int(wave_lane & 15u);
    const int tb = int(wave_base | ((wave_lane >> 4) & 1u) |
                       ((wave_lane & 32u) >> 2));

    // Each 32-lane producer covers all 32 dimension vectors of a row.
    // Each eight-lane region spans all eight uint4 bank groups.
    // Four consecutive half2 planes share one XOR permutation.
    const uint producer = wave_base | (wave_lane >> 5);
    const uint lane = wave_lane & 31u;
    const uint i4 = (lane & 16u) | ((lane & 7u) << 1) | ((lane >> 3) & 1u);
    const uint lds_index = (i4 << 5) | (producer ^ (lane & 7u));
    const int row_offset = int(producer) * 4;

    device const char * ks = k + uint64_t(i_stream) * args.nbk3;
    device const char * qs = q + uint64_t(i_stream) * args.nbq3;
    device const char * ws = w + uint64_t(i_stream) * args.nbw3;

    // Keys are produced cooperatively and remain immutable for all heads.
    // Inactive columns duplicate the last valid key.
    FOR_UNROLL (int p = 0; p < 2; ++p) {
        const int first = i_kv_0 + row_offset + 32 * p;
        half4 rows[4];
        FOR_UNROLL (int r = 0; r < 4; ++r) {
            const int ik = min(first + r, last_kv);
            device const half4 * kr = (device const half4 *)(ks + uint64_t(ik) * args.nbk2);
            rows[r] = kr[i4];
        }
        li_store_rows(sk, lds_index + uint(p) * 8u,
                      rows[0], rows[1], rows[2], rows[3]);
    }

    float score[4][4];
    FOR_UNROLL (short b = 0; b < 4; ++b) {
        FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
            score[b][kk] = 0.0f;
        }
    }

    #pragma clang loop unroll(disable)
    for (short h = 0; h < NH; ++h) {
        if (h > 0) {
            // Finish this wave's previous query reads before reuse.
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Only this wave consumes the four query groups it stages.
        // Clamp inactive rows while keeping all producer lanes active.
        device const char * qh = qs + uint64_t(h) * args.nbq1;
        FOR_UNROLL (int p = 0; p < 2; ++p) {
            const int first = i_b_0 + row_offset + 32 * p;
            half4 rows[4];
            FOR_UNROLL (int r = 0; r < 4; ++r) {
                const int bb = min(first + r, last_batch);
                device const float4 * qr = (device const float4 *)(qh + uint64_t(bb) * args.nbq2);
                rows[r] = half4(qr[i4]);
            }
            li_store_rows(sq, lds_index + uint(p) * 8u,
                          rows[0], rows[1], rows[2], rows[3]);
        }

        if (h == 0) {
            // Publish all shared keys and the first head's queries.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Subsequent query producers and consumers share one wave.
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // The first four planes have an identity row permutation.
        uint q_index = uint(tb);
        uint k_index = uint(tk);
        uint4 q_first = sq[q_index];
        uint4 k_first = sk[k_index];

        float wv[4];
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            const int bb = min(i_b_0 + 4 * tb + b, last_batch);
            wv[b] = ((device const float *)(ws + uint64_t(bb) * args.nbw1))[h];
        }

        float4 acc[4];
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            acc[b] = float4(0.0f);
        }

        // For group g in [1,15], (65*g)&0x3c7 equals
        // (g << 6) | (g & 7). The four planes within each group use
        // constant uint4 offsets 0, 16, 32 and 48 from the same base.
        // Carry only the first pair of the next group across iterations.
        #pragma clang loop unroll(disable)
        for (uint step = 65u; step < 16u * 65u; step += 65u) {
            const uint4 q_second = sq[q_index + 16u];
            const uint4 k_second = sk[k_index + 16u];
            li_accumulate_pair(q_first, k_first, acc);

            const uint4 q_third = sq[q_index + 32u];
            const uint4 k_third = sk[k_index + 32u];
            li_accumulate_pair(q_second, k_second, acc);

            const uint4 q_fourth = sq[q_index + 48u];
            const uint4 k_fourth = sk[k_index + 48u];
            li_accumulate_pair(q_third, k_third, acc);

            const uint next_base = step & 0x3c7u;
            q_index = next_base ^ uint(tb);
            k_index = next_base ^ uint(tk);
            q_first = sq[q_index];
            k_first = sk[k_index];
            li_accumulate_pair(q_fourth, k_fourth, acc);
        }

        // Drain pairs 60 through 63 without reading beyond either tile.
        const uint4 q_second = sq[q_index + 16u];
        const uint4 k_second = sk[k_index + 16u];
        li_accumulate_pair(q_first, k_first, acc);

        const uint4 q_third = sq[q_index + 32u];
        const uint4 k_third = sk[k_index + 32u];
        li_accumulate_pair(q_second, k_second, acc);

        const uint4 q_fourth = sq[q_index + 48u];
        const uint4 k_fourth = sk[k_index + 48u];
        li_accumulate_pair(q_third, k_third, acc);
        li_accumulate_pair(q_fourth, k_fourth, acc);

        FOR_UNROLL (short b = 0; b < 4; ++b) {
            FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                score[b][kk] += max(acc[b][kk], 0.0f) * wv[b];
            }
        }
    }

    // Use the consumer's logical coordinates for mask reads and stores.
    FOR_UNROLL (short b = 0; b < 4; ++b) {
        const int i_batch = i_b_0 + 4 * tb + b;
        if (i_batch < args.n_batch) {
            device const half * pm = (device const half *)(m + uint64_t(i_batch) * args.nbm1 + uint64_t(i_stream % args.mask_ne3) * args.nbm3);
            device float * pd = (device float *)(dst + uint64_t(i_batch) * args.nb1 + uint64_t(i_stream) * args.nb3);
            FOR_UNROLL (short kk = 0; kk < 4; ++kk) {
                const int i_kv = i_kv_0 + 4 * tk + kk;
                if (i_kv < args.n_kv) {
                    pd[i_kv] = score[b][kk] + (float)pm[i_kv];
                }
            }
        }
    }
}
