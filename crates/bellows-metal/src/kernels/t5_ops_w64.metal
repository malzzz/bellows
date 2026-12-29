// Hand-tuned strict-FP32 AMD Radeon Pro Vega II (gfx906, Metal wave64) training kernels (T5c):
// 1. Fused Causal Self-Attention forward & zero-atomic deterministic backward (d_head = 16, 32, 64)
//    operating directly on contiguous [B, T, D] tensors (zero transpose copies, zero [B, H, T, T] buffers).
//    Uses hardware FP32 V_EXP_F32 (fast::exp2 on scaled score differences) and LPR=1/2/4 lane-per-row
//    tiling to minimize redundant transcendentals and shuffles while keeping th_max >= 512 on gfx906.
// 2. Deterministic 2-stage coalesced column-sum linear bias gradient (float4 vectorized + scalar fallback).
// 3. Deterministic zero-atomic wave-uniform embedding backward (float4 vectorized + scalar fallback, i32/i64).

#include <metal_stdlib>
using namespace metal;

constant float BELLOWS_LOG2E = 1.44269504088896340736f;

struct CausalAttnParams {
    uint B;
    uint T;
    uint H;
    uint DH;
    float scale;
};

struct BiasGradParams {
    uint M;
    uint N;
    uint split_m;
};

struct EmbeddingBwdParams {
    uint M;
    uint V;
    uint D;
};

// ============================================================================
// 1. Strict-FP32 Wave64 Fused Causal Self-Attention (DH = 16, 32, 64)
//    BQ = 64 rows per threadgroup, TG_THREADS = 64 * LPR (64, 128, or 256).
//    Zero LDS bank conflicts (stride = DH + 4), zero atomics, exact causality.
// ============================================================================

template <uint DH, uint LPR>
static inline void causal_attn_fwd_impl(
    constant CausalAttnParams &p,
    device const float *Q,
    device const float *K,
    device const float *V,
    device float *O,
    device float *LSE,
    threadgroup float (*Ks)[DH + 4],
    threadgroup float (*Vs)[DH + 4],
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr uint TG_THREADS = 64 * LPR;
    constexpr uint VEC = DH / (4 * LPR);
    constexpr uint F4_PER_ROW = DH / 4;
    constexpr uint BQ = 64;
    constexpr uint BK = 32;

    uint q_block = tgpig.x;
    uint h = tgpig.y;
    uint b = tgpig.z;
    uint D = p.H * DH;
    ulong b_base = (ulong)b * (ulong)p.T * (ulong)D + (ulong)h * DH;

    uint lane = uint(tiitg) & 63;
    uint sub_lane = lane & (LPR - 1);
    uint row_in_wave = lane / LPR;
    uint q_local = uint(sgitg) * (64 / LPR) + row_in_wave;
    uint q_idx = q_block * BQ + q_local;
    bool q_valid = (q_idx < p.T);

    float4 q_reg[VEC];
    float4 o_reg[VEC];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < VEC; ++v) {
        uint col = v * (LPR * 4) + sub_lane * 4;
        if (q_valid) {
            q_reg[v] = *(device const float4 *)(Q + b_base + (ulong)q_idx * D + col);
        } else {
            q_reg[v] = float4(0.0f);
        }
        o_reg[v] = float4(0.0f);
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    uint k_limit = min(p.T, (q_block + 1) * BQ);
    uint total_f4 = BK * F4_PER_ROW;

    for (uint k0 = 0; k0 < k_limit; k0 += BK) {
        for (uint idx = uint(tiitg); idx < total_f4; idx += TG_THREADS) {
            uint kr = idx / F4_PER_ROW;
            uint kc = (idx % F4_PER_ROW) * 4;
            uint gk = k0 + kr;
            if (gk < p.T) {
                *(threadgroup float4 *)(&Ks[kr][kc]) =
                    *(device const float4 *)(K + b_base + (ulong)gk * D + kc);
                *(threadgroup float4 *)(&Vs[kr][kc]) =
                    *(device const float4 *)(V + b_base + (ulong)gk * D + kc);
            } else {
                *(threadgroup float4 *)(&Ks[kr][kc]) = float4(0.0f);
                *(threadgroup float4 *)(&Vs[kr][kc]) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_tile_end = min(BK, k_limit - k0);
        // Process 4 keys per rescale step to keep live VGPRs low (th_max >= 512)
        // while amortizing online-softmax rescaling.
        // Keep scores and m_i in natural-log space so LSE = m_i + log(l_i) has zero
        // log2->ln->log2 round-trip drift in backward even for extreme logit magnitudes.
        for (uint j0 = 0; j0 < k_tile_end; j0 += 4) {
            uint j_cnt = min(4u, k_tile_end - j0);
            float scores[4];
            float m_blk = -INFINITY;

            for (uint u = 0; u < j_cnt; ++u) {
                uint j = j0 + u;
                uint gk = k0 + j;
                float partial = 0.0f;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < VEC; ++v) {
                    uint col = v * (LPR * 4) + sub_lane * 4;
                    float4 kv = *(threadgroup const float4 *)(&Ks[j][col]);
                    partial += dot(q_reg[v], kv);
                }
                if (LPR >= 2) {
                    partial += simd_shuffle_xor(partial, 1);
                }
                if (LPR >= 4) {
                    partial += simd_shuffle_xor(partial, 2);
                }
                float s = (q_valid && gk <= q_idx) ? (partial * p.scale) : -INFINITY;
                scores[u] = s;
                m_blk = max(m_blk, s);
            }

            if (m_blk > -INFINITY) {
                float m_new = max(m_i, m_blk);
                float alpha_arg = (m_i == -INFINITY) ? -120.0f : ((m_i - m_new) * BELLOWS_LOG2E);
                float alpha = (m_i == -INFINITY) ? 0.0f : fast::exp2(alpha_arg);
                l_i *= alpha;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < VEC; ++v) {
                    o_reg[v] *= alpha;
                }
                for (uint u = 0; u < j_cnt; ++u) {
                    uint j = j0 + u;
                    uint gk = k0 + j;
                    bool active = (q_valid && gk <= q_idx);
                    float arg = active ? ((scores[u] - m_new) * BELLOWS_LOG2E) : -120.0f;
                    float pv = active ? fast::exp2(arg) : 0.0f;
                    l_i += pv;
                    #pragma clang loop unroll(full)
                    for (uint v = 0; v < VEC; ++v) {
                        uint col = v * (LPR * 4) + sub_lane * 4;
                        float4 vv = *(threadgroup const float4 *)(&Vs[j][col]);
                        o_reg[v] = fma(float4(pv), vv, o_reg[v]);
                    }
                }
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        float inv_l = 1.0f / l_i;
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * (LPR * 4) + sub_lane * 4;
            *(device float4 *)(O + b_base + (ulong)q_idx * D + col) = o_reg[v] * inv_l;
        }
        if (sub_lane == 0) {
            // Exact natural-log LSE (m_i is already in natural-log space).
            LSE[((ulong)b * p.H + h) * p.T + q_idx] = m_i + log(l_i);
        }
    }
}

// DH=16: LPR=1 (TG=64, 0 shuffles, 4x fewer V_EXP_F32)
kernel void causal_attn_fwd_d16_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device float *O [[buffer(4)]],
    device float *LSE [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][20];
    threadgroup float Vs[32][20];
    causal_attn_fwd_impl<16, 1>(p, Q, K, V, O, LSE, Ks, Vs, tgpig, tiitg, sgitg);
}

// DH=32: LPR=1 (TG=64, 0 shuffles, 4x fewer V_EXP_F32)
kernel void causal_attn_fwd_d32_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device float *O [[buffer(4)]],
    device float *LSE [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][36];
    threadgroup float Vs[32][36];
    causal_attn_fwd_impl<32, 1>(p, Q, K, V, O, LSE, Ks, Vs, tgpig, tiitg, sgitg);
}

// DH=64: LPR=4 (TG=256, keeps VGPRs well within th_max >= 512)
kernel void causal_attn_fwd_d64_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device float *O [[buffer(4)]],
    device float *LSE [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][68];
    threadgroup float Vs[32][68];
    causal_attn_fwd_impl<64, 4>(p, Q, K, V, O, LSE, Ks, Vs, tgpig, tiitg, sgitg);
}

// Precompute D[b, h, q] = sum_d O[b, q, h, d] * dO[b, q, h, d]
template <uint DH>
static inline void causal_attn_bwd_prep_impl(
    constant CausalAttnParams &p,
    device const float *O,
    device const float *dO,
    device float *D_out,
    uint3 tgpig,
    ushort tiitg
) {
    constexpr uint VEC = DH / 16;
    uint lane = uint(tiitg) & 63;
    uint sub_lane = lane & 3;
    uint row_in_wave = lane >> 2;
    uint q_idx = tgpig.x * 16 + row_in_wave;
    uint h = tgpig.y;
    uint b = tgpig.z;
    bool q_valid = (q_idx < p.T);
    uint D = p.H * DH;
    ulong off = ((ulong)b * p.T + q_idx) * D + (ulong)h * DH;
    float partial = 0.0f;
    if (q_valid) {
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * 16 + sub_lane * 4;
            float4 ov = *(device const float4 *)(O + off + col);
            float4 dov = *(device const float4 *)(dO + off + col);
            partial += dot(ov, dov);
        }
    }
    partial += simd_shuffle_xor(partial, 1);
    partial += simd_shuffle_xor(partial, 2);
    if (q_valid && sub_lane == 0) {
        D_out[((ulong)b * p.H + h) * p.T + q_idx] = partial;
    }
}

kernel void causal_attn_bwd_prep_d16_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *O [[buffer(1)]],
    device const float *dO [[buffer(2)]],
    device float *D_out [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]]
) {
    causal_attn_bwd_prep_impl<16>(p, O, dO, D_out, tgpig, tiitg);
}

kernel void causal_attn_bwd_prep_d32_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *O [[buffer(1)]],
    device const float *dO [[buffer(2)]],
    device float *D_out [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]]
) {
    causal_attn_bwd_prep_impl<32>(p, O, dO, D_out, tgpig, tiitg);
}

kernel void causal_attn_bwd_prep_d64_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *O [[buffer(1)]],
    device const float *dO [[buffer(2)]],
    device float *D_out [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]]
) {
    causal_attn_bwd_prep_impl<64>(p, O, dO, D_out, tgpig, tiitg);
}

// Backward Pass 1: dK and dV (zero atomics, 100% deterministic FP32).
template <uint DH, uint LPR>
static inline void causal_attn_bwd_dkv_impl(
    constant CausalAttnParams &p,
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *dO,
    device const float *LSE,
    device const float *D_buf,
    device float *dK,
    device float *dV,
    threadgroup float (*Qs)[DH + 4],
    threadgroup float (*dOs)[DH + 4],
    threadgroup float *LSEs,
    threadgroup float *Ds,
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr uint TG_THREADS = 64 * LPR;
    constexpr uint VEC = DH / (4 * LPR);
    constexpr uint F4_PER_ROW = DH / 4;
    constexpr uint BK = 64;
    constexpr uint BQ = 32;

    uint k_block = tgpig.x;
    uint h = tgpig.y;
    uint b = tgpig.z;
    uint D = p.H * DH;
    ulong b_base = (ulong)b * (ulong)p.T * (ulong)D + (ulong)h * DH;
    ulong lse_base = ((ulong)b * p.H + h) * p.T;

    uint lane = uint(tiitg) & 63;
    uint sub_lane = lane & (LPR - 1);
    uint row_in_wave = lane / LPR;
    uint k_local = uint(sgitg) * (64 / LPR) + row_in_wave;
    uint k_idx = k_block * BK + k_local;
    bool k_valid = (k_idx < p.T);

    float4 k_reg[VEC];
    float4 v_reg[VEC];
    float4 dk_reg[VEC];
    float4 dv_reg[VEC];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < VEC; ++v) {
        uint col = v * (LPR * 4) + sub_lane * 4;
        if (k_valid) {
            k_reg[v] = *(device const float4 *)(K + b_base + (ulong)k_idx * D + col);
            v_reg[v] = *(device const float4 *)(V + b_base + (ulong)k_idx * D + col);
        } else {
            k_reg[v] = float4(0.0f);
            v_reg[v] = float4(0.0f);
        }
        dk_reg[v] = float4(0.0f);
        dv_reg[v] = float4(0.0f);
    }

    uint q_start = k_block * BK;
    uint total_f4 = BQ * F4_PER_ROW;

    for (uint q0 = q_start; q0 < p.T; q0 += BQ) {
        for (uint idx = uint(tiitg); idx < total_f4; idx += TG_THREADS) {
            uint qr = idx / F4_PER_ROW;
            uint qc = (idx % F4_PER_ROW) * 4;
            uint gq = q0 + qr;
            if (gq < p.T) {
                *(threadgroup float4 *)(&Qs[qr][qc]) =
                    *(device const float4 *)(Q + b_base + (ulong)gq * D + qc);
                *(threadgroup float4 *)(&dOs[qr][qc]) =
                    *(device const float4 *)(dO + b_base + (ulong)gq * D + qc);
            } else {
                *(threadgroup float4 *)(&Qs[qr][qc]) = float4(0.0f);
                *(threadgroup float4 *)(&dOs[qr][qc]) = float4(0.0f);
            }
        }
        if (uint(tiitg) < BQ) {
            uint gq = q0 + uint(tiitg);
            if (gq < p.T) {
                LSEs[tiitg] = LSE[lse_base + gq];
                Ds[tiitg] = D_buf[lse_base + gq];
            } else {
                LSEs[tiitg] = 0.0f;
                Ds[tiitg] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint q_tile_end = min(BQ, p.T - q0);
        for (uint j = 0; j < q_tile_end; ++j) {
            uint gq = q0 + j;
            float s_part = 0.0f;
            float dp_part = 0.0f;
            #pragma clang loop unroll(full)
            for (uint v = 0; v < VEC; ++v) {
                uint col = v * (LPR * 4) + sub_lane * 4;
                float4 qv = *(threadgroup const float4 *)(&Qs[j][col]);
                float4 dov = *(threadgroup const float4 *)(&dOs[j][col]);
                s_part += dot(qv, k_reg[v]);
                dp_part += dot(dov, v_reg[v]);
            }
            if (LPR >= 2) {
                s_part += simd_shuffle_xor(s_part, 1);
                dp_part += simd_shuffle_xor(dp_part, 1);
            }
            if (LPR >= 4) {
                s_part += simd_shuffle_xor(s_part, 2);
                dp_part += simd_shuffle_xor(dp_part, 2);
            }

            bool active = (k_valid && gq >= k_idx);
            float s_ln = s_part * p.scale;
            float arg = active ? ((s_ln - LSEs[j]) * BELLOWS_LOG2E) : -120.0f;
            float pv = active ? fast::exp2(arg) : 0.0f;
            float ds = active ? (pv * (dp_part - Ds[j]) * p.scale) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint v = 0; v < VEC; ++v) {
                uint col = v * (LPR * 4) + sub_lane * 4;
                float4 qv = *(threadgroup const float4 *)(&Qs[j][col]);
                float4 dov = *(threadgroup const float4 *)(&dOs[j][col]);
                dv_reg[v] = fma(float4(pv), dov, dv_reg[v]);
                dk_reg[v] = fma(float4(ds), qv, dk_reg[v]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (k_valid) {
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * (LPR * 4) + sub_lane * 4;
            *(device float4 *)(dK + b_base + (ulong)k_idx * D + col) = dk_reg[v];
            *(device float4 *)(dV + b_base + (ulong)k_idx * D + col) = dv_reg[v];
        }
    }
}

// DH=16: LPR=1 (TG=64)
kernel void causal_attn_bwd_dkv_d16_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device const float *dO [[buffer(4)]],
    device const float *LSE [[buffer(5)]],
    device const float *D_buf [[buffer(6)]],
    device float *dK [[buffer(7)]],
    device float *dV [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Qs[32][20];
    threadgroup float dOs[32][20];
    threadgroup float LSEs[32];
    threadgroup float Ds[32];
    causal_attn_bwd_dkv_impl<16, 1>(p, Q, K, V, dO, LSE, D_buf, dK, dV, Qs, dOs, LSEs, Ds, tgpig, tiitg, sgitg);
}

// DH=32: LPR=2 (TG=128)
kernel void causal_attn_bwd_dkv_d32_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device const float *dO [[buffer(4)]],
    device const float *LSE [[buffer(5)]],
    device const float *D_buf [[buffer(6)]],
    device float *dK [[buffer(7)]],
    device float *dV [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Qs[32][36];
    threadgroup float dOs[32][36];
    threadgroup float LSEs[32];
    threadgroup float Ds[32];
    causal_attn_bwd_dkv_impl<32, 2>(p, Q, K, V, dO, LSE, D_buf, dK, dV, Qs, dOs, LSEs, Ds, tgpig, tiitg, sgitg);
}

// DH=64: LPR=4 (TG=256)
kernel void causal_attn_bwd_dkv_d64_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device const float *dO [[buffer(4)]],
    device const float *LSE [[buffer(5)]],
    device const float *D_buf [[buffer(6)]],
    device float *dK [[buffer(7)]],
    device float *dV [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Qs[32][68];
    threadgroup float dOs[32][68];
    threadgroup float LSEs[32];
    threadgroup float Ds[32];
    causal_attn_bwd_dkv_impl<64, 4>(p, Q, K, V, dO, LSE, D_buf, dK, dV, Qs, dOs, LSEs, Ds, tgpig, tiitg, sgitg);
}

// Backward Pass 2: dQ (zero atomics, 100% deterministic FP32).
template <uint DH, uint LPR>
static inline void causal_attn_bwd_dq_impl(
    constant CausalAttnParams &p,
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *dO,
    device const float *LSE,
    device const float *D_buf,
    device float *dQ,
    threadgroup float (*Ks)[DH + 4],
    threadgroup float (*Vs)[DH + 4],
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    constexpr uint TG_THREADS = 64 * LPR;
    constexpr uint VEC = DH / (4 * LPR);
    constexpr uint F4_PER_ROW = DH / 4;
    constexpr uint BQ = 64;
    constexpr uint BK = 32;

    uint q_block = tgpig.x;
    uint h = tgpig.y;
    uint b = tgpig.z;
    uint D = p.H * DH;
    ulong b_base = (ulong)b * (ulong)p.T * (ulong)D + (ulong)h * DH;
    ulong lse_base = ((ulong)b * p.H + h) * p.T;

    uint lane = uint(tiitg) & 63;
    uint sub_lane = lane & (LPR - 1);
    uint row_in_wave = lane / LPR;
    uint q_local = uint(sgitg) * (64 / LPR) + row_in_wave;
    uint q_idx = q_block * BQ + q_local;
    bool q_valid = (q_idx < p.T);

    float4 q_reg[VEC];
    float4 do_reg[VEC];
    float4 dq_reg[VEC];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < VEC; ++v) {
        uint col = v * (LPR * 4) + sub_lane * 4;
        if (q_valid) {
            q_reg[v] = *(device const float4 *)(Q + b_base + (ulong)q_idx * D + col);
            do_reg[v] = *(device const float4 *)(dO + b_base + (ulong)q_idx * D + col);
        } else {
            q_reg[v] = float4(0.0f);
            do_reg[v] = float4(0.0f);
        }
        dq_reg[v] = float4(0.0f);
    }
    float lse_i = q_valid ? LSE[lse_base + q_idx] : 0.0f;
    float d_i = q_valid ? D_buf[lse_base + q_idx] : 0.0f;

    uint k_limit = min(p.T, (q_block + 1) * BQ);
    uint total_f4 = BK * F4_PER_ROW;

    for (uint k0 = 0; k0 < k_limit; k0 += BK) {
        for (uint idx = uint(tiitg); idx < total_f4; idx += TG_THREADS) {
            uint kr = idx / F4_PER_ROW;
            uint kc = (idx % F4_PER_ROW) * 4;
            uint gk = k0 + kr;
            if (gk < p.T) {
                *(threadgroup float4 *)(&Ks[kr][kc]) =
                    *(device const float4 *)(K + b_base + (ulong)gk * D + kc);
                *(threadgroup float4 *)(&Vs[kr][kc]) =
                    *(device const float4 *)(V + b_base + (ulong)gk * D + kc);
            } else {
                *(threadgroup float4 *)(&Ks[kr][kc]) = float4(0.0f);
                *(threadgroup float4 *)(&Vs[kr][kc]) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_tile_end = min(BK, k_limit - k0);
        for (uint j = 0; j < k_tile_end; ++j) {
            uint gk = k0 + j;
            float s_part = 0.0f;
            float dp_part = 0.0f;
            #pragma clang loop unroll(full)
            for (uint v = 0; v < VEC; ++v) {
                uint col = v * (LPR * 4) + sub_lane * 4;
                float4 kv = *(threadgroup const float4 *)(&Ks[j][col]);
                float4 vv = *(threadgroup const float4 *)(&Vs[j][col]);
                s_part += dot(q_reg[v], kv);
                dp_part += dot(do_reg[v], vv);
            }
            if (LPR >= 2) {
                s_part += simd_shuffle_xor(s_part, 1);
                dp_part += simd_shuffle_xor(dp_part, 1);
            }
            if (LPR >= 4) {
                s_part += simd_shuffle_xor(s_part, 2);
                dp_part += simd_shuffle_xor(dp_part, 2);
            }

            bool active = (q_valid && gk <= q_idx);
            float s_ln = s_part * p.scale;
            float arg = active ? ((s_ln - lse_i) * BELLOWS_LOG2E) : -120.0f;
            float pv = active ? fast::exp2(arg) : 0.0f;
            float ds = active ? (pv * (dp_part - d_i) * p.scale) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint v = 0; v < VEC; ++v) {
                uint col = v * (LPR * 4) + sub_lane * 4;
                float4 kv = *(threadgroup const float4 *)(&Ks[j][col]);
                dq_reg[v] = fma(float4(ds), kv, dq_reg[v]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * (LPR * 4) + sub_lane * 4;
            *(device float4 *)(dQ + b_base + (ulong)q_idx * D + col) = dq_reg[v];
        }
    }
}

// DH=16: LPR=1 (TG=64)
kernel void causal_attn_bwd_dq_d16_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device const float *dO [[buffer(4)]],
    device const float *LSE [[buffer(5)]],
    device const float *D_buf [[buffer(6)]],
    device float *dQ [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][20];
    threadgroup float Vs[32][20];
    causal_attn_bwd_dq_impl<16, 1>(p, Q, K, V, dO, LSE, D_buf, dQ, Ks, Vs, tgpig, tiitg, sgitg);
}

// DH=32: LPR=2 (TG=128)
kernel void causal_attn_bwd_dq_d32_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device const float *dO [[buffer(4)]],
    device const float *LSE [[buffer(5)]],
    device const float *D_buf [[buffer(6)]],
    device float *dQ [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][36];
    threadgroup float Vs[32][36];
    causal_attn_bwd_dq_impl<32, 2>(p, Q, K, V, dO, LSE, D_buf, dQ, Ks, Vs, tgpig, tiitg, sgitg);
}

// DH=64: LPR=4 (TG=256)
kernel void causal_attn_bwd_dq_d64_w64_f32(
    constant CausalAttnParams &p [[buffer(0)]],
    device const float *Q [[buffer(1)]],
    device const float *K [[buffer(2)]],
    device const float *V [[buffer(3)]],
    device const float *dO [[buffer(4)]],
    device const float *LSE [[buffer(5)]],
    device const float *D_buf [[buffer(6)]],
    device float *dQ [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][68];
    threadgroup float Vs[32][68];
    causal_attn_bwd_dq_impl<64, 4>(p, Q, K, V, dO, LSE, D_buf, dQ, Ks, Vs, tgpig, tiitg, sgitg);
}

// ============================================================================
// 2. Strict-FP32 Deterministic 2-Stage Column-Sum Bias Gradient (dB[N] = sum_r G[r, c])
//    - float4 vectorized fast path (N % 4 == 0, 16B aligned): 256 cols/TG, 1024B coalesced loads
//    - scalar fallback for arbitrary odd N
// ============================================================================

kernel void bias_grad_partial_f4_w64_f32(
    constant BiasGradParams &p [[buffer(0)]],
    device const float4 *G [[buffer(1)]],
    device float4 *Out [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float4 smem[4][64];
    uint tx = tid.x;
    uint ty = tid.y;
    uint n4 = p.N >> 2;
    uint col4 = tgpig.x * 64 + tx;
    uint seg = tgpig.y;
    uint r_start = (uint)(((ulong)seg * (ulong)p.M) / (ulong)p.split_m);
    uint r_end = (uint)(((ulong)(seg + 1) * (ulong)p.M) / (ulong)p.split_m);

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    if (col4 < n4) {
        uint r = r_start + ty;
        for (; r + 4 < r_end; r += 8) {
            acc0 += G[(ulong)r * n4 + col4];
            acc1 += G[(ulong)(r + 4) * n4 + col4];
        }
        if (r < r_end) {
            acc0 += G[(ulong)r * n4 + col4];
        }
    }
    smem[ty][tx] = acc0 + acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0 && col4 < n4) {
        Out[(ulong)seg * n4 + col4] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    }
}

kernel void bias_grad_finalize_f4_w64_f32(
    constant BiasGradParams &p [[buffer(0)]],
    device const float4 *Partial [[buffer(1)]],
    device float4 *Out [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint n4 = p.N >> 2;
    uint col4 = tgpig.x * 64 + tid.x;
    if (col4 >= n4) {
        return;
    }
    float4 acc = float4(0.0f);
    for (uint s = 0; s < p.split_m; ++s) {
        acc += Partial[(ulong)s * n4 + col4];
    }
    Out[col4] = acc;
}

kernel void bias_grad_partial_w64_f32(
    constant BiasGradParams &p [[buffer(0)]],
    device const float *G [[buffer(1)]],
    device float *Out [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    threadgroup float smem[4][64];
    uint tx = tid.x;
    uint ty = tid.y;
    uint col = tgpig.x * 64 + tx;
    uint seg = tgpig.y;
    uint r_start = (uint)(((ulong)seg * (ulong)p.M) / (ulong)p.split_m);
    uint r_end = (uint)(((ulong)(seg + 1) * (ulong)p.M) / (ulong)p.split_m);

    float acc = 0.0f;
    if (col < p.N) {
        for (uint r = r_start + ty; r < r_end; r += 4) {
            acc += G[(ulong)r * p.N + col];
        }
    }
    smem[ty][tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0 && col < p.N) {
        float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
        Out[(ulong)seg * p.N + col] = sum;
    }
}

kernel void bias_grad_finalize_w64_f32(
    constant BiasGradParams &p [[buffer(0)]],
    device const float *Partial [[buffer(1)]],
    device float *Out [[buffer(2)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    uint col = tgpig.x * 64 + tid.x;
    if (col >= p.N) {
        return;
    }
    float acc = 0.0f;
    for (uint s = 0; s < p.split_m; ++s) {
        acc += Partial[(ulong)s * p.N + col];
    }
    Out[col] = acc;
}

// ============================================================================
// 3. Strict-FP32 Deterministic Zero-Atomic Embedding Backward (i32 & i64 indices)
//    - float4 vectorized fast path (D % 4 == 0, 16B aligned): 256 cols/TG -> 4x fewer index scans
//    - scalar fallback for arbitrary odd D
// ============================================================================

template <typename IdxT>
static inline void embedding_bwd_f4_impl(
    constant EmbeddingBwdParams &p,
    device const IdxT *indices,
    device const float4 *G,
    device float4 *dW,
    threadgroup int *s_idx,
    threadgroup float4 (*smem)[64],
    uint3 tgpig,
    uint3 tid
) {
    uint tx = tid.x;
    uint ty = tid.y;
    uint tiitg = ty * 64 + tx;
    uint d4 = p.D >> 2;
    uint col4 = tgpig.x * 64 + tx;
    int target_v = (int)tgpig.y;
    bool col_valid = (col4 < d4);

    float4 acc = float4(0.0f);
    for (uint r0 = 0; r0 < p.M; r0 += 256) {
        uint gr = r0 + tiitg;
        int idx_val = -1;
        if (gr < p.M) {
            IdxT raw = indices[gr];
            if (raw >= (IdxT)0 && (ulong)raw < (ulong)p.V) {
                idx_val = (int)raw;
            }
        }
        s_idx[tiitg] = idx_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint j_start = ty * 64;
        uint chunk = (r0 < p.M) ? min(256u, p.M - r0) : 0u;
        uint j_end = min(j_start + 64, chunk);
        for (uint j = j_start; j < j_end; ++j) {
            if (s_idx[j] == target_v) {
                if (col_valid) {
                    acc += G[(ulong)(r0 + j) * d4 + col4];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    smem[ty][tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0 && col_valid) {
        dW[(ulong)tgpig.y * d4 + col4] =
            smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    }
}

kernel void embedding_bwd_i32_f4_w64_f32(
    constant EmbeddingBwdParams &p [[buffer(0)]],
    device const int *indices [[buffer(1)]],
    device const float4 *G [[buffer(2)]],
    device float4 *dW [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    threadgroup int s_idx[256];
    threadgroup float4 smem[4][64];
    embedding_bwd_f4_impl<int>(p, indices, G, dW, s_idx, smem, tgpig, tid);
}

kernel void embedding_bwd_i64_f4_w64_f32(
    constant EmbeddingBwdParams &p [[buffer(0)]],
    device const long *indices [[buffer(1)]],
    device const float4 *G [[buffer(2)]],
    device float4 *dW [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    threadgroup int s_idx[256];
    threadgroup float4 smem[4][64];
    embedding_bwd_f4_impl<long>(p, indices, G, dW, s_idx, smem, tgpig, tid);
}

template <typename IdxT>
static inline void embedding_bwd_impl(
    constant EmbeddingBwdParams &p,
    device const IdxT *indices,
    device const float *G,
    device float *dW,
    threadgroup int *s_idx,
    threadgroup float (*smem)[64],
    uint3 tgpig,
    uint3 tid
) {
    uint tx = tid.x;
    uint ty = tid.y;
    uint tiitg = ty * 64 + tx;
    uint col = tgpig.x * 64 + tx;
    int target_v = (int)tgpig.y;
    bool col_valid = (col < p.D);

    float acc = 0.0f;
    for (uint r0 = 0; r0 < p.M; r0 += 256) {
        uint gr = r0 + tiitg;
        int idx_val = -1;
        if (gr < p.M) {
            IdxT raw = indices[gr];
            if (raw >= (IdxT)0 && (ulong)raw < (ulong)p.V) {
                idx_val = (int)raw;
            }
        }
        s_idx[tiitg] = idx_val;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint j_start = ty * 64;
        uint j_end = min(j_start + 64, (r0 < p.M) ? min(256u, p.M - r0) : 0u);
        for (uint j = j_start; j < j_end; ++j) {
            if (s_idx[j] == target_v) {
                if (col_valid) {
                    acc += G[(ulong)(r0 + j) * p.D + col];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    smem[ty][tx] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ty == 0 && col_valid) {
        dW[(ulong)tgpig.y * p.D + col] =
            smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx];
    }
}

kernel void embedding_bwd_i32_w64_f32(
    constant EmbeddingBwdParams &p [[buffer(0)]],
    device const int *indices [[buffer(1)]],
    device const float *G [[buffer(2)]],
    device float *dW [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    threadgroup int s_idx[256];
    threadgroup float smem[4][64];
    embedding_bwd_impl<int>(p, indices, G, dW, s_idx, smem, tgpig, tid);
}

kernel void embedding_bwd_i64_w64_f32(
    constant EmbeddingBwdParams &p [[buffer(0)]],
    device const long *indices [[buffer(1)]],
    device const float *G [[buffer(2)]],
    device float *dW [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 tid [[thread_position_in_threadgroup]]
) {
    threadgroup int s_idx[256];
    threadgroup float smem[4][64];
    embedding_bwd_impl<long>(p, indices, G, dW, s_idx, smem, tgpig, tid);
}
