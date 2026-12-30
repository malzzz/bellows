// Hand-tuned AMD Radeon Pro Vega II (gfx906, Metal wave64) mixed-precision & fused training kernels (T4).
// Compiled under MTLMathModeSafe (strict FP32 accumulation & stats throughout; th_max >= 512 on all PSOs):
// 1. FP32 <-> FP16 conversion, tiled transpose-cast, Split-K FP16->FP32 reduction, bias-add epilogues,
//    and fused QKV weight-pack / activation-split / grad-concat helpers.
// 2. Deterministic 2-stage FP16->FP32 linear bias gradient (strict FP32 accumulation).
// 3. Fused Causal Self-Attention with FP16 I/O and strict FP32 internal math (DH = 16, 32, 64).
// 4. Fused Wave64 LayerNorm (FP32->FP32 control and FP32->FP16 mixed-precision; strict FP32 stats & grads).
// 5. Fused Wave64 GELU (FP32 control and FP16-IO / strict FP32 exact erf math).

#include <metal_stdlib>
using namespace metal;

constant float T4_LOG2E = 1.44269504088896340736f;
constant float T4_INV_SQRT2 = 0.70710678118654752440f;
constant float T4_INV_SQRT_2PI = 0.39894228040143267794f;

// Accurate FP32 erf(x) (Abramowitz & Stegun 7.1.26, max error < 2.5e-7 across R)
// using hardware FP32 V_EXP_F32 (fast::exp2 on scaled exponent).
static inline float t4_erff(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    if (ax > 5.0f) {
        return sign;
    }
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = t * (0.254829592f +
                 t * (-0.284496736f +
                 t * (1.421413741f +
                 t * (-1.453152027f +
                 t * 1.061405429f))));
    float e = fast::exp2((-ax * ax) * T4_LOG2E);
    return sign * (1.0f - poly * e);
}

struct T4CountParams {
    uint count;
    uint aligned_vec;
};

struct T4Matrix2DParams {
    uint rows;
    uint cols;
};

struct T4SplitKReduceParams {
    uint M;
    uint N;
    uint split_k;
    uint aligned_vec;
};

struct T4BiasAddParams {
    uint M;
    uint N;
    uint has_bias;
    uint aligned_vec;
};

struct T4BiasGradParams {
    uint M;
    uint N;
    uint split_m;
};

struct T4QkvParams {
    uint M;
    uint D;
    uint has_bias;
    uint aligned_vec;
};

struct T4AttnParams {
    uint B;
    uint T;
    uint H;
    uint DH;
    float scale;
    uint flags;
};

template <uint LPR>
static inline float4 t4_wave_row_sum_f4(float4 v) {
    if (LPR <= 1) {
        v.x += simd_shuffle_xor(v.x, 1); v.y += simd_shuffle_xor(v.y, 1);
        v.z += simd_shuffle_xor(v.z, 1); v.w += simd_shuffle_xor(v.w, 1);
    }
    if (LPR <= 2) {
        v.x += simd_shuffle_xor(v.x, 2); v.y += simd_shuffle_xor(v.y, 2);
        v.z += simd_shuffle_xor(v.z, 2); v.w += simd_shuffle_xor(v.w, 2);
    }
    v.x += simd_shuffle_xor(v.x, 4);  v.y += simd_shuffle_xor(v.y, 4);
    v.z += simd_shuffle_xor(v.z, 4);  v.w += simd_shuffle_xor(v.w, 4);
    v.x += simd_shuffle_xor(v.x, 8);  v.y += simd_shuffle_xor(v.y, 8);
    v.z += simd_shuffle_xor(v.z, 8);  v.w += simd_shuffle_xor(v.w, 8);
    v.x += simd_shuffle_xor(v.x, 16); v.y += simd_shuffle_xor(v.y, 16);
    v.z += simd_shuffle_xor(v.z, 16); v.w += simd_shuffle_xor(v.w, 16);
    v.x += simd_shuffle_xor(v.x, 32); v.y += simd_shuffle_xor(v.y, 32);
    v.z += simd_shuffle_xor(v.z, 32); v.w += simd_shuffle_xor(v.w, 32);
    return v;
}

struct T4LnParams {
    uint M;
    uint D;
    float eps;
    uint split_m;
    uint has_beta;
};

// ============================================================================
// 1. FP32 <-> FP16 Conversion, Tiled Transpose-Cast, Split-K Reduce, Epilogues
// ============================================================================

kernel void t4_cast_f32_to_f16_w64(
    constant T4CountParams &p [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device half *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (p.aligned_vec != 0 && idx + 3 < p.count) {
        *(device half4 *)(dst + idx) = half4(*(device const float4 *)(src + idx));
    } else {
        for (uint j = 0; j < 4 && idx + j < p.count; ++j) {
            dst[idx + j] = half(src[idx + j]);
        }
    }
}

kernel void t4_cast_f16_to_f32_w64(
    constant T4CountParams &p [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (p.aligned_vec != 0 && idx + 3 < p.count) {
        *(device float4 *)(dst + idx) = float4(*(device const half4 *)(src + idx));
    } else {
        for (uint j = 0; j < 4 && idx + j < p.count; ++j) {
            dst[idx + j] = float(src[idx + j]);
        }
    }
}

// Transpose + cast [rows, cols] FP32 -> [cols, rows] FP16
kernel void t4_cast_transpose_f32_to_f16_w64(
    constant T4Matrix2DParams &p [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device half *dst [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 titg [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 32;
    threadgroup half tile[TILE][TILE + 2];

    uint x = tgpig.x * TILE + titg.x;
    uint y = tgpig.y * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (x < p.cols && (y + i) < p.rows) {
            tile[titg.y + i][titg.x] = half(src[(ulong)(y + i) * p.cols + x]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = tgpig.y * TILE + titg.x;
    uint oy = tgpig.x * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (ox < p.rows && (oy + i) < p.cols) {
            dst[(ulong)(oy + i) * p.rows + ox] = tile[titg.x][titg.y + i];
        }
    }
}

// Transpose + cast [rows, cols] FP16 -> [cols, rows] FP32
kernel void t4_transpose_f16_to_f32_w64(
    constant T4Matrix2DParams &p [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 titg [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 32;
    threadgroup half tile[TILE][TILE + 2];

    uint x = tgpig.x * TILE + titg.x;
    uint y = tgpig.y * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (x < p.cols && (y + i) < p.rows) {
            tile[titg.y + i][titg.x] = src[(ulong)(y + i) * p.cols + x];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = tgpig.y * TILE + titg.x;
    uint oy = tgpig.x * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (ox < p.rows && (oy + i) < p.cols) {
            dst[(ulong)(oy + i) * p.rows + ox] = float(tile[titg.x][titg.y + i]);
        }
    }
}

// Split-K reduction: [split_k, M, N] FP16 -> [M, N] FP32 (strict FP32 accumulation)
kernel void t4_splitk_reduce_f16_to_f32_w64(
    constant T4SplitKReduceParams &p [[buffer(0)]],
    device const half *partial [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = (ulong)p.M * p.N;
    ulong idx = (ulong)gid * 4;
    if (p.aligned_vec != 0 && (total & 3) == 0 && idx + 3 < total) {
        float4 acc = float4(0.0f);
        for (uint s = 0; s < p.split_k; ++s) {
            acc += float4(*(device const half4 *)(partial + (ulong)s * total + idx));
        }
        *(device float4 *)(dst + idx) = acc;
    } else {
        for (uint j = 0; j < 4 && idx + j < total; ++j) {
            float acc = 0.0f;
            for (uint s = 0; s < p.split_k; ++s) {
                acc += float(partial[(ulong)s * total + idx + j]);
            }
            dst[idx + j] = acc;
        }
    }
}

// Split-K reduction + transpose: [split_k, N, M] FP16 -> [M, N] FP32 (strict FP32 accumulation)
kernel void t4_splitk_reduce_transpose_f16_to_f32_w64(
    constant T4SplitKReduceParams &p [[buffer(0)]],
    device const half *partial [[buffer(1)]],
    device float *dst [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 titg [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 32;
    threadgroup float tile[TILE][TILE + 1];

    uint x = tgpig.x * TILE + titg.x;
    uint y = tgpig.y * TILE + titg.y;
    ulong slice_elems = (ulong)p.M * p.N;
    for (uint i = 0; i < TILE; i += 8) {
        if (x < p.M && (y + i) < p.N) {
            float acc = 0.0f;
            ulong off = (ulong)(y + i) * p.M + x;
            for (uint s = 0; s < p.split_k; ++s) {
                acc += float(partial[(ulong)s * slice_elems + off]);
            }
            tile[titg.y + i][titg.x] = acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = tgpig.y * TILE + titg.x;
    uint oy = tgpig.x * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (ox < p.N && (oy + i) < p.M) {
            dst[(ulong)(oy + i) * p.N + ox] = tile[titg.x][titg.y + i];
        }
    }
}

// In-place FP16 bias-add epilogue: Y[r, c] = half(float(Y[r, c]) + bias[c])
kernel void t4_add_bias_f16_inplace_w64(
    constant T4BiasAddParams &p [[buffer(0)]],
    device half *Y [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = (ulong)p.M * p.N;
    ulong idx = (ulong)gid * 4;
    if (p.aligned_vec != 0 && (p.N & 3) == 0 && idx + 3 < total) {
        uint c = (uint)(idx % p.N);
        float4 y = float4(*(device const half4 *)(Y + idx));
        float4 b = *(device const float4 *)(bias + c);
        *(device half4 *)(Y + idx) = half4(y + b);
    } else {
        for (uint j = 0; j < 4 && idx + j < total; ++j) {
            uint c = (uint)((idx + j) % p.N);
            Y[idx + j] = half(float(Y[idx + j]) + bias[c]);
        }
    }
}

// Cast FP16 -> FP32 with optional FP32 bias add: out_f32[r, c] = float(in_f16[r, c]) + (has_bias ? bias[c] : 0)
kernel void t4_cast_bias_f16_to_f32_w64(
    constant T4BiasAddParams &p [[buffer(0)]],
    device const half *src [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *dst [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = (ulong)p.M * p.N;
    ulong idx = (ulong)gid * 4;
    if (p.aligned_vec != 0 && (p.N & 3) == 0 && idx + 3 < total) {
        float4 y = float4(*(device const half4 *)(src + idx));
        if (p.has_bias != 0) {
            uint c = (uint)(idx % p.N);
            y += *(device const float4 *)(bias + c);
        }
        *(device float4 *)(dst + idx) = y;
    } else {
        for (uint j = 0; j < 4 && idx + j < total; ++j) {
            float y = float(src[idx + j]);
            if (p.has_bias != 0) {
                uint c = (uint)((idx + j) % p.N);
                y += bias[c];
            }
            dst[idx + j] = y;
        }
    }
}

// Pack & transpose (Wq, Wk, Wv) [D, D] FP32 -> W_qkv_T [3*D, D] FP16
kernel void t4_pack_qkv_weights_t_w64(
    constant T4QkvParams &p [[buffer(0)]],
    device const float *Wq [[buffer(1)]],
    device const float *Wk [[buffer(2)]],
    device const float *Wv [[buffer(3)]],
    device half *W_qkv_T [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 titg [[thread_position_in_threadgroup]]
) {
    constexpr uint TILE = 32;
    threadgroup half tile[TILE][TILE + 2];

    uint which = tgpig.z; // 0=Q, 1=K, 2=V
    device const float *src = (which == 0) ? Wq : ((which == 1) ? Wk : Wv);
    uint D = p.D;

    uint x = tgpig.x * TILE + titg.x;
    uint y = tgpig.y * TILE + titg.y;
    for (uint i = 0; i < TILE; i += 8) {
        if (x < D && (y + i) < D) {
            tile[titg.y + i][titg.x] = half(src[(ulong)(y + i) * D + x]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint ox = tgpig.y * TILE + titg.x;
    uint oy = tgpig.x * TILE + titg.y;
    ulong dst_row_base = (ulong)which * D;
    for (uint i = 0; i < TILE; i += 8) {
        if (ox < D && (oy + i) < D) {
            W_qkv_T[(dst_row_base + (oy + i)) * D + ox] = tile[titg.x][titg.y + i];
        }
    }
}

// Split QKV [M, 3*D] FP16 + optional (bq, bk, bv) FP32 -> (Q, K, V) [M, D] FP16
kernel void t4_split_qkv_bias_f16_w64(
    constant T4QkvParams &p [[buffer(0)]],
    device const half *QKV [[buffer(1)]],
    device const float *bq [[buffer(2)]],
    device const float *bk [[buffer(3)]],
    device const float *bv [[buffer(4)]],
    device half *Q [[buffer(5)]],
    device half *K [[buffer(6)]],
    device half *V [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint D = p.D;
    ulong total = (ulong)p.M * D;
    ulong idx = (ulong)gid * 4;
    if (p.aligned_vec != 0 && (D & 3) == 0 && idx + 3 < total) {
        uint row = (uint)(idx / D);
        uint col = (uint)(idx % D);
        ulong qkv_base = (ulong)row * (3 * D) + col;
        float4 qv = float4(*(device const half4 *)(QKV + qkv_base));
        float4 kv = float4(*(device const half4 *)(QKV + qkv_base + D));
        float4 vv = float4(*(device const half4 *)(QKV + qkv_base + 2 * D));
        if (p.has_bias != 0) {
            qv += *(device const float4 *)(bq + col);
            kv += *(device const float4 *)(bk + col);
            vv += *(device const float4 *)(bv + col);
        }
        *(device half4 *)(Q + idx) = half4(qv);
        *(device half4 *)(K + idx) = half4(kv);
        *(device half4 *)(V + idx) = half4(vv);
    } else {
        for (uint j = 0; j < 4 && idx + j < total; ++j) {
            ulong cur = idx + j;
            uint row = (uint)(cur / D);
            uint col = (uint)(cur % D);
            ulong qkv_base = (ulong)row * (3 * D) + col;
            float qv = float(QKV[qkv_base]);
            float kv = float(QKV[qkv_base + D]);
            float vv = float(QKV[qkv_base + 2 * D]);
            if (p.has_bias != 0) {
                qv += bq[col];
                kv += bk[col];
                vv += bv[col];
            }
            Q[cur] = half(qv);
            K[cur] = half(kv);
            V[cur] = half(vv);
        }
    }
}

// Concat (dQ, dK, dV) [M, D] FP16 -> dQKV [M, 3*D] FP16
kernel void t4_concat_dqkv_f16_w64(
    constant T4QkvParams &p [[buffer(0)]],
    device const half *dQ [[buffer(1)]],
    device const half *dK [[buffer(2)]],
    device const half *dV [[buffer(3)]],
    device half *dQKV [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint D = p.D;
    ulong total = (ulong)p.M * D;
    ulong idx = (ulong)gid * 4;
    if (p.aligned_vec != 0 && (D & 3) == 0 && idx + 3 < total) {
        uint row = (uint)(idx / D);
        uint col = (uint)(idx % D);
        ulong qkv_base = (ulong)row * (3 * D) + col;
        *(device half4 *)(dQKV + qkv_base) = *(device const half4 *)(dQ + idx);
        *(device half4 *)(dQKV + qkv_base + D) = *(device const half4 *)(dK + idx);
        *(device half4 *)(dQKV + qkv_base + 2 * D) = *(device const half4 *)(dV + idx);
    } else {
        for (uint j = 0; j < 4 && idx + j < total; ++j) {
            ulong cur = idx + j;
            uint row = (uint)(cur / D);
            uint col = (uint)(cur % D);
            ulong qkv_base = (ulong)row * (3 * D) + col;
            dQKV[qkv_base] = dQ[cur];
            dQKV[qkv_base + D] = dK[cur];
            dQKV[qkv_base + 2 * D] = dV[cur];
        }
    }
}

// ============================================================================
// 2. Deterministic 2-Stage FP16->FP32 Bias Gradient (Strict FP32 Accumulation)
// ============================================================================

kernel void t4_bias_grad_partial_f16_f4_w64(
    constant T4BiasGradParams &p [[buffer(0)]],
    device const half *G [[buffer(1)]],
    device float *partial [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 titg [[thread_position_in_threadgroup]]
) {
    uint col4 = tgpig.x * 64 + titg.x;
    uint n4 = p.N >> 2;
    uint split_id = tgpig.y;
    uint rows_per = (p.M + p.split_m - 1) / p.split_m;
    uint r_start = split_id * rows_per;
    uint r_end = min(p.M, r_start + rows_per);

    float4 acc = float4(0.0f);
    if (col4 < n4) {
        for (uint r = r_start + titg.y; r < r_end; r += 4) {
            acc += float4(*(device const half4 *)(G + (ulong)r * p.N + col4 * 4));
        }
    }

    threadgroup float4 sm[4][64];
    sm[titg.y][titg.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (titg.y == 0 && col4 < n4) {
        float4 s = (sm[0][titg.x] + sm[1][titg.x]) + (sm[2][titg.x] + sm[3][titg.x]);
        *(device float4 *)(partial + (ulong)split_id * p.N + col4 * 4) = s;
    }
}

kernel void t4_bias_grad_partial_f16_w64(
    constant T4BiasGradParams &p [[buffer(0)]],
    device const half *G [[buffer(1)]],
    device float *partial [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 titg [[thread_position_in_threadgroup]]
) {
    uint col = tgpig.x * 64 + titg.x;
    uint split_id = tgpig.y;
    uint rows_per = (p.M + p.split_m - 1) / p.split_m;
    uint r_start = split_id * rows_per;
    uint r_end = min(p.M, r_start + rows_per);

    float acc = 0.0f;
    if (col < p.N) {
        for (uint r = r_start + titg.y; r < r_end; r += 4) {
            acc += float(G[(ulong)r * p.N + col]);
        }
    }

    threadgroup float sm[4][64];
    sm[titg.y][titg.x] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (titg.y == 0 && col < p.N) {
        float s = (sm[0][titg.x] + sm[1][titg.x]) + (sm[2][titg.x] + sm[3][titg.x]);
        partial[(ulong)split_id * p.N + col] = s;
    }
}

// ============================================================================
// 3. Fused Causal Self-Attention FP16-IO / Strict-FP32-Internal (DH=16,32,64)
//    Q,K,V,O,dO,dQ,dK,dV are half; LSE, D_buf, softmax, dot accs are float!
// ============================================================================

template <uint DH, uint LPR>
static inline void t4_causal_attn_fwd_f16_impl(
    constant T4AttnParams &p,
    device const half *Q,
    device const half *K,
    device const half *V,
    device half *O,
    device float *LSE,
    device float *O_f32,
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
            q_reg[v] = float4(*(device const half4 *)(Q + b_base + (ulong)q_idx * D + col));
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
                    float4(*(device const half4 *)(K + b_base + (ulong)gk * D + kc));
                *(threadgroup float4 *)(&Vs[kr][kc]) =
                    float4(*(device const half4 *)(V + b_base + (ulong)gk * D + kc));
            } else {
                *(threadgroup float4 *)(&Ks[kr][kc]) = float4(0.0f);
                *(threadgroup float4 *)(&Vs[kr][kc]) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k_tile_end = min(BK, k_limit - k0);
        for (uint j0 = 0; j0 < k_tile_end; j0 += 4) {
            uint j_cnt = min(4u, k_tile_end - j0);
            float scores[4];
            float m_blk = -INFINITY;
            bool blk_active = false;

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
                if (LPR >= 2) partial += simd_shuffle_xor(partial, 1);
                if (LPR >= 4) partial += simd_shuffle_xor(partial, 2);
                bool u_active = (q_valid && gk <= q_idx);
                float s = u_active ? (partial * p.scale) : -INFINITY;
                scores[u] = s;
                if (u_active) {
                    blk_active = true;
                    m_blk = (isnan(m_blk) || isnan(s)) ? NAN : max(m_blk, s);
                }
            }

            if (blk_active) {
                float m_new = (isnan(m_i) || isnan(m_blk)) ? NAN : max(m_i, m_blk);
                float alpha_arg = (m_i == -INFINITY) ? -120.0f : ((m_i - m_new) * T4_LOG2E);
                float alpha = (m_i == -INFINITY) ? 0.0f : fast::exp2(alpha_arg);
                l_i *= alpha;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < VEC; ++v) o_reg[v] *= alpha;
                for (uint u = 0; u < j_cnt; ++u) {
                    uint j = j0 + u;
                    uint gk = k0 + j;
                    if (q_valid && gk <= q_idx) {
                        float arg = (scores[u] - m_new) * T4_LOG2E;
                        float pv = fast::exp2(arg);
                        l_i += pv;
                        #pragma clang loop unroll(full)
                        for (uint v = 0; v < VEC; ++v) {
                            uint col = v * (LPR * 4) + sub_lane * 4;
                            float4 vv = *(threadgroup const float4 *)(&Vs[j][col]);
                            o_reg[v] = fma(float4(pv), vv, o_reg[v]);
                        }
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
            float4 ov = o_reg[v] * inv_l;
            *(device half4 *)(O + b_base + (ulong)q_idx * D + col) = half4(ov);
            if (p.flags != 0) {
                *(device float4 *)(O_f32 + b_base + (ulong)q_idx * D + col) = ov;
            }
        }
        if (sub_lane == 0) {
            LSE[((ulong)b * p.H + h) * p.T + q_idx] = m_i + log(l_i);
        }
    }
}

kernel void t4_causal_attn_fwd_d16_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device half *O [[buffer(4)]], device float *LSE [[buffer(5)]], device float *O_f32 [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][20];
    threadgroup float Vs[32][20];
    t4_causal_attn_fwd_f16_impl<16, 1>(p, Q, K, V, O, LSE, O_f32, Ks, Vs, tgpig, tiitg, sgitg);
}

kernel void t4_causal_attn_fwd_d32_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device half *O [[buffer(4)]], device float *LSE [[buffer(5)]], device float *O_f32 [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][36];
    threadgroup float Vs[32][36];
    t4_causal_attn_fwd_f16_impl<32, 1>(p, Q, K, V, O, LSE, O_f32, Ks, Vs, tgpig, tiitg, sgitg);
}

kernel void t4_causal_attn_fwd_d64_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device half *O [[buffer(4)]], device float *LSE [[buffer(5)]], device float *O_f32 [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][68];
    threadgroup float Vs[32][68];
    t4_causal_attn_fwd_f16_impl<64, 4>(p, Q, K, V, O, LSE, O_f32, Ks, Vs, tgpig, tiitg, sgitg);
}

template <uint DH>
static inline void t4_causal_attn_bwd_prep_f16_impl(
    constant T4AttnParams &p,
    device const half *O,
    device const half *dO,
    device float *D_out,
    device const float *O_f32,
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
            float4 ov = (p.flags != 0)
                ? *(device const float4 *)(O_f32 + off + col)
                : float4(*(device const half4 *)(O + off + col));
            float4 dov = float4(*(device const half4 *)(dO + off + col));
            partial += dot(ov, dov);
        }
    }
    partial += simd_shuffle_xor(partial, 1);
    partial += simd_shuffle_xor(partial, 2);
    if (q_valid && sub_lane == 0) {
        D_out[((ulong)b * p.H + h) * p.T + q_idx] = partial;
    }
}

kernel void t4_causal_attn_bwd_prep_d16_w64_f16(
    constant T4AttnParams &p [[buffer(0)]], device const half *O [[buffer(1)]], device const half *dO [[buffer(2)]], device float *D_out [[buffer(3)]], device const float *O_f32 [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_causal_attn_bwd_prep_f16_impl<16>(p, O, dO, D_out, O_f32, tgpig, tiitg); }

kernel void t4_causal_attn_bwd_prep_d32_w64_f16(
    constant T4AttnParams &p [[buffer(0)]], device const half *O [[buffer(1)]], device const half *dO [[buffer(2)]], device float *D_out [[buffer(3)]], device const float *O_f32 [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_causal_attn_bwd_prep_f16_impl<32>(p, O, dO, D_out, O_f32, tgpig, tiitg); }

kernel void t4_causal_attn_bwd_prep_d64_w64_f16(
    constant T4AttnParams &p [[buffer(0)]], device const half *O [[buffer(1)]], device const half *dO [[buffer(2)]], device float *D_out [[buffer(3)]], device const float *O_f32 [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_causal_attn_bwd_prep_f16_impl<64>(p, O, dO, D_out, O_f32, tgpig, tiitg); }

template <uint DH, uint LPR>
static inline void t4_causal_attn_bwd_dkv_f16_impl(
    constant T4AttnParams &p,
    device const half *Q,
    device const half *K,
    device const half *V,
    device const half *dO,
    device const float *LSE,
    device const float *D_buf,
    device half *dK,
    device half *dV,
    device float *part_dbK,
    device float *part_dbV,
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

    float4 k_reg[VEC], v_reg[VEC], dk_reg[VEC], dv_reg[VEC];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < VEC; ++v) {
        uint col = v * (LPR * 4) + sub_lane * 4;
        if (k_valid) {
            k_reg[v] = float4(*(device const half4 *)(K + b_base + (ulong)k_idx * D + col));
            v_reg[v] = float4(*(device const half4 *)(V + b_base + (ulong)k_idx * D + col));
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
                    float4(*(device const half4 *)(Q + b_base + (ulong)gq * D + qc));
                *(threadgroup float4 *)(&dOs[qr][qc]) =
                    float4(*(device const half4 *)(dO + b_base + (ulong)gq * D + qc));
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
            if (active) {
                float s_ln = s_part * p.scale;
                float arg = (s_ln - LSEs[j]) * T4_LOG2E;
                float pv = fast::exp2(arg);
                float ds = pv * (dp_part - Ds[j]) * p.scale;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < VEC; ++v) {
                    uint col = v * (LPR * 4) + sub_lane * 4;
                    float4 qv = *(threadgroup const float4 *)(&Qs[j][col]);
                    float4 dov = *(threadgroup const float4 *)(&dOs[j][col]);
                    dv_reg[v] = fma(float4(pv), dov, dv_reg[v]);
                    dk_reg[v] = fma(float4(ds), qv, dk_reg[v]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (k_valid) {
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * (LPR * 4) + sub_lane * 4;
            *(device half4 *)(dK + b_base + (ulong)k_idx * D + col) = half4(dk_reg[v]);
            *(device half4 *)(dV + b_base + (ulong)k_idx * D + col) = half4(dv_reg[v]);
        }
    }

    // Optional strict-FP32 block-partial bias reduction directly from pre-quantization registers
    // (eliminates FP16 quantization random-walk on mathematically-zero softmax key bias gradients).
    if (p.flags != 0) {
        uint n_blocks = (p.T + BK - 1) / BK;
        ulong blk_row = (ulong)b * n_blocks + k_block;
        ulong out_base = blk_row * D + (ulong)h * DH;
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * (LPR * 4) + sub_lane * 4;
            float4 sk = t4_wave_row_sum_f4<LPR>(dk_reg[v]);
            float4 sv = t4_wave_row_sum_f4<LPR>(dv_reg[v]);
            if (LPR == 1) {
                if (row_in_wave == 0) {
                    *(device float4 *)(part_dbK + out_base + col) = sk;
                    *(device float4 *)(part_dbV + out_base + col) = sv;
                }
            } else {
                if (row_in_wave == 0) {
                    *(threadgroup float4 *)(&Qs[sgitg][col]) = sk;
                    *(threadgroup float4 *)(&dOs[sgitg][col]) = sv;
                }
            }
        }
        if (LPR > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0 && row_in_wave == 0) {
                #pragma clang loop unroll(full)
                for (uint v = 0; v < VEC; ++v) {
                    uint col = v * (LPR * 4) + sub_lane * 4;
                    float4 sk = float4(0.0f);
                    float4 sv = float4(0.0f);
                    for (uint w = 0; w < LPR; ++w) {
                        sk += *(threadgroup const float4 *)(&Qs[w][col]);
                        sv += *(threadgroup const float4 *)(&dOs[w][col]);
                    }
                    *(device float4 *)(part_dbK + out_base + col) = sk;
                    *(device float4 *)(part_dbV + out_base + col) = sv;
                }
            }
        }
    }
}

kernel void t4_causal_attn_bwd_dkv_d16_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device const half *dO [[buffer(4)]], device const float *LSE [[buffer(5)]], device const float *D_buf [[buffer(6)]],
    device half *dK [[buffer(7)]], device half *dV [[buffer(8)]],
    device float *part_dbK [[buffer(9)]], device float *part_dbV [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Qs[32][20];
    threadgroup float dOs[32][20];
    threadgroup float LSEs[32];
    threadgroup float Ds[32];
    t4_causal_attn_bwd_dkv_f16_impl<16, 1>(p, Q, K, V, dO, LSE, D_buf, dK, dV, part_dbK, part_dbV, Qs, dOs, LSEs, Ds, tgpig, tiitg, sgitg);
}

kernel void t4_causal_attn_bwd_dkv_d32_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device const half *dO [[buffer(4)]], device const float *LSE [[buffer(5)]], device const float *D_buf [[buffer(6)]],
    device half *dK [[buffer(7)]], device half *dV [[buffer(8)]],
    device float *part_dbK [[buffer(9)]], device float *part_dbV [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Qs[32][36];
    threadgroup float dOs[32][36];
    threadgroup float LSEs[32];
    threadgroup float Ds[32];
    t4_causal_attn_bwd_dkv_f16_impl<32, 2>(p, Q, K, V, dO, LSE, D_buf, dK, dV, part_dbK, part_dbV, Qs, dOs, LSEs, Ds, tgpig, tiitg, sgitg);
}

kernel void t4_causal_attn_bwd_dkv_d64_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device const half *dO [[buffer(4)]], device const float *LSE [[buffer(5)]], device const float *D_buf [[buffer(6)]],
    device half *dK [[buffer(7)]], device half *dV [[buffer(8)]],
    device float *part_dbK [[buffer(9)]], device float *part_dbV [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Qs[32][68];
    threadgroup float dOs[32][68];
    threadgroup float LSEs[32];
    threadgroup float Ds[32];
    t4_causal_attn_bwd_dkv_f16_impl<64, 4>(p, Q, K, V, dO, LSE, D_buf, dK, dV, part_dbK, part_dbV, Qs, dOs, LSEs, Ds, tgpig, tiitg, sgitg);
}

template <uint DH, uint LPR>
static inline void t4_causal_attn_bwd_dq_f16_impl(
    constant T4AttnParams &p,
    device const half *Q,
    device const half *K,
    device const half *V,
    device const half *dO,
    device const float *LSE,
    device const float *D_buf,
    device half *dQ,
    device float *part_dbQ,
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

    float4 q_reg[VEC], do_reg[VEC], dq_reg[VEC];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < VEC; ++v) {
        uint col = v * (LPR * 4) + sub_lane * 4;
        if (q_valid) {
            q_reg[v] = float4(*(device const half4 *)(Q + b_base + (ulong)q_idx * D + col));
            do_reg[v] = float4(*(device const half4 *)(dO + b_base + (ulong)q_idx * D + col));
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
                    float4(*(device const half4 *)(K + b_base + (ulong)gk * D + kc));
                *(threadgroup float4 *)(&Vs[kr][kc]) =
                    float4(*(device const half4 *)(V + b_base + (ulong)gk * D + kc));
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
            if (active) {
                float s_ln = s_part * p.scale;
                float arg = (s_ln - lse_i) * T4_LOG2E;
                float pv = fast::exp2(arg);
                float ds = pv * (dp_part - d_i) * p.scale;
                #pragma clang loop unroll(full)
                for (uint v = 0; v < VEC; ++v) {
                    uint col = v * (LPR * 4) + sub_lane * 4;
                    float4 kv = *(threadgroup const float4 *)(&Ks[j][col]);
                    dq_reg[v] = fma(float4(ds), kv, dq_reg[v]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (q_valid) {
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * (LPR * 4) + sub_lane * 4;
            *(device half4 *)(dQ + b_base + (ulong)q_idx * D + col) = half4(dq_reg[v]);
        }
    }

    if (p.flags != 0) {
        uint n_blocks = (p.T + BQ - 1) / BQ;
        ulong blk_row = (ulong)b * n_blocks + q_block;
        ulong out_base = blk_row * D + (ulong)h * DH;
        #pragma clang loop unroll(full)
        for (uint v = 0; v < VEC; ++v) {
            uint col = v * (LPR * 4) + sub_lane * 4;
            float4 sq = t4_wave_row_sum_f4<LPR>(dq_reg[v]);
            if (LPR == 1) {
                if (row_in_wave == 0) {
                    *(device float4 *)(part_dbQ + out_base + col) = sq;
                }
            } else {
                if (row_in_wave == 0) {
                    *(threadgroup float4 *)(&Ks[sgitg][col]) = sq;
                }
            }
        }
        if (LPR > 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0 && row_in_wave == 0) {
                #pragma clang loop unroll(full)
                for (uint v = 0; v < VEC; ++v) {
                    uint col = v * (LPR * 4) + sub_lane * 4;
                    float4 sq = float4(0.0f);
                    for (uint w = 0; w < LPR; ++w) {
                        sq += *(threadgroup const float4 *)(&Ks[w][col]);
                    }
                    *(device float4 *)(part_dbQ + out_base + col) = sq;
                }
            }
        }
    }
}

kernel void t4_causal_attn_bwd_dq_d16_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device const half *dO [[buffer(4)]], device const float *LSE [[buffer(5)]], device const float *D_buf [[buffer(6)]],
    device half *dQ [[buffer(7)]], device float *part_dbQ [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][20];
    threadgroup float Vs[32][20];
    t4_causal_attn_bwd_dq_f16_impl<16, 1>(p, Q, K, V, dO, LSE, D_buf, dQ, part_dbQ, Ks, Vs, tgpig, tiitg, sgitg);
}

kernel void t4_causal_attn_bwd_dq_d32_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device const half *dO [[buffer(4)]], device const float *LSE [[buffer(5)]], device const float *D_buf [[buffer(6)]],
    device half *dQ [[buffer(7)]], device float *part_dbQ [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][36];
    threadgroup float Vs[32][36];
    t4_causal_attn_bwd_dq_f16_impl<32, 2>(p, Q, K, V, dO, LSE, D_buf, dQ, part_dbQ, Ks, Vs, tgpig, tiitg, sgitg);
}

kernel void t4_causal_attn_bwd_dq_d64_w64_f16(
    constant T4AttnParams &p [[buffer(0)]],
    device const half *Q [[buffer(1)]], device const half *K [[buffer(2)]], device const half *V [[buffer(3)]],
    device const half *dO [[buffer(4)]], device const float *LSE [[buffer(5)]], device const float *D_buf [[buffer(6)]],
    device half *dQ [[buffer(7)]], device float *part_dbQ [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float Ks[32][68];
    threadgroup float Vs[32][68];
    t4_causal_attn_bwd_dq_f16_impl<64, 4>(p, Q, K, V, dO, LSE, D_buf, dQ, part_dbQ, Ks, Vs, tgpig, tiitg, sgitg);
}

// ============================================================================
// 4. Fused Wave64 LayerNorm (FP32->FP32 and FP32->FP16; Strict FP32 Stats)
// ============================================================================

template <bool OUT_F16, bool USE_F4>
static inline void t4_ln_fwd_w64_impl(
    constant T4LnParams &p,
    device const float *X,
    device const float *gamma,
    device const float *beta,
    device float *Y_f32,
    device half *Y_f16,
    device float *mean_out,
    device float *rstd_out,
    uint tgpig_x,
    ushort tiitg
) {
    uint wave = uint(tiitg) >> 6;
    uint lane = uint(tiitg) & 63;
    uint row = tgpig_x * 4 + wave;
    if (row >= p.M) return;

    device const float *xr = X + (ulong)row * p.D;
    float sum = 0.0f;
    if (USE_F4) {
        uint d4 = p.D >> 2;
        for (uint c4 = lane; c4 < d4; c4 += 64) {
            float4 v = *(device const float4 *)(xr + c4 * 4);
            sum += (v.x + v.y) + (v.z + v.w);
        }
    } else {
        for (uint c = lane; c < p.D; c += 64) {
            sum += xr[c];
        }
    }
    float mean = simd_sum(sum) / float(p.D);

    float var_sum = 0.0f;
    if (USE_F4) {
        uint d4 = p.D >> 2;
        for (uint c4 = lane; c4 < d4; c4 += 64) {
            float4 v = *(device const float4 *)(xr + c4 * 4) - float4(mean);
            var_sum += dot(v, v);
        }
    } else {
        for (uint c = lane; c < p.D; c += 64) {
            float d = xr[c] - mean;
            var_sum = fma(d, d, var_sum);
        }
    }
    float var = simd_sum(var_sum) / float(p.D);
    float rstd = rsqrt(var + p.eps);

    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }

    if (USE_F4) {
        uint d4 = p.D >> 2;
        for (uint c4 = lane; c4 < d4; c4 += 64) {
            float4 v = *(device const float4 *)(xr + c4 * 4);
            float4 g = *(device const float4 *)(gamma + c4 * 4);
            float4 b = (p.has_beta != 0) ? *(device const float4 *)(beta + c4 * 4) : float4(0.0f);
            float4 y = (v - float4(mean)) * rstd * g + b;
            if (OUT_F16) {
                *(device half4 *)(Y_f16 + (ulong)row * p.D + c4 * 4) = half4(y);
            } else {
                *(device float4 *)(Y_f32 + (ulong)row * p.D + c4 * 4) = y;
            }
        }
    } else {
        for (uint c = lane; c < p.D; c += 64) {
            float v = xr[c];
            float g = gamma[c];
            float b = (p.has_beta != 0) ? beta[c] : 0.0f;
            float y = (v - mean) * rstd * g + b;
            if (OUT_F16) {
                Y_f16[(ulong)row * p.D + c] = half(y);
            } else {
                Y_f32[(ulong)row * p.D + c] = y;
            }
        }
    }
}

kernel void t4_ln_fwd_f32_f4_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *g [[buffer(2)]], device const float *b [[buffer(3)]],
    device float *Y32 [[buffer(4)]], device half *Y16 [[buffer(5)]],
    device float *mean [[buffer(6)]], device float *rstd [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_fwd_w64_impl<false, true>(p, X, g, b, Y32, Y16, mean, rstd, tgpig_x, tiitg); }

kernel void t4_ln_fwd_f32_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *g [[buffer(2)]], device const float *b [[buffer(3)]],
    device float *Y32 [[buffer(4)]], device half *Y16 [[buffer(5)]],
    device float *mean [[buffer(6)]], device float *rstd [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_fwd_w64_impl<false, false>(p, X, g, b, Y32, Y16, mean, rstd, tgpig_x, tiitg); }

kernel void t4_ln_fwd_f16_f4_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *g [[buffer(2)]], device const float *b [[buffer(3)]],
    device float *Y32 [[buffer(4)]], device half *Y16 [[buffer(5)]],
    device float *mean [[buffer(6)]], device float *rstd [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_fwd_w64_impl<true, true>(p, X, g, b, Y32, Y16, mean, rstd, tgpig_x, tiitg); }

kernel void t4_ln_fwd_f16_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *g [[buffer(2)]], device const float *b [[buffer(3)]],
    device float *Y32 [[buffer(4)]], device half *Y16 [[buffer(5)]],
    device float *mean [[buffer(6)]], device float *rstd [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_fwd_w64_impl<true, false>(p, X, g, b, Y32, Y16, mean, rstd, tgpig_x, tiitg); }

template <bool DY_F16, bool USE_F4>
static inline void t4_ln_bwd_dx_w64_impl(
    constant T4LnParams &p,
    device const float *X,
    device const float *dY32,
    device const half *dY16,
    device const float *gamma,
    device const float *mean_buf,
    device const float *rstd_buf,
    device float *dX,
    uint tgpig_x,
    ushort tiitg
) {
    uint wave = uint(tiitg) >> 6;
    uint lane = uint(tiitg) & 63;
    uint row = tgpig_x * 4 + wave;
    if (row >= p.M) return;

    float mean = mean_buf[row];
    float rstd = rstd_buf[row];
    device const float *xr = X + (ulong)row * p.D;
    device float *dxr = dX + (ulong)row * p.D;

    float sum_dg = 0.0f;
    float sum_dg_xhat = 0.0f;
    if (USE_F4) {
        uint d4 = p.D >> 2;
        for (uint c4 = lane; c4 < d4; c4 += 64) {
            float4 x = *(device const float4 *)(xr + c4 * 4);
            float4 dy = DY_F16 ? float4(*(device const half4 *)(dY16 + (ulong)row * p.D + c4 * 4))
                               : *(device const float4 *)(dY32 + (ulong)row * p.D + c4 * 4);
            float4 g = *(device const float4 *)(gamma + c4 * 4);
            float4 xhat = (x - float4(mean)) * rstd;
            float4 dg = dy * g;
            sum_dg += (dg.x + dg.y) + (dg.z + dg.w);
            sum_dg_xhat += dot(dg, xhat);
        }
    } else {
        for (uint c = lane; c < p.D; c += 64) {
            float x = xr[c];
            float dy = DY_F16 ? float(dY16[(ulong)row * p.D + c]) : dY32[(ulong)row * p.D + c];
            float g = gamma[c];
            float xhat = (x - mean) * rstd;
            float dg = dy * g;
            sum_dg += dg;
            sum_dg_xhat = fma(dg, xhat, sum_dg_xhat);
        }
    }
    float c1 = simd_sum(sum_dg) / float(p.D);
    float c2 = simd_sum(sum_dg_xhat) / float(p.D);

    if (USE_F4) {
        uint d4 = p.D >> 2;
        for (uint c4 = lane; c4 < d4; c4 += 64) {
            float4 x = *(device const float4 *)(xr + c4 * 4);
            float4 dy = DY_F16 ? float4(*(device const half4 *)(dY16 + (ulong)row * p.D + c4 * 4))
                               : *(device const float4 *)(dY32 + (ulong)row * p.D + c4 * 4);
            float4 g = *(device const float4 *)(gamma + c4 * 4);
            float4 xhat = (x - float4(mean)) * rstd;
            *(device float4 *)(dxr + c4 * 4) = (dy * g - float4(c1) - xhat * c2) * rstd;
        }
    } else {
        for (uint c = lane; c < p.D; c += 64) {
            float x = xr[c];
            float dy = DY_F16 ? float(dY16[(ulong)row * p.D + c]) : dY32[(ulong)row * p.D + c];
            float g = gamma[c];
            float xhat = (x - mean) * rstd;
            dxr[c] = (dy * g - c1 - xhat * c2) * rstd;
        }
    }
}

kernel void t4_ln_bwd_dx_f32_f4_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *g [[buffer(4)]], device const float *mean [[buffer(5)]],
    device const float *rstd [[buffer(6)]], device float *dX [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_bwd_dx_w64_impl<false, true>(p, X, dY32, dY16, g, mean, rstd, dX, tgpig_x, tiitg); }

kernel void t4_ln_bwd_dx_f32_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *g [[buffer(4)]], device const float *mean [[buffer(5)]],
    device const float *rstd [[buffer(6)]], device float *dX [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_bwd_dx_w64_impl<false, false>(p, X, dY32, dY16, g, mean, rstd, dX, tgpig_x, tiitg); }

kernel void t4_ln_bwd_dx_f16_f4_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *g [[buffer(4)]], device const float *mean [[buffer(5)]],
    device const float *rstd [[buffer(6)]], device float *dX [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_bwd_dx_w64_impl<true, true>(p, X, dY32, dY16, g, mean, rstd, dX, tgpig_x, tiitg); }

kernel void t4_ln_bwd_dx_f16_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *g [[buffer(4)]], device const float *mean [[buffer(5)]],
    device const float *rstd [[buffer(6)]], device float *dX [[buffer(7)]],
    uint tgpig_x [[threadgroup_position_in_grid]], ushort tiitg [[thread_index_in_threadgroup]]
) { t4_ln_bwd_dx_w64_impl<true, false>(p, X, dY32, dY16, g, mean, rstd, dX, tgpig_x, tiitg); }

template <bool DY_F16>
static inline void t4_ln_bwd_gb_part_f4_impl(
    constant T4LnParams &p,
    device const float *X,
    device const float *dY32,
    device const half *dY16,
    device const float *mean_buf,
    device const float *rstd_buf,
    device float *part_dg,
    device float *part_db,
    threadgroup float4 (*sm_dg)[64],
    threadgroup float4 (*sm_db)[64],
    uint2 tgpig,
    uint2 titg
) {
    uint col4 = tgpig.x * 64 + titg.x;
    uint d4 = p.D >> 2;
    uint split_id = tgpig.y;
    uint rows_per = (p.M + p.split_m - 1) / p.split_m;
    uint r_start = split_id * rows_per;
    uint r_end = min(p.M, r_start + rows_per);

    float4 dg = float4(0.0f);
    float4 db = float4(0.0f);
    if (col4 < d4) {
        for (uint r = r_start + titg.y; r < r_end; r += 4) {
            float m = mean_buf[r];
            float rs = rstd_buf[r];
            float4 x = *(device const float4 *)(X + (ulong)r * p.D + col4 * 4);
            float4 dy = DY_F16 ? float4(*(device const half4 *)(dY16 + (ulong)r * p.D + col4 * 4))
                               : *(device const float4 *)(dY32 + (ulong)r * p.D + col4 * 4);
            float4 xhat = (x - float4(m)) * rs;
            dg = fma(dy, xhat, dg);
            db += dy;
        }
    }
    sm_dg[titg.y][titg.x] = dg;
    sm_db[titg.y][titg.x] = db;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (titg.y == 0 && col4 < d4) {
        float4 sdg = (sm_dg[0][titg.x] + sm_dg[1][titg.x]) + (sm_dg[2][titg.x] + sm_dg[3][titg.x]);
        float4 sdb = (sm_db[0][titg.x] + sm_db[1][titg.x]) + (sm_db[2][titg.x] + sm_db[3][titg.x]);
        *(device float4 *)(part_dg + (ulong)split_id * p.D + col4 * 4) = sdg;
        if (p.has_beta != 0) {
            *(device float4 *)(part_db + (ulong)split_id * p.D + col4 * 4) = sdb;
        }
    }
}

template <bool DY_F16>
static inline void t4_ln_bwd_gb_part_scalar_impl(
    constant T4LnParams &p,
    device const float *X,
    device const float *dY32,
    device const half *dY16,
    device const float *mean_buf,
    device const float *rstd_buf,
    device float *part_dg,
    device float *part_db,
    threadgroup float (*sm_dg)[64],
    threadgroup float (*sm_db)[64],
    uint2 tgpig,
    uint2 titg
) {
    uint col = tgpig.x * 64 + titg.x;
    uint split_id = tgpig.y;
    uint rows_per = (p.M + p.split_m - 1) / p.split_m;
    uint r_start = split_id * rows_per;
    uint r_end = min(p.M, r_start + rows_per);

    float dg = 0.0f;
    float db = 0.0f;
    if (col < p.D) {
        for (uint r = r_start + titg.y; r < r_end; r += 4) {
            float m = mean_buf[r];
            float rs = rstd_buf[r];
            float x = X[(ulong)r * p.D + col];
            float dy = DY_F16 ? float(dY16[(ulong)r * p.D + col]) : dY32[(ulong)r * p.D + col];
            dg = fma(dy, (x - m) * rs, dg);
            db += dy;
        }
    }
    sm_dg[titg.y][titg.x] = dg;
    sm_db[titg.y][titg.x] = db;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (titg.y == 0 && col < p.D) {
        float sdg = (sm_dg[0][titg.x] + sm_dg[1][titg.x]) + (sm_dg[2][titg.x] + sm_dg[3][titg.x]);
        float sdb = (sm_db[0][titg.x] + sm_db[1][titg.x]) + (sm_db[2][titg.x] + sm_db[3][titg.x]);
        part_dg[(ulong)split_id * p.D + col] = sdg;
        if (p.has_beta != 0) {
            part_db[(ulong)split_id * p.D + col] = sdb;
        }
    }
}

kernel void t4_ln_bwd_gb_part_f32_f4_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *mean [[buffer(4)]], device const float *rstd [[buffer(5)]],
    device float *pdg [[buffer(6)]], device float *pdb [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]], uint2 titg [[thread_position_in_threadgroup]]
) {
    threadgroup float4 sm_dg[4][64];
    threadgroup float4 sm_db[4][64];
    t4_ln_bwd_gb_part_f4_impl<false>(p, X, dY32, dY16, mean, rstd, pdg, pdb, sm_dg, sm_db, tgpig, titg);
}

kernel void t4_ln_bwd_gb_part_f32_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *mean [[buffer(4)]], device const float *rstd [[buffer(5)]],
    device float *pdg [[buffer(6)]], device float *pdb [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]], uint2 titg [[thread_position_in_threadgroup]]
) {
    threadgroup float sm_dg[4][64];
    threadgroup float sm_db[4][64];
    t4_ln_bwd_gb_part_scalar_impl<false>(p, X, dY32, dY16, mean, rstd, pdg, pdb, sm_dg, sm_db, tgpig, titg);
}

kernel void t4_ln_bwd_gb_part_f16_f4_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *mean [[buffer(4)]], device const float *rstd [[buffer(5)]],
    device float *pdg [[buffer(6)]], device float *pdb [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]], uint2 titg [[thread_position_in_threadgroup]]
) {
    threadgroup float4 sm_dg[4][64];
    threadgroup float4 sm_db[4][64];
    t4_ln_bwd_gb_part_f4_impl<true>(p, X, dY32, dY16, mean, rstd, pdg, pdb, sm_dg, sm_db, tgpig, titg);
}

kernel void t4_ln_bwd_gb_part_f16_w64(
    constant T4LnParams &p [[buffer(0)]], device const float *X [[buffer(1)]],
    device const float *dY32 [[buffer(2)]], device const half *dY16 [[buffer(3)]],
    device const float *mean [[buffer(4)]], device const float *rstd [[buffer(5)]],
    device float *pdg [[buffer(6)]], device float *pdb [[buffer(7)]],
    uint2 tgpig [[threadgroup_position_in_grid]], uint2 titg [[thread_position_in_threadgroup]]
) {
    threadgroup float sm_dg[4][64];
    threadgroup float sm_db[4][64];
    t4_ln_bwd_gb_part_scalar_impl<true>(p, X, dY32, dY16, mean, rstd, pdg, pdb, sm_dg, sm_db, tgpig, titg);
}

kernel void t4_ln_bwd_gb_fin_f4_w64(
    constant T4LnParams &p [[buffer(0)]],
    device const float *pdg [[buffer(1)]],
    device const float *pdb [[buffer(2)]],
    device float *dg [[buffer(3)]],
    device float *db [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint d4 = p.D >> 2;
    if (gid >= d4) return;
    float4 ag = float4(0.0f);
    float4 ab = float4(0.0f);
    for (uint s = 0; s < p.split_m; ++s) {
        ag += *(device const float4 *)(pdg + (ulong)s * p.D + gid * 4);
        if (p.has_beta != 0) {
            ab += *(device const float4 *)(pdb + (ulong)s * p.D + gid * 4);
        }
    }
    *(device float4 *)(dg + gid * 4) = ag;
    if (p.has_beta != 0) {
        *(device float4 *)(db + gid * 4) = ab;
    }
}

kernel void t4_ln_bwd_gb_fin_w64(
    constant T4LnParams &p [[buffer(0)]],
    device const float *pdg [[buffer(1)]],
    device const float *pdb [[buffer(2)]],
    device float *dg [[buffer(3)]],
    device float *db [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.D) return;
    float ag = 0.0f;
    float ab = 0.0f;
    for (uint s = 0; s < p.split_m; ++s) {
        ag += pdg[(ulong)s * p.D + gid];
        if (p.has_beta != 0) {
            ab += pdb[(ulong)s * p.D + gid];
        }
    }
    dg[gid] = ag;
    if (p.has_beta != 0) {
        db[gid] = ab;
    }
}

// ============================================================================
// 5. Fused Wave64 GELU (FP32 and FP16-IO / Strict-FP32 exact erf)
// ============================================================================

kernel void t4_gelu_fwd_f32_w64(
    constant T4CountParams &p [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device float *Y [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (p.aligned_vec != 0 && idx + 3 < p.count) {
        float4 x = *(device const float4 *)(X + idx);
        float4 y = float4(
            0.5f * x.x * (1.0f + t4_erff(x.x * T4_INV_SQRT2)),
            0.5f * x.y * (1.0f + t4_erff(x.y * T4_INV_SQRT2)),
            0.5f * x.z * (1.0f + t4_erff(x.z * T4_INV_SQRT2)),
            0.5f * x.w * (1.0f + t4_erff(x.w * T4_INV_SQRT2))
        );
        *(device float4 *)(Y + idx) = y;
    } else {
        for (uint j = 0; j < 4 && idx + j < p.count; ++j) {
            float v = X[idx + j];
            Y[idx + j] = 0.5f * v * (1.0f + t4_erff(v * T4_INV_SQRT2));
        }
    }
}

kernel void t4_gelu_fwd_f16_w64(
    constant T4CountParams &p [[buffer(0)]],
    device const half *X [[buffer(1)]],
    device half *Y [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (p.aligned_vec != 0 && idx + 3 < p.count) {
        float4 x = float4(*(device const half4 *)(X + idx));
        float4 y = float4(
            0.5f * x.x * (1.0f + t4_erff(x.x * T4_INV_SQRT2)),
            0.5f * x.y * (1.0f + t4_erff(x.y * T4_INV_SQRT2)),
            0.5f * x.z * (1.0f + t4_erff(x.z * T4_INV_SQRT2)),
            0.5f * x.w * (1.0f + t4_erff(x.w * T4_INV_SQRT2))
        );
        *(device half4 *)(Y + idx) = half4(y);
    } else {
        for (uint j = 0; j < 4 && idx + j < p.count; ++j) {
            float v = float(X[idx + j]);
            Y[idx + j] = half(0.5f * v * (1.0f + t4_erff(v * T4_INV_SQRT2)));
        }
    }
}

kernel void t4_gelu_bwd_f32_w64(
    constant T4CountParams &p [[buffer(0)]],
    device const float *X [[buffer(1)]],
    device const float *dY [[buffer(2)]],
    device float *dX [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (p.aligned_vec != 0 && idx + 3 < p.count) {
        float4 x = *(device const float4 *)(X + idx);
        float4 dy = *(device const float4 *)(dY + idx);
        float4 dx;
        for (int i = 0; i < 4; ++i) {
            float v = x[i];
            float cdf = 0.5f * (1.0f + t4_erff(v * T4_INV_SQRT2));
            float pdf = (fabs(v) > 10.0f) ? 0.0f : (fast::exp2((-0.5f * v * v) * T4_LOG2E) * T4_INV_SQRT_2PI);
            dx[i] = dy[i] * (cdf + v * pdf);
        }
        *(device float4 *)(dX + idx) = dx;
    } else {
        for (uint j = 0; j < 4 && idx + j < p.count; ++j) {
            float v = X[idx + j];
            float cdf = 0.5f * (1.0f + t4_erff(v * T4_INV_SQRT2));
            float pdf = (fabs(v) > 10.0f) ? 0.0f : (fast::exp2((-0.5f * v * v) * T4_LOG2E) * T4_INV_SQRT_2PI);
            dX[idx + j] = dY[idx + j] * (cdf + v * pdf);
        }
    }
}

kernel void t4_gelu_bwd_f16_w64(
    constant T4CountParams &p [[buffer(0)]],
    device const half *X [[buffer(1)]],
    device const half *dY [[buffer(2)]],
    device half *dX [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint idx = gid * 4;
    if (p.aligned_vec != 0 && idx + 3 < p.count) {
        float4 x = float4(*(device const half4 *)(X + idx));
        float4 dy = float4(*(device const half4 *)(dY + idx));
        float4 dx;
        for (int i = 0; i < 4; ++i) {
            float v = x[i];
            float cdf = 0.5f * (1.0f + t4_erff(v * T4_INV_SQRT2));
            float pdf = (fabs(v) > 10.0f) ? 0.0f : (fast::exp2((-0.5f * v * v) * T4_LOG2E) * T4_INV_SQRT_2PI);
            dx[i] = dy[i] * (cdf + v * pdf);
        }
        *(device half4 *)(dX + idx) = half4(dx);
    } else {
        for (uint j = 0; j < 4 && idx + j < p.count; ++j) {
            float v = float(X[idx + j]);
            float cdf = 0.5f * (1.0f + t4_erff(v * T4_INV_SQRT2));
            float pdf = (fabs(v) > 10.0f) ? 0.0f : (fast::exp2((-0.5f * v * v) * T4_LOG2E) * T4_INV_SQRT_2PI);
            dX[idx + j] = half(float(dY[idx + j]) * (cdf + v * pdf));
        }
    }
}
