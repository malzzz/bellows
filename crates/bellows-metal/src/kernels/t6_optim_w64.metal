// Hand-tuned AMD Radeon Pro Vega II (gfx906, Metal wave64) strict-FP32 optimizer kernels (T6).
// Compiled under MTLMathModeSafe (exact IEEE NaN/Inf propagation, strict FP32 accumulation):
// 1. t6_sq_norm_partial_f32_w64 + t6_sq_norm_finalize_f32_w64:
//    Deterministic zero-atomic global squared L2 gradient norm across all parameter tensors in
//    ONE MTLCommandBuffer (fusing GradScaler inv_scale without materializing scaled gradients).
// 2. t6_adamw_step_f32_w64:
//    Strict-FP32 decoupled AdamW matching Burn 0.22.1 (supports in-place w/m1/m2 updates and
//    out-of-place fallback when tensors are aliased, plus fused grad_scale = inv_scale * clip_scale).
// 3. t6_grad_accum_add_f32_w64:
//    In-place strict-FP32 gradient accumulation (acc += grad) across all parameter tensors in
//    ONE MTLCommandBuffer for multi-microbatch --grad-accum-steps > 1.

#include <metal_stdlib>
using namespace metal;

struct T6SqNormParams {
    uint count;
    uint partial_offset;
    uint num_groups;
    uint aligned_vec;
    float inv_scale;
};

struct T6SqNormFinParams {
    uint total_partials;
};

struct T6AdamWParams {
    uint count;
    uint first_step;
    uint aligned_vec;
    float lr;
    float beta1;
    float beta2;
    float one_minus_beta1;
    float one_minus_beta2;
    float inv_bias_corr1;
    float inv_bias_corr2;
    float eps;
    float wd_factor;
    float grad_scale;
};

struct T6GradAccumParams {
    uint count;
    uint aligned_vec;
};

kernel void t6_sq_norm_partial_f32_w64(
    constant T6SqNormParams &p [[buffer(0)]],
    device const float *g [[buffer(1)]],
    device float *partials [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    ushort tiitg [[thread_index_in_threadgroup]]
) {
    float acc = 0.0f;
    uint gid_base = tgpig * 256u + uint(tiitg);
    uint stride = p.num_groups * 256u;

    if (p.aligned_vec != 0) {
        uint n4 = p.count >> 2;
        for (uint i = gid_base; i < n4; i += stride) {
            float4 v = *(device const float4 *)(g + (ulong)i * 4u) * p.inv_scale;
            acc += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
        if (tgpig == 0 && tiitg == 0) {
            for (uint i = n4 * 4u; i < p.count; ++i) {
                float v = g[i] * p.inv_scale;
                acc = fma(v, v, acc);
            }
        }
    } else {
        for (uint i = gid_base; i < p.count; i += stride) {
            float v = g[i] * p.inv_scale;
            acc = fma(v, v, acc);
        }
    }

    float wave_sum = simd_sum(acc);
    threadgroup float sm[4];
    uint wave = uint(tiitg) >> 6;
    uint lane = uint(tiitg) & 63u;
    if (lane == 0) {
        sm[wave] = wave_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        partials[p.partial_offset + tgpig] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    }
}

kernel void t6_sq_norm_finalize_f32_w64(
    constant T6SqNormFinParams &p [[buffer(0)]],
    device const float *partials [[buffer(1)]],
    device float *out_sq_norm [[buffer(2)]],
    ushort tiitg [[thread_index_in_threadgroup]]
) {
    float acc = 0.0f;
    for (uint i = uint(tiitg); i < p.total_partials; i += 256u) {
        acc += partials[i];
    }
    float wave_sum = simd_sum(acc);
    threadgroup float sm[4];
    uint wave = uint(tiitg) >> 6;
    uint lane = uint(tiitg) & 63u;
    if (lane == 0) {
        sm[wave] = wave_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        out_sq_norm[0] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    }
}

static inline float4 t6_adamw_update_f4(
    constant T6AdamWParams &p,
    float4 w_in,
    float4 g_raw,
    float4 m1_prev,
    float4 m2_prev,
    thread float4 &m1_out,
    thread float4 &m2_out
) {
    float4 g = g_raw * p.grad_scale;
    float4 m1 = fma(float4(p.beta1), m1_prev, float4(p.one_minus_beta1) * g);
    float4 m2 = fma(float4(p.beta2), m2_prev, float4(p.one_minus_beta2) * (g * g));
    float4 m1_hat = m1 * p.inv_bias_corr1;
    float4 m2_hat = m2 * p.inv_bias_corr2;
    float4 denom = sqrt(max(m2_hat, float4(0.0f))) + float4(p.eps);
    float4 w_dec = w_in * p.wd_factor;
    m1_out = m1;
    m2_out = m2;
    return w_dec - float4(p.lr) * (m1_hat / denom);
}

static inline float t6_adamw_update_f1(
    constant T6AdamWParams &p,
    float w_in,
    float g_raw,
    float m1_prev,
    float m2_prev,
    thread float &m1_out,
    thread float &m2_out
) {
    float g = g_raw * p.grad_scale;
    float m1 = fma(p.beta1, m1_prev, p.one_minus_beta1 * g);
    float m2 = fma(p.beta2, m2_prev, p.one_minus_beta2 * (g * g));
    float m1_hat = m1 * p.inv_bias_corr1;
    float m2_hat = m2 * p.inv_bias_corr2;
    float denom = sqrt(max(m2_hat, 0.0f)) + p.eps;
    float w_dec = w_in * p.wd_factor;
    m1_out = m1;
    m2_out = m2;
    return w_dec - p.lr * (m1_hat / denom);
}

kernel void t6_adamw_step_f32_w64(
    constant T6AdamWParams &p [[buffer(0)]],
    device const float *w_in [[buffer(1)]],
    device const float *g_in [[buffer(2)]],
    device const float *m1_in [[buffer(3)]],
    device const float *m2_in [[buffer(4)]],
    device float *w_out [[buffer(5)]],
    device float *m1_out [[buffer(6)]],
    device float *m2_out [[buffer(7)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    if (p.aligned_vec != 0) {
        uint n4 = p.count >> 2;
        for (uint i = gid; i < n4; i += grid_size) {
            ulong off = (ulong)i * 4u;
            float4 wv = *(device const float4 *)(w_in + off);
            float4 gv = *(device const float4 *)(g_in + off);
            float4 m1p = (p.first_step != 0) ? float4(0.0f) : *(device const float4 *)(m1_in + off);
            float4 m2p = (p.first_step != 0) ? float4(0.0f) : *(device const float4 *)(m2_in + off);
            float4 m1n, m2n;
            float4 wn = t6_adamw_update_f4(p, wv, gv, m1p, m2p, m1n, m2n);
            *(device float4 *)(w_out + off) = wn;
            *(device float4 *)(m1_out + off) = m1n;
            *(device float4 *)(m2_out + off) = m2n;
        }
        if (gid == 0) {
            for (uint i = n4 * 4u; i < p.count; ++i) {
                float wv = w_in[i];
                float gv = g_in[i];
                float m1p = (p.first_step != 0) ? 0.0f : m1_in[i];
                float m2p = (p.first_step != 0) ? 0.0f : m2_in[i];
                float m1n, m2n;
                float wn = t6_adamw_update_f1(p, wv, gv, m1p, m2p, m1n, m2n);
                w_out[i] = wn;
                m1_out[i] = m1n;
                m2_out[i] = m2n;
            }
        }
    } else {
        for (uint i = gid; i < p.count; i += grid_size) {
            float wv = w_in[i];
            float gv = g_in[i];
            float m1p = (p.first_step != 0) ? 0.0f : m1_in[i];
            float m2p = (p.first_step != 0) ? 0.0f : m2_in[i];
            float m1n, m2n;
            float wn = t6_adamw_update_f1(p, wv, gv, m1p, m2p, m1n, m2n);
            w_out[i] = wn;
            m1_out[i] = m1n;
            m2_out[i] = m2n;
        }
    }
}

kernel void t6_grad_accum_add_f32_w64(
    constant T6GradAccumParams &p [[buffer(0)]],
    device const float *a_in [[buffer(1)]],
    device const float *b_in [[buffer(2)]],
    device float *out_buf [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]
) {
    if (p.aligned_vec != 0) {
        uint n4 = p.count >> 2;
        for (uint i = gid; i < n4; i += grid_size) {
            ulong off = (ulong)i * 4u;
            float4 a = *(device const float4 *)(a_in + off);
            float4 b = *(device const float4 *)(b_in + off);
            *(device float4 *)(out_buf + off) = a + b;
        }
        if (gid == 0) {
            for (uint i = n4 * 4u; i < p.count; ++i) {
                out_buf[i] = a_in[i] + b_in[i];
            }
        }
    } else {
        for (uint i = gid; i < p.count; i += grid_size) {
            out_buf[i] = a_in[i] + b_in[i];
        }
    }
}
