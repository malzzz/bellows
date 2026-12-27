// Standalone Metal pilot harness for wave64 sparse-index-list prefill FLASH_ATTN_EXT
// (DK=256, DV=256, F16 K/V, consuming indexer_top_k [K, n_batch] int32 directly).
//
// Modes:
//   --mode audit       : Compile all PSOs, verify threadExecutionWidth==64, report th_max & LDS.
//   --mode adversarial : Run adversarial leak, OOB, NaN-poison, tail-shape, mask/bias/sinks,
//                        Split-KV, and input-immutability checks vs exact FP64 CPU reference.
//   --mode replay      : Replay captured NemoChonk layers (main_d65024 / val_d16384),
//                        verify FP64 accuracy + 0 masked leaks, and run A-B-A GPUEndTime timing
//                        against stock kernel_flash_attn_ext_pf_amd_dk256_kf16_vf16_w64_lg16
//                        and stock kernel_flash_attn_ext_gqa_w64_dk256_q4_kf16_vf16.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "ggml-metal-impl.h"
#include "fa_prefill_sparse_kargs.h"

static inline float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            f = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        uint32_t m = (mant | 0x800000u) >> (uint32_t)(1 - e + 13);
        return (uint16_t)(sign | m);
    }
    uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t m10 = (mant >> 13) + round_bit;
    if (m10 == 0x400u) {
        m10 = 0;
        e++;
        if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | m10);
}

static uint64_t fnv1a_64(const void * data, size_t nbytes) {
    const uint8_t * p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t xorshift32(uint32_t * s) {
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static float rand_uniform(uint32_t * s, float lo, float hi) {
    float u = (float)(xorshift32(s) & 0xFFFFFFu) / 16777216.0f;
    return lo + u * (hi - lo);
}

static bool read_bin(const std::string & path, void * dst, size_t nbytes) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    size_t nr = fread(dst, 1, nbytes, f);
    fclose(f);
    return nr == nbytes;
}

static id<MTLDevice> select_device(void) {
    NSArray<id<MTLDevice>> * devs = MTLCopyAllDevices();
    const char * env_reg = getenv("BELLOWS_GPU_REGISTRY_ID");
    if (env_reg && env_reg[0]) {
        unsigned long long want = strtoull(env_reg, NULL, 0);
        for (id<MTLDevice> d in devs) {
            if (d.registryID == want) return d;
        }
    }
    const char * env_idx = getenv("GGML_METAL_DEVICE_INDEX");
    int idx = env_idx ? atoi(env_idx) : 3;
    if (idx >= 0 && (NSUInteger)idx < devs.count) return devs[(NSUInteger)idx];
    return devs.firstObject;
}

static void check_cb(id<MTLCommandBuffer> cb, const char * tag) {
    if (cb.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "FATAL Metal command buffer failure [%s]: status=%ld error=%s\n",
                tag, (long)cb.status, cb.error ? cb.error.localizedDescription.UTF8String : "none");
        exit(4);
    }
}

static id<MTLBuffer> upload_priv(id<MTLDevice> dev, id<MTLCommandQueue> q, const void * src, size_t nbytes) {
    size_t alloc = nbytes > 0 ? nbytes : 64;
    id<MTLBuffer> stg = [dev newBufferWithLength:alloc options:MTLResourceStorageModeShared];
    if (src && nbytes > 0) memcpy(stg.contents, src, nbytes);
    else memset(stg.contents, 0, alloc);
    id<MTLBuffer> priv = [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:stg sourceOffset:0 toBuffer:priv destinationOffset:0 size:alloc];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check_cb(cb, "upload_priv");
    return priv;
}

static void fill_nan_priv(id<MTLCommandQueue> q, id<MTLBuffer> buf) {
    if (!buf || buf.length == 0) return;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    // 0xFFFFFFFF -> IEEE-754 quiet NaN in FP32, catching any unwritten output or tmp slot.
    [blit fillBuffer:buf range:NSMakeRange(0, buf.length) value:0xFF];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check_cb(cb, "fill_nan_priv");
}

static void download_priv(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> priv, void * dst, size_t nbytes) {
    if (nbytes == 0) return;
    id<MTLBuffer> stg = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv sourceOffset:0 toBuffer:stg destinationOffset:0 size:nbytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check_cb(cb, "download_priv");
    memcpy(dst, stg.contents, nbytes);
}

static id<MTLLibrary> compile_shader(id<MTLDevice> dev, const char * path, const char * header_path, bool math_safe) {
    NSError * err = nil;
    NSString * src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path]
                                               encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        fprintf(stderr, "ERROR reading %s: %s\n", path, err.localizedDescription.UTF8String);
        exit(2);
    }
    if (header_path && [src containsString:@"#include \"fa_prefill_sparse_kargs.h\""]) {
        NSString * hdr = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:header_path]
                                                   encoding:NSUTF8StringEncoding error:&err];
        if (!hdr) {
            fprintf(stderr, "ERROR reading %s: %s\n", header_path, err.localizedDescription.UTF8String);
            exit(2);
        }
        src = [src stringByReplacingOccurrencesOfString:@"#include \"fa_prefill_sparse_kargs.h\"" withString:hdr];
    }
    if ([src containsString:@"#include \"ggml-common.h\""]) {
        NSString * common = [NSString stringWithContentsOfFile:@"bellows-llama/ggml/src/ggml-common.h"
                                                      encoding:NSUTF8StringEncoding error:&err];
        if (!common) {
            fprintf(stderr, "ERROR reading ggml-common.h: %s\n", err.localizedDescription.UTF8String);
            exit(2);
        }
        src = [src stringByReplacingOccurrencesOfString:@"#include \"ggml-common.h\"" withString:common];
    }
    MTLCompileOptions * opts = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = math_safe ? MTLMathModeSafe : MTLMathModeFast;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = !math_safe;
#pragma clang diagnostic pop
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) {
        fprintf(stderr, "ERROR compiling %s: %s\n", path, err.localizedDescription.UTF8String);
        exit(2);
    }
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char * name, MTLFunctionConstantValues * fcv) {
    NSError * err = nil;
    NSString * fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = fcv ? [lib newFunctionWithName:fn_name constantValues:fcv error:&err]
                             : [lib newFunctionWithName:fn_name];
    if (!fn) {
        fprintf(stderr, "ERROR loading function %s: %s\n", name, err ? err.localizedDescription.UTF8String : "not found");
        exit(2);
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "ERROR building PSO %s: %s\n", name, err.localizedDescription.UTF8String);
        exit(2);
    }
    return pso;
}

// Exact FP64 CPU reference for sparse-index-list attention.
// Q layout: [DK, q_head_stride_heads, n_batch, n_stream] F32 (only first n_head_q heads evaluated)
// K, V layout: [DK, n_kv, n_head_kv, n_kv_stream] F16
// topk_idx layout: [n_top_k, n_batch, n_stream] int32
// mask layout (if non-null): [n_kv, ne31, ne32, ne33] F16
// dst layout: [DV, n_head_q, n_batch, n_stream] F64
static void compute_fp64_sparse_ref(
        int dk, int n_batch, int n_head_q, int n_stream,
        int q_head_stride,
        int n_kv, int n_head_kv, int n_kv_stream,
        int n_top_k,
        float scale, float logit_softcap,
        bool has_mask, int ne31, int ne32, int ne33,
        int causal_q_base,
        bool has_sinks,
        const float * q,
        const uint16_t * k,
        const uint16_t * v,
        const uint16_t * mask,
        const float * sinks,
        const int32_t * topk_idx,
        std::vector<double> & out_f64) {
    const int gqa = n_head_q / n_head_kv;
    const int n_kv_batch_div = n_stream / n_kv_stream;
    const size_t total_rows = (size_t)n_stream * (size_t)n_batch;
    out_f64.assign(total_rows * (size_t)n_head_q * (size_t)dk, 0.0);

    double * p_out = out_f64.data();
    dispatch_apply(total_rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t flat_row) {
        const int iq3  = (int)(flat_row / (size_t)n_batch);
        const int iq1  = (int)(flat_row % (size_t)n_batch);
        const int ikv3 = iq3 / n_kv_batch_div;
        const int32_t * pidx = topk_idx + ((size_t)iq3 * (size_t)n_batch + (size_t)iq1) * (size_t)n_top_k;
        const int causal_lim = (causal_q_base >= 0) ? (causal_q_base + iq1) : std::numeric_limits<int>::max();

        std::vector<double> scores((size_t)n_top_k);
        std::vector<int>    valid_idx;
        std::vector<double> valid_mv;
        valid_idx.reserve((size_t)n_top_k);
        valid_mv.reserve((size_t)n_top_k);

        for (int iq2 = 0; iq2 < n_head_q; ++iq2) {
            const int ikv2 = iq2 / gqa;
            const float * qh = q + (((size_t)iq3 * (size_t)n_batch + (size_t)iq1) * (size_t)q_head_stride + (size_t)iq2) * (size_t)dk;
            const uint16_t * kh_base = k + ((size_t)ikv3 * (size_t)n_head_kv + (size_t)ikv2) * (size_t)n_kv * (size_t)dk;
            const uint16_t * vh_base = v + ((size_t)ikv3 * (size_t)n_head_kv + (size_t)ikv2) * (size_t)n_kv * (size_t)dk;
            const uint16_t * mh = nullptr;
            if (has_mask && mask) {
                mh = mask + (((size_t)(iq3 % ne33) * (size_t)ne32 + (size_t)(iq2 % ne32)) * (size_t)ne31 + (size_t)(iq1 % ne31)) * (size_t)n_kv;
            }

            valid_idx.clear();
            valid_mv.clear();
            for (int j = 0; j < n_top_k; ++j) {
                const int i11 = pidx[j];
                if (i11 < 0 || i11 >= n_kv) continue;
                if (has_mask && mh) {
                    const float mv = f16_to_f32(mh[i11]);
                    if (!std::isfinite(mv) || mv <= -1e30f) continue;
                    valid_idx.push_back(i11);
                    valid_mv.push_back((double)mv);
                } else {
                    if (i11 > causal_lim) continue;
                    valid_idx.push_back(i11);
                    valid_mv.push_back(0.0);
                }
            }

            double * oh = p_out + (((size_t)iq3 * (size_t)n_batch + (size_t)iq1) * (size_t)n_head_q + (size_t)iq2) * (size_t)dk;
            const int na = (int)valid_idx.size();
            if (na == 0) {
                for (int d = 0; d < dk; ++d) oh[d] = 0.0;
                continue;
            }

            double max_s = -1e300;
            for (int i = 0; i < na; ++i) {
                const uint16_t * kp = kh_base + (size_t)valid_idx[i] * (size_t)dk;
                double dot = 0.0;
                for (int d = 0; d < dk; ++d) {
                    dot += (double)qh[d] * (double)f16_to_f32(kp[d]);
                }
                double s = dot * (double)scale;
                if (logit_softcap != 0.0f) {
                    s = (double)logit_softcap * std::tanh(s);
                }
                s += valid_mv[i];
                scores[i] = s;
                if (s > max_s) max_s = s;
            }
            if (has_sinks && sinks) {
                if ((double)sinks[iq2] > max_s) max_s = (double)sinks[iq2];
            }

            double sum_p = 0.0;
            for (int i = 0; i < na; ++i) {
                double p = std::exp(scores[i] - max_s);
                scores[i] = p;
                sum_p += p;
            }
            if (has_sinks && sinks) {
                sum_p += std::exp((double)sinks[iq2] - max_s);
            }
            double inv_sum = sum_p > 0.0 ? (1.0 / sum_p) : 0.0;

            for (int d = 0; d < dk; ++d) oh[d] = 0.0;
            for (int i = 0; i < na; ++i) {
                const double w = scores[i] * inv_sum;
                const uint16_t * vp = vh_base + (size_t)valid_idx[i] * (size_t)dk;
                for (int d = 0; d < dk; ++d) {
                    oh[d] += w * (double)f16_to_f32(vp[d]);
                }
            }
        }
    });
}

// Byte-strided FP64 reference matching arbitrary fa_prefill_sparse_kargs strides.
static void compute_fp64_sparse_ref_strided(
        const fa_prefill_sparse_kargs & ka,
        const uint8_t * q,
        const uint8_t * k,
        const uint8_t * v,
        const uint8_t * mask,
        const float * sinks,
        const uint8_t * topk_idx,
        std::vector<double> & out_f64) {
    const int dk = 256;
    const int64_t nrows = (int64_t)ka.ne1 * (int64_t)ka.ne2 * (int64_t)ka.ne3;
    out_f64.assign((size_t)nrows * (size_t)dk, 0.0);
    for (int iq3 = 0; iq3 < ka.ne03; ++iq3) {
        const int ikv3 = iq3 / ka.n_kv_batch_div;
        for (int iq1 = 0; iq1 < ka.ne01; ++iq1) {
            const int32_t * pidx = (const int32_t *)(topk_idx + (uint64_t)iq1 * ka.nbk1 + (uint64_t)iq3 * ka.nbk2);
            const int causal_lim = (ka.causal_q_base >= 0) ? (ka.causal_q_base + iq1) : std::numeric_limits<int>::max();
            for (int iq2 = 0; iq2 < ka.ne02; ++iq2) {
                const int ikv2 = iq2 / ka.gqa;
                const float * qh = (const float *)(q + (uint64_t)iq1 * ka.nb01 + (uint64_t)iq2 * ka.nb02 + (uint64_t)iq3 * ka.nb03);
                const uint8_t * kp = k + (uint64_t)ikv2 * ka.nb12 + (uint64_t)ikv3 * ka.nb13;
                const uint8_t * vp = v + (uint64_t)ikv2 * ka.nb22 + (uint64_t)ikv3 * ka.nb23;
                const uint16_t * mh = (ka.has_mask && mask)
                    ? (const uint16_t *)(mask + (uint64_t)(iq1 % ka.ne31) * ka.nb31
                                              + (uint64_t)(iq2 % ka.ne32) * ka.nb32
                                              + (uint64_t)(iq3 % ka.ne33) * ka.nb33)
                    : nullptr;
                std::vector<int> valid_idx;
                std::vector<double> valid_mv;
                for (int j = 0; j < ka.n_top_k; ++j) {
                    const int i11 = pidx[j];
                    if (i11 < 0 || i11 >= ka.ne11) continue;
                    if (ka.has_mask && mh) {
                        const float mv = f16_to_f32(mh[i11]);
                        if (!std::isfinite(mv) || mv <= -1e30f) continue;
                        valid_idx.push_back(i11);
                        valid_mv.push_back((double)mv);
                    } else {
                        if (i11 > causal_lim) continue;
                        valid_idx.push_back(i11);
                        valid_mv.push_back(0.0);
                    }
                }
                const int64_t rid = (int64_t)iq3 * ka.ne2 * ka.ne1 + iq2 + (int64_t)iq1 * ka.ne1;
                double * oh = out_f64.data() + (size_t)rid * (size_t)dk;
                const int na = (int)valid_idx.size();
                if (na == 0) continue;
                std::vector<double> scores((size_t)na);
                double max_s = -1e300;
                for (int i = 0; i < na; ++i) {
                    const uint16_t * kr = (const uint16_t *)(kp + (uint64_t)valid_idx[i] * ka.nb11);
                    double dot = 0.0;
                    for (int d = 0; d < dk; ++d) dot += (double)qh[d] * (double)f16_to_f32(kr[d]);
                    double s = dot * (double)ka.scale;
                    if (ka.logit_softcap != 0.0f) s = (double)ka.logit_softcap * std::tanh(s);
                    s += valid_mv[i];
                    scores[i] = s;
                    if (s > max_s) max_s = s;
                }
                if (ka.has_sinks && sinks && (double)sinks[iq2] > max_s) max_s = (double)sinks[iq2];
                double sum_p = 0.0;
                for (int i = 0; i < na; ++i) { scores[i] = std::exp(scores[i] - max_s); sum_p += scores[i]; }
                if (ka.has_sinks && sinks) sum_p += std::exp((double)sinks[iq2] - max_s);
                double inv = sum_p > 0.0 ? (1.0 / sum_p) : 0.0;
                for (int i = 0; i < na; ++i) {
                    const double w = scores[i] * inv;
                    const uint16_t * vr = (const uint16_t *)(vp + (uint64_t)valid_idx[i] * ka.nb21);
                    for (int d = 0; d < dk; ++d) oh[d] += w * (double)f16_to_f32(vr[d]);
                }
            }
        }
    }
}

// Exact FP64 reference directly from dense F16 mask (to cross-verify stock_mask.bin vs stock_ids.bin)
static void compute_fp64_mask_ref(
        int dk, int n_batch, int n_head_q, int q_head_stride,
        int n_kv, float scale,
        const float * q,
        const uint16_t * k,
        const uint16_t * v,
        const uint16_t * dense_mask,
        std::vector<double> & out_f64) {
    out_f64.assign((size_t)n_batch * (size_t)n_head_q * (size_t)dk, 0.0);
    double * p_out = out_f64.data();
    dispatch_apply((size_t)n_batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t qi) {
        const int iq1 = (int)qi;
        const uint16_t * mr = dense_mask + (size_t)iq1 * (size_t)n_kv;
        std::vector<int> active;
        std::vector<double> mvals;
        active.reserve(2048);
        mvals.reserve(2048);
        for (int kv = 0; kv < n_kv; ++kv) {
            float mv = f16_to_f32(mr[kv]);
            if (std::isfinite(mv) && mv > -1e30f) {
                active.push_back(kv);
                mvals.push_back((double)mv);
            }
        }
        const int na = (int)active.size();
        std::vector<double> scores((size_t)na);
        for (int h = 0; h < n_head_q; ++h) {
            const float * qh = q + ((size_t)iq1 * (size_t)q_head_stride + (size_t)h) * (size_t)dk;
            double * oh = p_out + ((size_t)iq1 * (size_t)n_head_q + (size_t)h) * (size_t)dk;
            if (na == 0) continue;
            double max_s = -1e300;
            for (int i = 0; i < na; ++i) {
                const uint16_t * kp = k + (size_t)active[i] * (size_t)dk;
                double dot = 0.0;
                for (int d = 0; d < dk; ++d) dot += (double)qh[d] * (double)f16_to_f32(kp[d]);
                double s = dot * (double)scale + mvals[i];
                scores[i] = s;
                if (s > max_s) max_s = s;
            }
            double sum_p = 0.0;
            for (int i = 0; i < na; ++i) {
                double p = std::exp(scores[i] - max_s);
                scores[i] = p;
                sum_p += p;
            }
            double inv = sum_p > 0.0 ? (1.0 / sum_p) : 0.0;
            for (int i = 0; i < na; ++i) {
                const double w = scores[i] * inv;
                const uint16_t * vp = v + (size_t)active[i] * (size_t)dk;
                for (int d = 0; d < dk; ++d) oh[d] += w * (double)f16_to_f32(vp[d]);
            }
        }
    });
}

struct ErrorStats {
    double rel_l2 = 0.0;
    double nmse = 0.0;
    double max_abs = 0.0;
    double worst_row_rel_l2 = 0.0;
    int    nan_inf_count = 0;
};

static ErrorStats compare_f32_vs_f64(const float * got, const double * ref, int nrows, int dk) {
    ErrorStats st;
    double tot_sse = 0.0, tot_ssr = 0.0;
    for (int r = 0; r < nrows; ++r) {
        double rsse = 0.0, rssr = 0.0;
        for (int d = 0; d < dk; ++d) {
            const float gf = got[(size_t)r * dk + d];
            const double rf = ref[(size_t)r * dk + d];
            if (!std::isfinite(gf)) {
                st.nan_inf_count++;
                continue;
            }
            double diff = (double)gf - rf;
            rsse += diff * diff;
            rssr += rf * rf;
            if (std::fabs(diff) > st.max_abs) st.max_abs = std::fabs(diff);
        }
        tot_sse += rsse;
        tot_ssr += rssr;
        double rrel = rssr > 1e-24 ? std::sqrt(rsse / rssr) : std::sqrt(rsse);
        if (rrel > st.worst_row_rel_l2) st.worst_row_rel_l2 = rrel;
    }
    st.nmse   = tot_ssr > 1e-24 ? (tot_sse / tot_ssr) : tot_sse;
    st.rel_l2 = std::sqrt(st.nmse);
    return st;
}

static double compare_f64_vs_f64_max_abs(const std::vector<double> & a, const std::vector<double> & b) {
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double time_block(id<MTLCommandQueue> q, int warmup, int reps, void (^encode_one)(id<MTLComputeCommandEncoder>)) {
    for (int w = 0; w < warmup; ++w) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_one(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        check_cb(cb, "time_block_warmup");
    }
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    for (int r = 0; r < reps; ++r) {
        encode_one(enc);
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    check_cb(cb, "time_block_measure");
    return ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0) / (double)reps;
}

struct VariantDesc {
    const char * name;
    int bq;
    int nt;
    bool fp32_qk;
};

static const VariantDesc kVariants[] = {
    { "kernel_fa_sp_1w_q4_k8_f32",     4,  64, true  },
    { "kernel_fa_sp_1w_q4_k8_f16",     4,  64, false },
    { "kernel_fa_sp_1w_q4_k16_f32",    4,  64, true  },
    { "kernel_fa_sp_1w_q4_k16_f16",    4,  64, false },
    { "kernel_fa_sp_2w_q4_k8_f32",     4, 128, true  },
    { "kernel_fa_sp_2w_q4_k8_f16",     4, 128, false },
    { "kernel_fa_sp_2w_q4_k16_f32",    4, 128, true  },
    { "kernel_fa_sp_2w_q4_k16_f16",    4, 128, false },
    { "kernel_fa_sp_2w_q4_k16_sh_f32", 4, 128, true  },
    { "kernel_fa_sp_2w_q4_k16_sh_f16", 4, 128, false },
    { "kernel_fa_sp_4w_q16_k16_f32",  16, 256, true  },
    { "kernel_fa_sp_4w_q16_k16_f16",  16, 256, false },
};
static constexpr int kNumVariants = (int)(sizeof(kVariants) / sizeof(kVariants[0]));

static void encode_candidate(
        id<MTLComputeCommandEncoder> enc,
        id<MTLComputePipelineState> pso,
        id<MTLComputePipelineState> pso_red,
        const VariantDesc & vd,
        const fa_prefill_sparse_kargs & kargs,
        id<MTLBuffer> bq, id<MTLBuffer> bk, id<MTLBuffer> bv,
        id<MTLBuffer> bmask, id<MTLBuffer> bsinks, id<MTLBuffer> bidx,
        id<MTLBuffer> btmp, id<MTLBuffer> bdst) {
    id<MTLBuffer> out_buf = (kargs.nwg > 1) ? btmp : bdst;
    [enc setComputePipelineState:pso];
    [enc setBytes:&kargs length:sizeof(kargs) atIndex:0];
    [enc setBuffer:bq     offset:0 atIndex:1];
    [enc setBuffer:bk     offset:0 atIndex:2];
    [enc setBuffer:bv     offset:0 atIndex:3];
    [enc setBuffer:bmask  offset:0 atIndex:4];
    [enc setBuffer:bsinks offset:0 atIndex:5];
    [enc setBuffer:bidx   offset:0 atIndex:6];
    [enc setBuffer:out_buf offset:0 atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(kargs.ne01 * kargs.n_q_tiles),
                                          (NSUInteger)kargs.ne12,
                                          (NSUInteger)(kargs.ne03 * kargs.nwg))
        threadsPerThreadgroup:MTLSizeMake((NSUInteger)vd.nt, 1, 1)];

    if (kargs.nwg > 1) {
        fa_prefill_sparse_reduce_kargs rargs = {
            .nrows = (int64_t)kargs.ne1 * (int64_t)kargs.ne2 * (int64_t)kargs.ne3,
            .nwg   = kargs.nwg,
            .dv    = 256,
        };
        [enc setComputePipelineState:pso_red];
        [enc setBytes:&rargs length:sizeof(rargs) atIndex:0];
        [enc setBuffer:btmp offset:0 atIndex:1];
        [enc setBuffer:bdst offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)rargs.nrows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
}

static id<MTLComputePipelineState> make_sp_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char * name, bool per_head_mask) {
    MTLFunctionConstantValues * fcv = [MTLFunctionConstantValues new];
    bool phm = per_head_mask;
    [fcv setConstantValue:&phm type:MTLDataTypeBool atIndex:0];
    return make_pso(dev, lib, name, fcv);
}

static int run_audit(id<MTLDevice> dev, id<MTLLibrary> lib_sp, id<MTLLibrary> lib_faw, id<MTLLibrary> lib_dec) {
    bool all_ok = true;
    printf("{\"mode\":\"audit\",\"registry_id\":\"0x%016llx\",\"device_name\":\"%s\",\"psos\":[",
           (unsigned long long)dev.registryID, dev.name.UTF8String);

    bool first = true;
    auto emit_pso = [&](const char * name, id<MTLComputePipelineState> pso, int req_nt) {
        if (!first) printf(",");
        first = false;
        NSUInteger th_max = pso.maxTotalThreadsPerThreadgroup;
        NSUInteger th_w   = pso.threadExecutionWidth;
        NSUInteger lds    = pso.staticThreadgroupMemoryLength;
        bool ok = (th_w == 64) && ((int)th_max >= req_nt);
        if (!ok) all_ok = false;
        printf("{\"name\":\"%s\",\"th_max\":%lu,\"th_width\":%lu,\"static_lds\":%lu,\"req_nt\":%d,\"ok\":%s}",
               name, (unsigned long)th_max, (unsigned long)th_w, (unsigned long)lds, req_nt, ok ? "true" : "false");
    };

    for (int i = 0; i < kNumVariants; ++i) {
        id<MTLComputePipelineState> pso = make_sp_pso(dev, lib_sp, kVariants[i].name, false);
        emit_pso(kVariants[i].name, pso, kVariants[i].nt);
    }
    emit_pso("kernel_fa_prefill_sparse_reduce_w64", make_pso(dev, lib_sp, "kernel_fa_prefill_sparse_reduce_w64", nil), 64);
    emit_pso("kernel_fa_prefill_sparse_skel_load_dk256", make_pso(dev, lib_sp, "kernel_fa_prefill_sparse_skel_load_dk256", nil), 128);

    if (lib_faw) {
        MTLFunctionConstantValues * fcv = [MTLFunctionConstantValues new];
        bool bfalse = false;
        [fcv setConstantValue:&bfalse type:MTLDataTypeBool atIndex:FC_FLASH_ATTN_EXT_AMD + 0];
        emit_pso("stock_pf_w64_dk256_lg16",
                 make_pso(dev, lib_faw, "kernel_flash_attn_ext_pf_amd_dk256_kf16_vf16_w64_lg16", fcv), 256);
    }
    if (lib_dec) {
        MTLFunctionConstantValues * fcv = [MTLFunctionConstantValues new];
        bool bfalse = false;
        [fcv setConstantValue:&bfalse type:MTLDataTypeBool atIndex:FC_FLASH_ATTN_EXT_AMD + 0];
        emit_pso("stock_dec_w64_dk256_q4",
                 make_pso(dev, lib_dec, "kernel_flash_attn_ext_gqa_w64_dk256_q4_kf16_vf16", fcv), 128);
    }
    printf("],\"ok\":%s}\n", all_ok ? "true" : "false");
    return all_ok ? 0 : 1;
}

struct AdvCaseResult {
    std::string case_name;
    std::string variant;
    int nwg;
    bool passed;
    ErrorStats err;
    bool inputs_immutable;
    std::string detail;
};

static int run_adversarial(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLLibrary> lib_sp) {
    id<MTLComputePipelineState> psos[kNumVariants];
    id<MTLComputePipelineState> psos_phm[kNumVariants];
    for (int i = 0; i < kNumVariants; ++i) {
        psos[i]     = make_sp_pso(dev, lib_sp, kVariants[i].name, false);
        psos_phm[i] = make_sp_pso(dev, lib_sp, kVariants[i].name, true);
    }
    id<MTLComputePipelineState> pso_red = make_pso(dev, lib_sp, "kernel_fa_prefill_sparse_reduce_w64", nil);

    std::vector<AdvCaseResult> results;
    bool all_pass = true;
    const int dk = 256;
    const uint16_t hzero = f32_to_f16(0.0f);
    const uint16_t hninf = f32_to_f16(-INFINITY);
    const uint16_t hnan  = 0x7E00u;

    auto run_one = [&](const std::string & cname,
                       int n_batch, int n_head_q, int n_head_kv, int n_stream, int n_kv_stream,
                       int n_kv, int n_top_k, float scale, float softcap,
                       bool has_mask, int ne31, int ne32, int ne33,
                       int causal_q_base, bool has_sinks,
                       const std::vector<float> & q,
                       const std::vector<uint16_t> & k,
                       const std::vector<uint16_t> & v,
                       const std::vector<uint16_t> & mask,
                       const std::vector<float> & sinks,
                       const std::vector<int32_t> & idx,
                       const std::vector<int> & variants_to_test,
                       const std::vector<int> & nwgs_to_test,
                       double max_rel_l2_f32, double max_rel_l2_f16,
                       bool check_immut) {
        std::vector<double> ref;
        compute_fp64_sparse_ref(
            dk, n_batch, n_head_q, n_stream, n_head_q,
            n_kv, n_head_kv, n_kv_stream, n_top_k,
            scale, softcap, has_mask, ne31, ne32, ne33,
            causal_q_base, has_sinks,
            q.data(), k.data(), v.data(),
            has_mask ? mask.data() : nullptr,
            has_sinks ? sinks.data() : nullptr,
            idx.data(), ref);

        id<MTLBuffer> bq = upload_priv(dev, queue, q.data(), q.size() * sizeof(float));
        id<MTLBuffer> bk = upload_priv(dev, queue, k.data(), k.size() * sizeof(uint16_t));
        id<MTLBuffer> bv = upload_priv(dev, queue, v.data(), v.size() * sizeof(uint16_t));
        id<MTLBuffer> bm = upload_priv(dev, queue, mask.empty() ? nullptr : mask.data(), mask.size() * sizeof(uint16_t));
        id<MTLBuffer> bs = upload_priv(dev, queue, sinks.empty() ? nullptr : sinks.data(), sinks.size() * sizeof(float));
        id<MTLBuffer> bi = upload_priv(dev, queue, idx.data(), idx.size() * sizeof(int32_t));

        uint64_t hq0 = check_immut ? fnv1a_64(q.data(), q.size() * sizeof(float)) : 0;
        uint64_t hk0 = check_immut ? fnv1a_64(k.data(), k.size() * sizeof(uint16_t)) : 0;
        uint64_t hv0 = check_immut ? fnv1a_64(v.data(), v.size() * sizeof(uint16_t)) : 0;
        uint64_t hi0 = check_immut ? fnv1a_64(idx.data(), idx.size() * sizeof(int32_t)) : 0;

        const int nrows = n_batch * n_head_q * n_stream;
        const size_t dst_bytes = (size_t)nrows * dk * sizeof(float);
        id<MTLBuffer> bdst = upload_priv(dev, queue, nullptr, dst_bytes);
        int max_nwg = 1;
        for (int w : nwgs_to_test) if (w > max_nwg) max_nwg = w;
        const size_t tmp_bytes = (size_t)nrows * (size_t)max_nwg * (size_t)(dk + 2) * sizeof(float);
        id<MTLBuffer> btmp = upload_priv(dev, queue, nullptr, tmp_bytes);

        std::vector<float> got((size_t)nrows * dk, 0.0f);

        for (int vi : variants_to_test) {
            const VariantDesc & vd = kVariants[vi];
            for (int nwg : nwgs_to_test) {
                const int gqa = n_head_q / n_head_kv;
                fa_prefill_sparse_kargs ka;
                memset(&ka, 0, sizeof(ka));
                ka.nb01 = (uint64_t)n_head_q * dk * sizeof(float);
                ka.nb02 = (uint64_t)dk * sizeof(float);
                ka.nb03 = (uint64_t)n_batch * ka.nb01;
                ka.nb11 = (uint64_t)dk * sizeof(uint16_t);
                ka.nb12 = (uint64_t)n_kv * ka.nb11;
                ka.nb13 = (uint64_t)n_head_kv * ka.nb12;
                ka.nb21 = ka.nb11;
                ka.nb22 = ka.nb12;
                ka.nb23 = ka.nb13;
                ka.nb31 = (uint64_t)n_kv * sizeof(uint16_t);
                ka.nb32 = (uint64_t)ne31 * ka.nb31;
                ka.nb33 = (uint64_t)ne32 * ka.nb32;
                ka.nbk1 = (uint64_t)n_top_k * sizeof(int32_t);
                ka.nbk2 = (uint64_t)n_batch * ka.nbk1;
                ka.ne01 = n_batch;
                ka.ne02 = n_head_q;
                ka.ne03 = n_stream;
                ka.ne11 = n_kv;
                ka.ne12 = n_head_kv;
                ka.ne13 = n_kv_stream;
                ka.ne31 = ne31;
                ka.ne32 = ne32;
                ka.ne33 = ne33;
                ka.n_top_k = n_top_k;
                ka.ne1 = n_head_q;
                ka.ne2 = n_batch;
                ka.ne3 = n_stream;
                ka.gqa = gqa;
                ka.n_kv_batch_div = n_stream / n_kv_stream;
                ka.n_q_tiles = (gqa + vd.bq - 1) / vd.bq;
                ka.nwg = nwg;
                ka.has_mask = has_mask ? 1 : 0;
                ka.causal_q_base = causal_q_base;
                ka.has_sinks = has_sinks ? 1 : 0;
                ka.scale = scale;
                ka.logit_softcap = softcap;

                fill_nan_priv(queue, bdst);
                if (nwg > 1) {
                    fill_nan_priv(queue, btmp);
                }

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                id<MTLComputePipelineState> use_pso = (has_mask && ne32 > 1) ? psos_phm[vi] : psos[vi];
                encode_candidate(enc, use_pso, pso_red, vd, ka, bq, bk, bv, bm, bs, bi, btmp, bdst);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                check_cb(cb, cname.c_str());

                download_priv(dev, queue, bdst, got.data(), dst_bytes);
                ErrorStats est = compare_f32_vs_f64(got.data(), ref.data(), nrows, dk);

                bool immut_ok = true;
                if (check_immut) {
                    std::vector<float> q2(q.size());
                    std::vector<uint16_t> k2(k.size()), v2(v.size());
                    std::vector<int32_t> i2(idx.size());
                    download_priv(dev, queue, bq, q2.data(), q2.size() * sizeof(float));
                    download_priv(dev, queue, bk, k2.data(), k2.size() * sizeof(uint16_t));
                    download_priv(dev, queue, bv, v2.data(), v2.size() * sizeof(uint16_t));
                    download_priv(dev, queue, bi, i2.data(), i2.size() * sizeof(int32_t));
                    immut_ok = (fnv1a_64(q2.data(), q2.size() * sizeof(float)) == hq0) &&
                               (fnv1a_64(k2.data(), k2.size() * sizeof(uint16_t)) == hk0) &&
                               (fnv1a_64(v2.data(), v2.size() * sizeof(uint16_t)) == hv0) &&
                               (fnv1a_64(i2.data(), i2.size() * sizeof(int32_t)) == hi0);
                }

                const double tol = vd.fp32_qk ? max_rel_l2_f32 : max_rel_l2_f16;
                bool ok = (est.nan_inf_count == 0) && (est.rel_l2 <= tol) && immut_ok;
                if (!ok) all_pass = false;

                AdvCaseResult r;
                r.case_name = cname;
                r.variant = vd.name;
                r.nwg = nwg;
                r.passed = ok;
                r.err = est;
                r.inputs_immutable = immut_ok;
                results.push_back(r);
            }
        }
    };

    const std::vector<int> all_v = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    const float sc = 1.0f / sqrtf((float)dk);
    uint32_t rng = 0xC0FFEE42u;

    // 1. adv_causal_poison: future keys (idx > causal_q_base + iq1) contain huge poison (+500 K, +1000 V)
    //    AND NaN in half of future rows, and are placed directly inside topk_idx!
    {
        const int nb = 17, nh = 4, nkv = 256, ntk = 64, cbase = 100;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -1.5f, 1.5f);
        for (int kv = 0; kv < nkv; ++kv) {
            for (int d = 0; d < dk; ++d) {
                if (kv > cbase + nb - 1) {
                    k[(size_t)kv * dk + d] = (kv & 1) ? hnan : f32_to_f16(500.0f);
                    v[(size_t)kv * dk + d] = (kv & 1) ? hnan : f32_to_f16(1000.0f);
                } else {
                    k[(size_t)kv * dk + d] = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
                    v[(size_t)kv * dk + d] = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
                }
            }
        }
        // Also poison strictly future positions per row (cbase + r + 1 .. nkv - 1)
        for (int r = 0; r < nb; ++r) {
            for (int j = 0; j < ntk; ++j) {
                if (j % 3 == 0) {
                    idx[(size_t)r * ntk + j] = cbase + r + 1 + (j % (nkv - cbase - r - 1));
                } else {
                    idx[(size_t)r * ntk + j] = (j * 5 + r) % (cbase + r + 1);
                }
            }
        }
        run_one("adv_causal_poison", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                false, nb, 1, 1, cbase, false, q, k, v, {}, {}, idx,
                all_v, {1, 4}, 2e-4, 2e-3, true);
    }

    // 2. adv_mask_poison_multislot: base mask has non-contiguous masked (-inf) and NaN cells BEFORE q_pos,
    //    plus finite additive mask biases [-1.5, +1.5], plus +1000/NaN KV poison at masked positions!
    {
        const int nb = 13, nh = 4, nkv = 200, ntk = 50;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk), m((size_t)nb * nkv);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -1.2f, 1.2f);
        for (int kv = 0; kv < nkv; ++kv) {
            bool poison_slot = (kv % 5 == 0);
            for (int d = 0; d < dk; ++d) {
                k[(size_t)kv * dk + d] = poison_slot ? ((kv & 1) ? hnan : f32_to_f16(400.0f)) : f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
                v[(size_t)kv * dk + d] = poison_slot ? ((kv & 1) ? hnan : f32_to_f16(900.0f)) : f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
            }
        }
        for (int r = 0; r < nb; ++r) {
            for (int kv = 0; kv < nkv; ++kv) {
                if (kv % 5 == 0) m[(size_t)r * nkv + kv] = (kv % 10 == 0) ? hninf : hnan;
                else m[(size_t)r * nkv + kv] = f32_to_f16(rand_uniform(&rng, -1.5f, 1.5f));
            }
            for (int j = 0; j < ntk; ++j) {
                idx[(size_t)r * ntk + j] = (j * 3 + r * 7) % nkv;
            }
        }
        run_one("adv_mask_poison_multislot", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                true, nb, 1, 1, -1, false, q, k, v, m, {}, idx,
                all_v, {1, 4}, 2e-4, 2e-3, false);
    }

    // 3. adv_oob_neg_indices: -1, -999999, n_kv, n_kv+500, INT32_MAX interleaved BEFORE valid indices
    {
        const int nb = 9, nh = 4, nkv = 128, ntk = 37;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -1.0f, 1.0f);
        for (auto & x : k) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (auto & x : v) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        const int32_t bads[] = { -1, -999999, nkv, nkv + 500, 2147483647 };
        for (int r = 0; r < nb; ++r) {
            for (int j = 0; j < ntk; ++j) {
                if (j < 16 && (j % 2 == 0)) idx[(size_t)r * ntk + j] = bads[(j / 2 + r) % 5];
                else if (j >= 16 && j < 24) idx[(size_t)r * ntk + j] = -1; // entire middle tile masked!
                else idx[(size_t)r * ntk + j] = (j * 7 + r * 3) % nkv;
            }
        }
        run_one("adv_oob_neg_indices", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                false, nb, 1, 1, -1, false, q, k, v, {}, {}, idx,
                all_v, {1, 4}, 2e-4, 2e-3, false);
    }

    // 4. adv_all_masked_row: some rows have 100% masked/negative indices -> must output exact 0.0, zero NaN
    {
        const int nb = 8, nh = 4, nkv = 64, ntk = 24;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk), m((size_t)nb * nkv, hzero);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -1.0f, 1.0f);
        for (auto & x : k) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (auto & x : v) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (int r = 0; r < nb; ++r) {
            for (int j = 0; j < ntk; ++j) {
                if (r % 2 == 0) {
                    idx[(size_t)r * ntk + j] = (r == 0) ? -1 : (j % nkv);
                    if (r != 0) m[(size_t)r * nkv + (j % nkv)] = hninf;
                } else {
                    idx[(size_t)r * ntk + j] = (j * 3 + r) % nkv;
                }
            }
        }
        run_one("adv_all_masked_row", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                true, nb, 1, 1, -1, false, q, k, v, m, {}, idx,
                all_v, {1, 4}, 2e-4, 2e-3, false);
    }

    // 5. adv_tail_gqa_stream: odd GQA=5 (partial last tile!), n_head_kv=2, n_stream=2, odd K=19, softcap + sinks
    {
        const int nb = 7, nh_kv = 2, gqa = 5, nh = nh_kv * gqa, ns = 2, nkv = 97, ntk = 19;
        std::vector<float> q((size_t)ns * nb * nh * dk);
        std::vector<uint16_t> k((size_t)ns * nh_kv * nkv * dk), v((size_t)ns * nh_kv * nkv * dk);
        std::vector<float> sinks((size_t)nh);
        std::vector<int32_t> idx((size_t)ns * nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -2.0f, 2.0f);
        for (auto & x : k) x = f32_to_f16(rand_uniform(&rng, -2.0f, 2.0f));
        for (auto & x : v) x = f32_to_f16(rand_uniform(&rng, -2.0f, 2.0f));
        for (int h = 0; h < nh; ++h) sinks[h] = rand_uniform(&rng, -1.0f, 2.0f);
        for (int st = 0; st < ns; ++st) {
            for (int r = 0; r < nb; ++r) {
                for (int j = 0; j < ntk; ++j) {
                    idx[((size_t)st * nb + r) * ntk + j] = (j * 5 + r * 3 + st * 11) % nkv;
                }
            }
        }
        const float softcap = 30.0f;
        run_one("adv_tail_gqa_stream_sinks_softcap", nb, nh, nh_kv, ns, ns, nkv, ntk, sc / softcap, softcap,
                false, nb, 1, ns, 50, true, q, k, v, {}, sinks, idx,
                all_v, {1, 2, 4}, 3e-4, 3e-3, false);
    }

    // 6. adv_per_head_mask_nan_poison: ne32 == n_head_q (>1) with NaN in KV at per-head masked rows!
    {
        const int nb = 5, nh = 4, nkv = 80, ntk = 25;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk), m((size_t)nh * nb * nkv, hzero);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -1.0f, 1.0f);
        for (int kv = 0; kv < nkv; ++kv) {
            bool is_head0_poison = (kv == 11 || kv == 33);
            for (int d = 0; d < dk; ++d) {
                k[(size_t)kv * dk + d] = is_head0_poison ? hnan : f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
                v[(size_t)kv * dk + d] = is_head0_poison ? hnan : f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
            }
        }
        for (int h = 0; h < nh; ++h) {
            for (int r = 0; r < nb; ++r) {
                for (int kv = 0; kv < nkv; ++kv) {
                    if (kv == 11) {
                        m[((size_t)h * nb + r) * nkv + kv] = hninf;
                    } else if (kv == 33) {
                        m[((size_t)h * nb + r) * nkv + kv] = 0x7C00u; // +INFINITY
                    } else if ((kv + h) % 4 == 0) {
                        m[((size_t)h * nb + r) * nkv + kv] = hninf;
                    } else {
                        m[((size_t)h * nb + r) * nkv + kv] = f32_to_f16(0.25f * (float)h);
                    }
                }
            }
        }
        for (int r = 0; r < nb; ++r) {
            for (int j = 0; j < ntk; ++j) idx[(size_t)r * ntk + j] = (j * 3 + r) % nkv;
        }
        run_one("adv_per_head_mask_nan_poison", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                true, nb, nh, 1, -1, false, q, k, v, m, {}, idx,
                all_v, {1, 2}, 2e-4, 2e-3, false);
    }

    // 7. adv_large_magnitude: NemoChonk-like + extra-large |Q|<=14, |K|<=16, |V|<=30
    {
        const int nb = 8, nh = 16, nkv = 256, ntk = 128;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -10.0f, 10.0f);
        for (auto & x : k) x = f32_to_f16(rand_uniform(&rng, -12.0f, 12.0f));
        for (auto & x : v) x = f32_to_f16(rand_uniform(&rng, -25.0f, 25.0f));
        for (int r = 0; r < nb; ++r) {
            for (int j = 0; j < ntk; ++j) idx[(size_t)r * ntk + j] = (j * 2 + (r & 1)) % nkv;
        }
        run_one("adv_large_magnitude_16h", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                false, nb, 1, 1, 240, false, q, k, v, {}, {}, idx,
                all_v, {1, 4, 8}, 3e-4, 2e-2, false);
    }

    // 8. adv_empty_and_singleton_k: boundary K=0 and K=1 with n_batch=1 (decode boundary) and nwg=1,4
    {
        const int nb = 1, nh = 4, nkv = 32;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk);
        for (auto & x : q) x = rand_uniform(&rng, -1.0f, 1.0f);
        for (auto & x : k) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (auto & x : v) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        std::vector<int32_t> idx0;
        run_one("adv_empty_k0_b1", nb, nh, 1, 1, 1, nkv, 0, sc, 0.0f,
                false, nb, 1, 1, 10, false, q, k, v, {}, {}, idx0,
                all_v, {1, 4}, 1e-6, 1e-6, false);
        std::vector<int32_t> idx1 = { 7 };
        run_one("adv_singleton_k1_b1", nb, nh, 1, 1, 1, nkv, 1, sc, 0.0f,
                false, nb, 1, 1, 10, false, q, k, v, {}, {}, idx1,
                all_v, {1, 4}, 2e-4, 2e-3, false);
    }

    // Helper for byte-strided adversarial cases (non-contiguous strides, broadcast streams/masks)
    auto run_strided = [&](const std::string & cname, fa_prefill_sparse_kargs ka_base, bool per_head_mask,
                           const std::vector<uint8_t> & qb, const std::vector<uint8_t> & kb,
                           const std::vector<uint8_t> & vb, const std::vector<uint8_t> & mb,
                           const std::vector<float> & sinks, const std::vector<uint8_t> & ib,
                           const std::vector<int> & variants_to_test, const std::vector<int> & nwgs_to_test,
                           double max_rel_l2_f32, double max_rel_l2_f16) {
        std::vector<double> ref;
        compute_fp64_sparse_ref_strided(
            ka_base, qb.data(), kb.data(), vb.data(),
            mb.empty() ? nullptr : mb.data(),
            sinks.empty() ? nullptr : sinks.data(),
            ib.data(), ref);

        id<MTLBuffer> bq = upload_priv(dev, queue, qb.data(), qb.size());
        id<MTLBuffer> bk = upload_priv(dev, queue, kb.data(), kb.size());
        id<MTLBuffer> bv = upload_priv(dev, queue, vb.data(), vb.size());
        id<MTLBuffer> bm = upload_priv(dev, queue, mb.empty() ? nullptr : mb.data(), mb.size());
        id<MTLBuffer> bs = upload_priv(dev, queue, sinks.empty() ? nullptr : sinks.data(), sinks.size() * sizeof(float));
        id<MTLBuffer> bi = upload_priv(dev, queue, ib.data(), ib.size());

        const int nrows = ka_base.ne1 * ka_base.ne2 * ka_base.ne3;
        const size_t dst_bytes = (size_t)nrows * dk * sizeof(float);
        int max_nwg = 1;
        for (int w : nwgs_to_test) if (w > max_nwg) max_nwg = w;
        const size_t tmp_bytes = (size_t)nrows * (size_t)max_nwg * (size_t)(dk + 2) * sizeof(float);
        id<MTLBuffer> bdst = upload_priv(dev, queue, nullptr, dst_bytes);
        id<MTLBuffer> btmp = upload_priv(dev, queue, nullptr, tmp_bytes);
        std::vector<float> got((size_t)nrows * dk, 0.0f);

        for (int vi : variants_to_test) {
            const VariantDesc & vd = kVariants[vi];
            for (int nwg : nwgs_to_test) {
                fa_prefill_sparse_kargs ka = ka_base;
                ka.n_q_tiles = (ka.gqa + vd.bq - 1) / vd.bq;
                ka.nwg = nwg;

                fill_nan_priv(queue, bdst);
                if (nwg > 1) fill_nan_priv(queue, btmp);

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                id<MTLComputePipelineState> use_pso = per_head_mask ? psos_phm[vi] : psos[vi];
                encode_candidate(enc, use_pso, pso_red, vd, ka, bq, bk, bv, bm, bs, bi, btmp, bdst);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                check_cb(cb, cname.c_str());

                download_priv(dev, queue, bdst, got.data(), dst_bytes);
                ErrorStats est = compare_f32_vs_f64(got.data(), ref.data(), nrows, dk);
                const double tol = vd.fp32_qk ? max_rel_l2_f32 : max_rel_l2_f16;
                bool ok = (est.nan_inf_count == 0) && (est.rel_l2 <= tol);
                if (!ok) all_pass = false;

                AdvCaseResult r;
                r.case_name = cname;
                r.variant = vd.name;
                r.nwg = nwg;
                r.passed = ok;
                r.err = est;
                r.inputs_immutable = true;
                results.push_back(r);
            }
        }
    };

    // 9. adv_mask_pinf_nan_poison: +INFINITY, -INFINITY, and qNaN in shared AND per-head masks + NaN KV poison
    {
        const uint16_t hpinf = 0x7C00u;
        const int nb = 4, nh = 4, nkv = 64, ntk = 32;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk), m((size_t)nb * nkv, hzero);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -1.0f, 1.0f);
        for (int kv = 0; kv < nkv; ++kv) {
            bool poison = (kv % 7 <= 2);
            for (int d = 0; d < dk; ++d) {
                k[(size_t)kv * dk + d] = poison ? hnan : f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
                v[(size_t)kv * dk + d] = poison ? hnan : f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
            }
        }
        for (int r = 0; r < nb; ++r) {
            for (int kv = 0; kv < nkv; ++kv) {
                if (kv % 7 == 0) m[(size_t)r * nkv + kv] = hpinf;
                else if (kv % 7 == 1) m[(size_t)r * nkv + kv] = hnan;
                else if (kv % 7 == 2) m[(size_t)r * nkv + kv] = hninf;
                else m[(size_t)r * nkv + kv] = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
            }
            for (int j = 0; j < ntk; ++j) idx[(size_t)r * ntk + j] = (j * 2 + r) % nkv;
        }
        run_one("adv_mask_pinf_nan_poison", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                true, nb, 1, 1, -1, false, q, k, v, m, {}, idx,
                all_v, {1, 4}, 2e-4, 2e-3, false);
    }

    // 10. adv_nwg65_128_upper_sinks: exercises reduce_w64 upper-half (lane1 = lane + 64) with splits 0..63
    //     all-masked, sinks enabled, plus n_top_k=1 with nwg=128 on NaN-poisoned btmp/bdst.
    {
        const int nb = 2, nh = 4, nkv = 128, ntk = 2048;
        std::vector<float> q((size_t)nb * nh * dk), sinks = { -1.5f, 0.5f, 2.0f, -0.25f };
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk);
        std::vector<int32_t> idx((size_t)nb * ntk, -1);
        for (auto & x : q) x = rand_uniform(&rng, -1.0f, 1.0f);
        for (auto & x : k) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (auto & x : v) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (int r = 0; r < nb; ++r) {
            for (int j = 1500; j < 1540; ++j) idx[(size_t)r * ntk + j] = (j * 3 + r) % nkv;
        }
        run_one("adv_nwg65_128_upper_sinks", nb, nh, 1, 1, 1, nkv, ntk, sc, 0.0f,
                false, 1, 1, 1, -1, true, q, k, v, {}, sinks, idx,
                all_v, {64, 65, 128}, 2e-4, 2e-3, false);

        std::vector<int32_t> idx_one = { 5, 19 };
        run_one("adv_nwg128_ntk1_sinks", nb, nh, 1, 1, 1, nkv, 1, sc, 0.0f,
                false, 1, 1, 1, -1, true, q, k, v, {}, sinks, idx_one,
                all_v, {128}, 2e-4, 2e-3, false);
    }

    // 11. adv_padded_strides_bcast_gqa3: non-contiguous padded strides (NaN-poisoned padding),
    //     broadcast KV streams (n_kv_batch_div=2), broadcast mask (ne31=1, ne33=1), gqa=3, plus MHA gqa=1.
    {
        const int nb = 5, nh_kv = 2, gqa = 3, nh = nh_kv * gqa, ns = 4, n_kv_s = 2, nkv = 48, ntk = 23;
        fa_prefill_sparse_kargs ka;
        memset(&ka, 0, sizeof(ka));
        ka.nb02 = (uint64_t)(dk + 8) * sizeof(float);
        ka.nb01 = (uint64_t)nh * ka.nb02 + 64;
        ka.nb03 = (uint64_t)nb * ka.nb01 + 128;
        ka.nb11 = (uint64_t)(dk + 64) * sizeof(uint16_t);
        ka.nb12 = (uint64_t)nkv * ka.nb11 + 256;
        ka.nb13 = (uint64_t)nh_kv * ka.nb12 + 512;
        ka.nb21 = (uint64_t)(dk + 128) * sizeof(uint16_t);
        ka.nb22 = (uint64_t)nkv * ka.nb21 + 512;
        ka.nb23 = (uint64_t)nh_kv * ka.nb22 + 1024;
        ka.nb31 = (uint64_t)(nkv + 16) * sizeof(uint16_t);
        ka.nb32 = ka.nb31 + 32;
        ka.nb33 = ka.nb32 + 32;
        ka.nbk1 = (uint64_t)(ntk + 4) * sizeof(int32_t);
        ka.nbk2 = (uint64_t)nb * ka.nbk1 + 64;
        ka.ne01 = nb; ka.ne02 = nh; ka.ne03 = ns;
        ka.ne11 = nkv; ka.ne12 = nh_kv; ka.ne13 = n_kv_s;
        ka.ne31 = 1; ka.ne32 = 1; ka.ne33 = 1; ka.n_top_k = ntk;
        ka.ne1 = nh; ka.ne2 = nb; ka.ne3 = ns; ka.gqa = gqa; ka.n_kv_batch_div = ns / n_kv_s;
        ka.has_mask = 1; ka.causal_q_base = -1; ka.scale = sc;

        std::vector<uint8_t> qb((size_t)ns * ka.nb03, 0x7F);
        std::vector<uint8_t> kb((size_t)n_kv_s * ka.nb13, 0x7F);
        std::vector<uint8_t> vb((size_t)n_kv_s * ka.nb23, 0x7F);
        std::vector<uint8_t> mb(ka.nb33, 0x7F);
        std::vector<uint8_t> ib((size_t)ns * ka.nbk2, 0xFF);
        for (int st = 0; st < ns; ++st)
            for (int r = 0; r < nb; ++r)
                for (int h = 0; h < nh; ++h) {
                    float * p = (float *)(qb.data() + st * ka.nb03 + r * ka.nb01 + h * ka.nb02);
                    for (int d = 0; d < dk; ++d) p[d] = rand_uniform(&rng, -1.0f, 1.0f);
                }
        for (int st = 0; st < n_kv_s; ++st)
            for (int h = 0; h < nh_kv; ++h)
                for (int kv = 0; kv < nkv; ++kv) {
                    uint16_t * pk = (uint16_t *)(kb.data() + st * ka.nb13 + h * ka.nb12 + kv * ka.nb11);
                    uint16_t * pv = (uint16_t *)(vb.data() + st * ka.nb23 + h * ka.nb22 + kv * ka.nb21);
                    for (int d = 0; d < dk; ++d) {
                        pk[d] = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
                        pv[d] = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
                    }
                }
        {
            uint16_t * pm = (uint16_t *)mb.data();
            for (int kv = 0; kv < nkv; ++kv) pm[kv] = (kv % 6 == 0) ? hninf : f32_to_f16(rand_uniform(&rng, -0.5f, 0.5f));
        }
        for (int st = 0; st < ns; ++st)
            for (int r = 0; r < nb; ++r) {
                int32_t * pi = (int32_t *)(ib.data() + st * ka.nbk2 + r * ka.nbk1);
                for (int j = 0; j < ntk; ++j) pi[j] = (j * 5 + r * 3 + st * 7) % nkv;
            }
        run_strided("adv_padded_strides_bcast_gqa3", ka, false, qb, kb, vb, mb, {}, ib,
                    all_v, {1, 3}, 2e-4, 2e-3);

        // Also MHA gqa=1 (nh=4, nh_kv=4)
        std::vector<float> qm((size_t)4 * 4 * dk);
        std::vector<uint16_t> km((size_t)4 * 32 * dk), vm((size_t)4 * 32 * dk);
        std::vector<int32_t> im((size_t)4 * 17);
        for (auto & x : qm) x = rand_uniform(&rng, -1.0f, 1.0f);
        for (auto & x : km) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (auto & x : vm) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (int r = 0; r < 4; ++r) for (int j = 0; j < 17; ++j) im[(size_t)r * 17 + j] = (j * 3 + r) % 32;
        run_one("adv_mha_gqa1", 4, 4, 4, 1, 1, 32, 17, sc, 0.0f,
                false, 4, 1, 1, 20, false, qm, km, vm, {}, {}, im,
                all_v, {1, 2}, 2e-4, 2e-3, false);
    }

    // 12. adv_small_q_softcap_and_empty_kv: small Q (~2e-4) + softcap=30 (catches FP16 Q*scale subnormal
    //     underflow) and empty KV cache (ne11=0) with valid-looking positive indices.
    {
        const int nb = 4, nh = 4, nkv = 64, ntk = 32;
        std::vector<float> q((size_t)nb * nh * dk);
        std::vector<uint16_t> k((size_t)nkv * dk), v((size_t)nkv * dk);
        std::vector<int32_t> idx((size_t)nb * ntk);
        for (auto & x : q) x = rand_uniform(&rng, -2e-4f, 2e-4f);
        for (auto & x : k) x = f32_to_f16(rand_uniform(&rng, -500.0f, 500.0f));
        for (auto & x : v) x = f32_to_f16(rand_uniform(&rng, -1.0f, 1.0f));
        for (int r = 0; r < nb; ++r) for (int j = 0; j < ntk; ++j) idx[(size_t)r * ntk + j] = (j * 2 + r) % nkv;
        run_one("adv_small_q_softcap", nb, nh, 1, 1, 1, nkv, ntk, sc / 30.0f, 30.0f,
                false, nb, 1, 1, -1, false, q, k, v, {}, {}, idx,
                all_v, {1, 2}, 2e-4, 1e-3, false);

        std::vector<uint16_t> k_empty, v_empty;
        run_one("adv_empty_kv_ne11_0", nb, nh, 1, 1, 1, 0, ntk, sc, 0.0f,
                false, nb, 1, 1, 10, false, q, k_empty, v_empty, {}, {}, idx,
                all_v, {1, 2}, 1e-6, 1e-6, false);
    }

    printf("{\"mode\":\"adversarial\",\"registry_id\":\"0x%016llx\",\"ok\":%s,\"total_checks\":%zu,\"failed_checks\":",
           (unsigned long long)dev.registryID, all_pass ? "true" : "false", results.size());
    size_t nfail = 0;
    for (const auto & r : results) if (!r.passed) nfail++;
    printf("%zu,\"results\":[", nfail);
    for (size_t i = 0; i < results.size(); ++i) {
        const auto & r = results[i];
        if (i) printf(",");
        printf("{\"case\":\"%s\",\"variant\":\"%s\",\"nwg\":%d,\"passed\":%s,"
               "\"rel_l2\":%.6e,\"max_abs\":%.6e,\"worst_row_rel_l2\":%.6e,"
               "\"nan_inf\":%d,\"inputs_immutable\":%s}",
               r.case_name.c_str(), r.variant.c_str(), r.nwg, r.passed ? "true" : "false",
               r.err.rel_l2, r.err.max_abs, r.err.worst_row_rel_l2,
               r.err.nan_inf_count, r.inputs_immutable ? "true" : "false");
    }
    printf("]}\n");
    return all_pass ? 0 : 1;
}

static int run_replay(
        id<MTLDevice> dev, id<MTLCommandQueue> queue,
        id<MTLLibrary> lib_sp, id<MTLLibrary> lib_faw, id<MTLLibrary> lib_dec,
        const std::string & replay_dir,
        int n_kv, int full_batch, int n_batch, int q_offset, int n_head_q, int top_k,
        int warmup, int reps, bool skip_timing, bool skip_stock) {
    const int dk = 256;
    const int full_heads = 16;
    const float scale = 1.0f / sqrtf((float)dk);
    if (q_offset < 0 || q_offset + n_batch > full_batch) {
        fprintf(stderr, "ERROR invalid slice q_offset=%d n_batch=%d full_batch=%d\n", q_offset, n_batch, full_batch);
        return 2;
    }

    // Load full captured buffers, then slice [q_offset .. q_offset + n_batch)
    const size_t full_q_elems   = (size_t)full_batch * full_heads * dk;
    const size_t full_k_elems   = (size_t)n_kv * dk;
    const size_t full_m_elems   = (size_t)full_batch * n_kv;
    const size_t full_ids_elems = (size_t)full_batch * top_k;

    std::vector<float>    q_full(full_q_elems);
    std::vector<uint16_t> k_h(full_k_elems), v_h(full_k_elems);
    std::vector<uint16_t> m_full(full_m_elems), sm_full(full_m_elems);
    std::vector<int32_t>  ids_full(full_ids_elems);

    if (!read_bin(replay_dir + "/attn_q_base.bin", q_full.data(), full_q_elems * sizeof(float)) ||
        !read_bin(replay_dir + "/attn_k.bin",      k_h.data(),    full_k_elems * sizeof(uint16_t)) ||
        !read_bin(replay_dir + "/attn_v.bin",      v_h.data(),    full_k_elems * sizeof(uint16_t)) ||
        !read_bin(replay_dir + "/m.bin",           m_full.data(), full_m_elems * sizeof(uint16_t)) ||
        !read_bin(replay_dir + "/stock_mask.bin",  sm_full.data(),full_m_elems * sizeof(uint16_t)) ||
        !read_bin(replay_dir + "/stock_ids.bin",   ids_full.data(),full_ids_elems * sizeof(int32_t))) {
        fprintf(stderr, "ERROR reading capture files from %s\n", replay_dir.c_str());
        return 3;
    }

    const float    * q_slice   = q_full.data()   + (size_t)q_offset * full_heads * dk;
    const uint16_t * m_slice   = m_full.data()   + (size_t)q_offset * n_kv;
    const uint16_t * sm_slice  = sm_full.data()  + (size_t)q_offset * n_kv;
    const int32_t  * ids_slice = ids_full.data() + (size_t)q_offset * top_k;

    // Infer exact causal cutoff from row 0 of m_slice and verify every row is strictly causal.
    int causal_q_base = -1;
    bool causal_mask_valid = true;
    {
        int last_fin = -1;
        for (int kv = 0; kv < n_kv; ++kv) {
            float mv = f16_to_f32(m_slice[kv]);
            if (std::isfinite(mv) && mv > -1e30f) last_fin = kv;
        }
        causal_q_base = last_fin;
        if (causal_q_base < 0) {
            causal_mask_valid = false;
        } else {
            for (int r = 0; r < n_batch && causal_mask_valid; ++r) {
                const uint16_t * mr = m_slice + (size_t)r * n_kv;
                const int expected_lim = causal_q_base + r;
                for (int kv = 0; kv < n_kv; ++kv) {
                    const float mv = f16_to_f32(mr[kv]);
                    const bool is_vis = std::isfinite(mv) && mv > -1e30f;
                    const bool want_vis = (kv <= expected_lim);
                    if (is_vis != want_vis || (is_vis && mv != 0.0f)) {
                        causal_mask_valid = false;
                        break;
                    }
                }
            }
        }
    }

    // Optional end-to-end capture fidelity cross-check against real bellows-llama attn_out.bin
    std::vector<float> cap_out_slice;
    bool has_cap_out = false;
    {
        std::vector<float> cap_out_full(full_q_elems);
        if (read_bin(replay_dir + "/attn_out.bin", cap_out_full.data(), full_q_elems * sizeof(float))) {
            has_cap_out = true;
            cap_out_slice.resize((size_t)n_batch * n_head_q * dk);
            for (int r = 0; r < n_batch; ++r) {
                const float * src_r = cap_out_full.data() + (size_t)(q_offset + r) * full_heads * dk;
                float * dst_r = cap_out_slice.data() + (size_t)r * n_head_q * dk;
                memcpy(dst_r, src_r, (size_t)n_head_q * dk * sizeof(float));
            }
        }
    }

    // 1. Exact FP64 references:
    //    (a) from stock_ids + base_mask m_slice
    //    (b) from stock_ids + causal_q_base
    //    (c) from dense stock_mask sm_slice
    std::vector<double> ref_ids_mask, ref_ids_causal, ref_stock_mask;
    compute_fp64_sparse_ref(
        dk, n_batch, n_head_q, 1, full_heads,
        n_kv, 1, 1, top_k, scale, 0.0f,
        true, n_batch, 1, 1, -1, false,
        q_slice, k_h.data(), v_h.data(), m_slice, nullptr, ids_slice, ref_ids_mask);
    compute_fp64_sparse_ref(
        dk, n_batch, n_head_q, 1, full_heads,
        n_kv, 1, 1, top_k, scale, 0.0f,
        false, n_batch, 1, 1, causal_q_base, false,
        q_slice, k_h.data(), v_h.data(), nullptr, nullptr, ids_slice, ref_ids_causal);
    compute_fp64_mask_ref(
        dk, n_batch, n_head_q, full_heads, n_kv, scale,
        q_slice, k_h.data(), v_h.data(), sm_slice, ref_stock_mask);

    double ref_mask_vs_dense_max  = compare_f64_vs_f64_max_abs(ref_ids_mask, ref_stock_mask);
    double ref_causal_vs_mask_max = compare_f64_vs_f64_max_abs(ref_ids_causal, ref_ids_mask);

    // Upload private HBM2 buffers
    const size_t q_bytes   = (size_t)n_batch * full_heads * dk * sizeof(float);
    const size_t k_bytes   = (size_t)n_kv * dk * sizeof(uint16_t);
    const size_t m_bytes   = (size_t)n_batch * n_kv * sizeof(uint16_t);
    const size_t ids_bytes = (size_t)n_batch * top_k * sizeof(int32_t);
    const size_t dst_bytes = (size_t)n_batch * n_head_q * dk * sizeof(float);
    const int    max_nwg   = 8;
    const size_t tmp_bytes = (size_t)n_batch * n_head_q * max_nwg * (dk + 2) * sizeof(float);

    id<MTLBuffer> bq     = upload_priv(dev, queue, q_slice,   q_bytes);
    id<MTLBuffer> bk     = upload_priv(dev, queue, k_h.data(),k_bytes);
    id<MTLBuffer> bv     = upload_priv(dev, queue, v_h.data(),k_bytes);
    id<MTLBuffer> bm     = upload_priv(dev, queue, m_slice,   m_bytes);
    id<MTLBuffer> bsm    = upload_priv(dev, queue, sm_slice,  m_bytes);
    id<MTLBuffer> bids   = upload_priv(dev, queue, ids_slice, ids_bytes);
    id<MTLBuffer> bdst   = upload_priv(dev, queue, nullptr,   dst_bytes);
    id<MTLBuffer> btmp   = upload_priv(dev, queue, nullptr,   tmp_bytes);
    id<MTLBuffer> bdummy = upload_priv(dev, queue, nullptr,   64);

    // Compile PSOs
    id<MTLComputePipelineState> psos[kNumVariants];
    for (int i = 0; i < kNumVariants; ++i) psos[i] = make_sp_pso(dev, lib_sp, kVariants[i].name, false);
    id<MTLComputePipelineState> pso_red  = make_pso(dev, lib_sp, "kernel_fa_prefill_sparse_reduce_w64", nil);
    id<MTLComputePipelineState> pso_skel = make_pso(dev, lib_sp, "kernel_fa_prefill_sparse_skel_load_dk256", nil);

    id<MTLComputePipelineState> pso_stock_pf = nil;
    id<MTLComputePipelineState> pso_stock_dec = nil;
    if (!skip_stock && lib_faw) {
        MTLFunctionConstantValues * fcv = [MTLFunctionConstantValues new];
        bool bfalse = false;
        [fcv setConstantValue:&bfalse type:MTLDataTypeBool atIndex:FC_FLASH_ATTN_EXT_AMD + 0];
        pso_stock_pf = make_pso(dev, lib_faw, "kernel_flash_attn_ext_pf_amd_dk256_kf16_vf16_w64_lg16", fcv);
    }
    if (!skip_stock && lib_dec) {
        MTLFunctionConstantValues * fcv = [MTLFunctionConstantValues new];
        bool bfalse = false;
        [fcv setConstantValue:&bfalse type:MTLDataTypeBool atIndex:FC_FLASH_ATTN_EXT_AMD + 0];
        const char * dec_name = (n_head_q == 16)
            ? "kernel_flash_attn_ext_gqa_w64_dk256_q16_kf16_vf16"
            : "kernel_flash_attn_ext_gqa_w64_dk256_q4_kf16_vf16";
        pso_stock_dec = make_pso(dev, lib_dec, dec_name, fcv);
    }

    const int nrows = n_batch * n_head_q;
    std::vector<float> got((size_t)nrows * dk, 0.0f);

    // Helper for stock pf_w64
    ggml_metal_kargs_flash_attn_ext_amd fa_stock;
    memset(&fa_stock, 0, sizeof(fa_stock));
    fa_stock.ne01 = n_batch; fa_stock.ne02 = n_head_q; fa_stock.ne03 = 1;
    fa_stock.nb01 = (uint64_t)full_heads * dk * sizeof(float);
    fa_stock.nb02 = (uint64_t)dk * sizeof(float);
    fa_stock.nb03 = (uint64_t)n_batch * fa_stock.nb01;
    fa_stock.ne11 = n_kv; fa_stock.ne_12_2 = 1; fa_stock.ne_12_3 = 1;
    fa_stock.ns10 = dk; fa_stock.nb11 = dk * 2; fa_stock.nb12 = (uint64_t)n_kv * dk * 2; fa_stock.nb13 = fa_stock.nb12;
    fa_stock.ns20 = dk; fa_stock.nb21 = dk * 2; fa_stock.nb22 = (uint64_t)n_kv * dk * 2; fa_stock.nb23 = fa_stock.nb22;
    fa_stock.ne31 = n_batch; fa_stock.ne32 = 1; fa_stock.ne33 = 1;
    fa_stock.nb31 = (uint64_t)n_kv * 2; fa_stock.nb32 = (uint64_t)n_batch * n_kv * 2; fa_stock.nb33 = fa_stock.nb32;
    fa_stock.ne1 = n_head_q; fa_stock.ne2 = n_batch; fa_stock.ne3 = 1;
    fa_stock.scale = scale;
    fa_stock.has_sinks = 0;
    fa_stock.has_mask = 1;

    auto encode_stock_pf = ^(id<MTLComputeCommandEncoder> enc) {
        [enc setComputePipelineState:pso_stock_pf];
        [enc setBytes:&fa_stock length:sizeof(fa_stock) atIndex:0];
        [enc setBuffer:bq     offset:0 atIndex:1];
        [enc setBuffer:bk     offset:0 atIndex:2];
        [enc setBuffer:bv     offset:0 atIndex:3];
        [enc setBuffer:bsm    offset:0 atIndex:4];
        [enc setBuffer:bdummy offset:0 atIndex:5];
        [enc setBuffer:bdummy offset:0 atIndex:6];
        [enc setBuffer:bdst   offset:0 atIndex:7];
        [enc setBuffer:bdummy offset:0 atIndex:8];
        [enc setBuffer:bdummy offset:0 atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n_batch + 31) / 32), (NSUInteger)n_head_q, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
    };

    // Baseline A1 timing + correctness
    ErrorStats stock_pf_err;
    ErrorStats cap_vs_fp64_err;
    ErrorStats cap_vs_stock_pf_err;
    ErrorStats cap_vs_stock_pf_die0_err;
    if (has_cap_out) {
        cap_vs_fp64_err = compare_f32_vs_f64(cap_out_slice.data(), ref_stock_mask.data(), nrows, dk);
    }
    double stock_pf_a1_ms = 0.0, stock_pf_a2_ms = 0.0;
    if (pso_stock_pf) {
        fill_nan_priv(queue, bdst);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_stock_pf(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        check_cb(cb, "stock_pf_verify");
        download_priv(dev, queue, bdst, got.data(), dst_bytes);
        stock_pf_err = compare_f32_vs_f64(got.data(), ref_stock_mask.data(), nrows, dk);
        if (has_cap_out) {
            std::vector<double> stock_f64(got.size());
            for (size_t i = 0; i < got.size(); ++i) stock_f64[i] = (double)got[i];
            cap_vs_stock_pf_err = compare_f32_vs_f64(cap_out_slice.data(), stock_f64.data(), nrows, dk);
            // Also compare Die 0 shard (heads 0..min(4, n_head_q)) where K/V/mask came from Die 0.
            const int d0_heads = std::min(4, n_head_q);
            std::vector<float>  cap_d0((size_t)n_batch * d0_heads * dk);
            std::vector<double> stk_d0((size_t)n_batch * d0_heads * dk);
            for (int r = 0; r < n_batch; ++r) {
                for (int h = 0; h < d0_heads; ++h) {
                    const size_t src_off = ((size_t)r * n_head_q + h) * dk;
                    const size_t dst_off = ((size_t)r * d0_heads + h) * dk;
                    for (int d = 0; d < dk; ++d) {
                        cap_d0[dst_off + d] = cap_out_slice[src_off + d];
                        stk_d0[dst_off + d] = stock_f64[src_off + d];
                    }
                }
            }
            cap_vs_stock_pf_die0_err = compare_f32_vs_f64(cap_d0.data(), stk_d0.data(), n_batch * d0_heads, dk);
        }

        if (!skip_timing) {
            stock_pf_a1_ms = time_block(queue, warmup, reps, encode_stock_pf);
        }
    }

    // Stock fa_dec_w64 sparse control (driven directly by stock_ids + m_slice)
    ErrorStats stock_dec_err;
    double stock_dec_ms = 0.0;
    if (pso_stock_dec) {
        const int dec_bq = (n_head_q == 16) ? 16 : 4;
        const int dec_nt = dec_bq * 32;
        ggml_metal_kargs_flash_attn_ext_w64_dec da;
        memset(&da, 0, sizeof(da));
        da.ne01 = n_batch; da.ne02 = n_head_q; da.ne03 = 1; da.ne11 = n_kv;
        da.nb01 = (uint64_t)full_heads * dk * sizeof(float);
        da.nb02 = (uint64_t)dk * sizeof(float);
        da.nb03 = (uint64_t)n_batch * da.nb01;
        da.nb11 = dk * 2; da.nb12 = (uint64_t)n_kv * dk * 2; da.nb13 = da.nb12;
        da.nb21 = dk * 2; da.nb22 = (uint64_t)n_kv * dk * 2; da.nb23 = da.nb22;
        da.nb31 = (uint64_t)n_kv * 2; da.nb32 = (uint64_t)n_batch * n_kv * 2; da.nb33 = da.nb32;
        da.ne_12_2 = 1; da.ne_12_3 = 1;
        da.ne31 = n_batch; da.ne32 = 1; da.ne33 = 1;
        da.ne1 = n_head_q; da.ne2 = n_batch; da.ne3 = 1;
        da.gqa = n_head_q; da.n_kv_batch_div = 1;
        da.n_q_tiles = (n_head_q + dec_bq - 1) / dec_bq;
        da.nwg = 1;
        da.scale = scale;
        da.has_mask = 1;
        da.n_kv_max_padded = top_k;

        auto encode_stock_dec = ^(id<MTLComputeCommandEncoder> enc) {
            [enc setComputePipelineState:pso_stock_dec];
            [enc setBytes:&da length:sizeof(da) atIndex:0];
            [enc setBuffer:bq     offset:0 atIndex:1];
            [enc setBuffer:bk     offset:0 atIndex:2];
            [enc setBuffer:bv     offset:0 atIndex:3];
            [enc setBuffer:bm     offset:0 atIndex:4];
            [enc setBuffer:bdummy offset:0 atIndex:5];
            [enc setBuffer:bdst   offset:0 atIndex:6];
            [enc setBuffer:bids   offset:0 atIndex:7];
            [enc setBuffer:bdummy offset:0 atIndex:8];
            [enc setBuffer:bdummy offset:0 atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)(n_batch * da.n_q_tiles), 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)dec_nt, 1, 1)];
        };
        fill_nan_priv(queue, bdst);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_stock_dec(enc);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        check_cb(cb, "stock_dec_verify");
        download_priv(dev, queue, bdst, got.data(), dst_bytes);
        stock_dec_err = compare_f32_vs_f64(got.data(), ref_ids_mask.data(), nrows, dk);
        if (!skip_timing) {
            stock_dec_ms = time_block(queue, warmup, reps, encode_stock_dec);
        }
    }

    // Skeleton pure-load timing (nwg=1, nwg=4, nwg=8)
    double skel_nwg1_ms = 0.0, skel_nwg4_ms = 0.0, skel_nwg8_ms = 0.0;
    if (!skip_timing) {
        auto bench_skel = [&](int nwg) -> double {
            fa_prefill_sparse_kargs ka;
            memset(&ka, 0, sizeof(ka));
            ka.nb11 = dk * 2; ka.nb12 = (uint64_t)n_kv * dk * 2; ka.nb13 = ka.nb12;
            ka.nb21 = dk * 2; ka.nb22 = (uint64_t)n_kv * dk * 2; ka.nb23 = ka.nb22;
            ka.nbk1 = (uint64_t)top_k * sizeof(int32_t);
            ka.nbk2 = (uint64_t)n_batch * ka.nbk1;
            ka.ne01 = n_batch; ka.ne02 = n_head_q; ka.ne03 = 1;
            ka.ne11 = n_kv; ka.ne12 = 1; ka.ne13 = 1;
            ka.n_top_k = top_k; ka.n_kv_batch_div = 1; ka.nwg = nwg;
            return time_block(queue, warmup, reps, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setComputePipelineState:pso_skel];
                [enc setBytes:&ka length:sizeof(ka) atIndex:0];
                [enc setBuffer:bk   offset:0 atIndex:2];
                [enc setBuffer:bv   offset:0 atIndex:3];
                [enc setBuffer:bids offset:0 atIndex:6];
                [enc setBuffer:bdst offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_batch, 1, (NSUInteger)nwg)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
        };
        skel_nwg1_ms = bench_skel(1);
        skel_nwg4_ms = bench_skel(4);
        skel_nwg8_ms = bench_skel(8);
    }

    // Evaluate our candidates (both causal zero-mask mode AND base_mask mode; nwg=1 and for n_batch<=64 also nwg=4)
    struct CandEntry {
        std::string name;
        std::string mask_mode;
        int nwg;
        NSUInteger th_max;
        ErrorStats err;
        double ms;
        bool acc_pass;
    };
    std::vector<CandEntry> cand_entries;

    std::vector<int> nwgs = (n_batch <= 64) ? std::vector<int>{1, 4, 8} : std::vector<int>{1};
    bool all_cands_acc_pass = true;

    for (int vi = 0; vi < kNumVariants; ++vi) {
        const VariantDesc & vd = kVariants[vi];
        // Skip q16 variants for 4-head TP4 (wasted 12 subwaves), and keep all relevant ones
        if (n_head_q == 4 && vd.bq == 16) continue;
        for (int mask_mode = 0; mask_mode < 2; ++mask_mode) {
            const bool use_mask = (mask_mode == 1);
            for (int nwg : nwgs) {
                fa_prefill_sparse_kargs ka;
                memset(&ka, 0, sizeof(ka));
                ka.nb01 = (uint64_t)full_heads * dk * sizeof(float);
                ka.nb02 = (uint64_t)dk * sizeof(float);
                ka.nb03 = (uint64_t)n_batch * ka.nb01;
                ka.nb11 = (uint64_t)dk * sizeof(uint16_t);
                ka.nb12 = (uint64_t)n_kv * ka.nb11;
                ka.nb13 = ka.nb12;
                ka.nb21 = ka.nb11; ka.nb22 = ka.nb12; ka.nb23 = ka.nb13;
                ka.nb31 = (uint64_t)n_kv * sizeof(uint16_t);
                ka.nb32 = (uint64_t)n_batch * ka.nb31;
                ka.nb33 = ka.nb32;
                ka.nbk1 = (uint64_t)top_k * sizeof(int32_t);
                ka.nbk2 = (uint64_t)n_batch * ka.nbk1;
                ka.ne01 = n_batch; ka.ne02 = n_head_q; ka.ne03 = 1;
                ka.ne11 = n_kv; ka.ne12 = 1; ka.ne13 = 1;
                ka.ne31 = n_batch; ka.ne32 = 1; ka.ne33 = 1;
                ka.n_top_k = top_k;
                ka.ne1 = n_head_q; ka.ne2 = n_batch; ka.ne3 = 1;
                ka.gqa = n_head_q; ka.n_kv_batch_div = 1;
                ka.n_q_tiles = (n_head_q + vd.bq - 1) / vd.bq;
                ka.nwg = nwg;
                ka.has_mask = use_mask ? 1 : 0;
                ka.causal_q_base = use_mask ? -1 : causal_q_base;
                ka.has_sinks = 0;
                ka.scale = scale;
                ka.logit_softcap = 0.0f;

                fill_nan_priv(queue, bdst);
                if (nwg > 1) {
                    fill_nan_priv(queue, btmp);
                }

                id<MTLComputePipelineState> cur_pso = psos[vi];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_candidate(enc, cur_pso, pso_red, vd, ka, bq, bk, bv, bm, bdummy, bids, btmp, bdst);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                check_cb(cb, vd.name);

                download_priv(dev, queue, bdst, got.data(), dst_bytes);
                const auto & ref = use_mask ? ref_ids_mask : ref_ids_causal;
                ErrorStats est = compare_f32_vs_f64(got.data(), ref.data(), nrows, dk);

                double ms = 0.0;
                if (!skip_timing) {
                    ms = time_block(queue, warmup, reps, ^(id<MTLComputeCommandEncoder> enc2) {
                        encode_candidate(enc2, cur_pso, pso_red, vd, ka, bq, bk, bv, bm, bdummy, bids, btmp, bdst);
                    });
                }

                bool ok = (est.nan_inf_count == 0) && (est.rel_l2 <= 2e-3);
                if (!ok) all_cands_acc_pass = false;
                cand_entries.push_back({
                    vd.name, use_mask ? "base_mask" : "causal_only",
                    nwg, psos[vi].maxTotalThreadsPerThreadgroup, est, ms, ok
                });
            }
        }
    }

    // Baseline A2 timing (A-B-A bracket)
    if (pso_stock_pf && !skip_timing) {
        stock_pf_a2_ms = time_block(queue, warmup, reps, encode_stock_pf);
    }
    double stock_pf_mean_ms = 0.5 * (stock_pf_a1_ms + stock_pf_a2_ms);
    double drift_pct = (stock_pf_a1_ms > 0.0) ? (fabs(stock_pf_a2_ms - stock_pf_a1_ms) / stock_pf_a1_ms * 100.0) : 0.0;

    printf("{\"mode\":\"replay\",\"registry_id\":\"0x%016llx\",\"replay_dir\":\"%s\","
           "\"n_kv\":%d,\"n_batch\":%d,\"q_offset\":%d,\"n_head_q\":%d,\"top_k\":%d,"
           "\"causal_q_base\":%d,\"causal_mask_valid\":%s,\"reps\":%d,"
           "\"ref_cross_check\":{\"ids_mask_vs_stock_mask_max_abs\":%.6e,\"ids_causal_vs_ids_mask_max_abs\":%.6e},"
           "\"captured_attn_out\":{\"present\":%s,\"vs_fp64_rel_l2\":%.6e,\"vs_stock_pf_rel_l2\":%.6e,\"vs_stock_pf_max_abs\":%.6e,\"vs_stock_pf_die0_rel_l2\":%.6e,\"vs_stock_pf_die0_max_abs\":%.6e,\"nan_inf\":%d},"
           "\"stock_pf_w64\":{\"a1_ms\":%.6f,\"a2_ms\":%.6f,\"mean_ms\":%.6f,\"aba_drift_pct\":%.4f,"
             "\"rel_l2\":%.6e,\"max_abs\":%.6e,\"worst_row_rel_l2\":%.6e,\"nan_inf\":%d},"
           "\"stock_dec_w64_sparse\":{\"ms\":%.6f,\"rel_l2\":%.6e,\"max_abs\":%.6e,\"worst_row_rel_l2\":%.6e,\"nan_inf\":%d},"
           "\"skeleton_load_ms\":{\"nwg1\":%.6f,\"nwg4\":%.6f,\"nwg8\":%.6f},"
           "\"candidates\":[",
           (unsigned long long)dev.registryID, replay_dir.c_str(),
           n_kv, n_batch, q_offset, n_head_q, top_k, causal_q_base, causal_mask_valid ? "true" : "false", reps,
           ref_mask_vs_dense_max, ref_causal_vs_mask_max,
           has_cap_out ? "true" : "false", cap_vs_fp64_err.rel_l2, cap_vs_stock_pf_err.rel_l2, cap_vs_stock_pf_err.max_abs, cap_vs_stock_pf_die0_err.rel_l2, cap_vs_stock_pf_die0_err.max_abs, cap_vs_fp64_err.nan_inf_count,
           stock_pf_a1_ms, stock_pf_a2_ms, stock_pf_mean_ms, drift_pct,
           stock_pf_err.rel_l2, stock_pf_err.max_abs, stock_pf_err.worst_row_rel_l2, stock_pf_err.nan_inf_count,
           stock_dec_ms, stock_dec_err.rel_l2, stock_dec_err.max_abs, stock_dec_err.worst_row_rel_l2, stock_dec_err.nan_inf_count,
           skel_nwg1_ms, skel_nwg4_ms, skel_nwg8_ms);

    for (size_t i = 0; i < cand_entries.size(); ++i) {
        const auto & c = cand_entries[i];
        if (i) printf(",");
        double sp = (stock_pf_mean_ms > 0.0 && c.ms > 0.0) ? (stock_pf_mean_ms / c.ms) : 0.0;
        printf("{\"name\":\"%s\",\"mask_mode\":\"%s\",\"nwg\":%d,\"th_max\":%lu,"
               "\"ms\":%.6f,\"speedup_vs_stock_pf\":%.4f,"
               "\"rel_l2\":%.6e,\"max_abs\":%.6e,\"worst_row_rel_l2\":%.6e,"
               "\"nan_inf\":%d,\"acc_pass\":%s}",
               c.name.c_str(), c.mask_mode.c_str(), c.nwg, (unsigned long)c.th_max,
               c.ms, sp, c.err.rel_l2, c.err.max_abs, c.err.worst_row_rel_l2,
               c.err.nan_inf_count, c.acc_pass ? "true" : "false");
    }
    // Die 0 shard (heads 0..3) matches bit-for-bit against Die 0's mirrored K/V/stock_mask;
    // multi-die h16 combines Dies 1..3 shards which may differ by ~5e-4 from Die 0's mirrored copy.
    const double cap_all_tol = (n_head_q <= 4) ? 1e-6 : 1e-3;
    bool cap_ok = !has_cap_out || !pso_stock_pf ||
                  (cap_vs_fp64_err.nan_inf_count == 0 &&
                   cap_vs_stock_pf_die0_err.rel_l2 <= 1e-6 &&
                   cap_vs_stock_pf_err.rel_l2 <= cap_all_tol);
    bool overall_ok = all_cands_acc_pass && causal_mask_valid && cap_ok &&
                      (ref_mask_vs_dense_max <= 1e-11) && (ref_causal_vs_mask_max <= 1e-11);
    printf("],\"ok\":%s}\n", overall_ok ? "true" : "false");
    return overall_ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        std::string mode = "audit";
        std::string shader_path = "tools/fa_sparse_prefill_pilot/fa_prefill_sparse_w64.metal";
        std::string header_path = "tools/fa_sparse_prefill_pilot/fa_prefill_sparse_kargs.h";
        std::string replay_dir;
        int n_kv = 65536;
        int full_batch = 512;
        int n_batch = 512;
        int q_offset = 0;
        int n_head_q = 4;
        int top_k = 2048;
        int warmup = 3;
        int reps = 10;
        bool skip_timing = false;
        bool skip_stock = false;
        bool math_safe = false;

        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
            else if (!strcmp(argv[i], "--shader") && i + 1 < argc) shader_path = argv[++i];
            else if (!strcmp(argv[i], "--header") && i + 1 < argc) header_path = argv[++i];
            else if (!strcmp(argv[i], "--replay-dir") && i + 1 < argc) replay_dir = argv[++i];
            else if (!strcmp(argv[i], "--n-kv") && i + 1 < argc) n_kv = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--full-batch") && i + 1 < argc) full_batch = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--n-batch") && i + 1 < argc) n_batch = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--q-offset") && i + 1 < argc) q_offset = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--n-head") && i + 1 < argc) n_head_q = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) top_k = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--skip-timing")) skip_timing = true;
            else if (!strcmp(argv[i], "--skip-stock")) skip_stock = true;
            else if (!strcmp(argv[i], "--math-safe")) math_safe = true;
        }

        id<MTLDevice> dev = select_device();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLLibrary> lib_sp = compile_shader(dev, shader_path.c_str(), header_path.c_str(), math_safe);

        id<MTLLibrary> lib_faw = nil;
        id<MTLLibrary> lib_dec = nil;
        if (!skip_stock && (mode == "audit" || mode == "replay")) {
            lib_faw = compile_shader(dev, "bellows-llama/build/ggml/src/ggml-metal/autogenerated/ggml-metal-embed-fa_w64.metal", nullptr, false);
            lib_dec = compile_shader(dev, "bellows-llama/build/ggml/src/ggml-metal/autogenerated/ggml-metal-embed-fa_dec_w64.metal", nullptr, false);
        }

        if (mode == "audit") {
            return run_audit(dev, lib_sp, lib_faw, lib_dec);
        } else if (mode == "adversarial") {
            return run_adversarial(dev, queue, lib_sp);
        } else if (mode == "replay") {
            if (replay_dir.empty()) {
                fprintf(stderr, "ERROR: --replay-dir required for replay mode\n");
                return 2;
            }
            return run_replay(dev, queue, lib_sp, lib_faw, lib_dec,
                              replay_dir, n_kv, full_batch, n_batch, q_offset,
                              n_head_q, top_k, warmup, reps, skip_timing, skip_stock);
        } else {
            fprintf(stderr, "ERROR: unknown mode %s\n", mode.c_str());
            return 2;
        }
    }
}
