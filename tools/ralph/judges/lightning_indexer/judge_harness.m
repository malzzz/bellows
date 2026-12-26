// Frozen standalone Metal micro-judge harness for NemoChonk LIGHTNING_INDEXER (DK=128, K=F16).
// Allocates StorageModePrivate HBM2 buffers on discrete Vega II and times kernels via
// batched MTLCommandBuffer (GPUEndTime - GPUStartTime).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LI_DK 128

typedef struct {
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
} BellowsLiKargs;

typedef struct {
    int nk;
    int nb;
    int nt;
} LaunchSpec;

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state ? *state : 0x9e3779b97f4a7c15ULL;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static float rand_uniform(uint64_t *state, float lo, float hi) {
    double u = (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + (hi - lo) * u);
}

// Exact IEEE-754 binary32 <-> binary16 conversion (round-to-nearest-even).
static uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) return (uint16_t)(sign | 0x7c00u); // inf
        return (uint16_t)(sign | 0x7e00u | (mant >> 13)); // nan
    }
    int32_t hexp = (int32_t)exp - 127 + 15;
    if (hexp >= 31) {
        return (uint16_t)(sign | 0x7c00u);
    }
    if (hexp <= 0) {
        if (hexp < -10) return (uint16_t)sign;
        uint32_t m = (mant | 0x800000u) >> (1 - hexp);
        uint32_t half_m = (m + 0x1000u + ((m >> 13) & 1u)) >> 13;
        return (uint16_t)(sign | half_m);
    }
    uint32_t round_bit = (mant + 0xfffu + ((mant >> 13) & 1u));
    if (round_bit & 0x800000u) {
        hexp += 1;
        round_bit = 0;
        if (hexp >= 31) return (uint16_t)(sign | 0x7c00u);
    }
    return (uint16_t)(sign | ((uint32_t)hexp << 10) | (round_bit >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x3ffu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static void json_print_escaped(const char *s) {
    putchar('"');
    for (; s && *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') printf("\\\"");
        else if (c == '\\') printf("\\\\");
        else if (c == '\n') printf("\\n");
        else if (c == '\r') printf("\\r");
        else if (c == '\t') printf("\\t");
        else if (c < 0x20 || c >= 0x7f) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

static id<MTLDevice> select_device(uint64_t want_rid) {
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    if (want_rid != 0) {
        for (id<MTLDevice> d in devs) {
            if (d.registryID == want_rid) return d;
        }
        return nil;
    }
    id<MTLDevice> disp = CGDirectDisplayCopyCurrentMetalDevice(CGMainDisplayID());
    uint64_t disp_rid = disp ? disp.registryID : 0;
    id<MTLDevice> fallback = nil;
    for (id<MTLDevice> d in devs) {
        if (d.registryID != disp_rid) {
            fallback = d; // prefers highest-index headless die (MTL3 on MacPro7,1)
        }
    }
    return fallback ? fallback : MTLCreateSystemDefaultDevice();
}

static LaunchSpec parse_launch_spec(NSString *source) {
    LaunchSpec spec = {64, 64, 256};
    NSArray<NSString *> *lines = [source componentsSeparatedByString:@"\n"];
    for (NSString *line in lines) {
        const char *s = line.UTF8String;
        int v = 0;
        if (sscanf(s, " // BELLOWS_LI_NK: %d", &v) == 1) spec.nk = v;
        if (sscanf(s, " // BELLOWS_LI_NB: %d", &v) == 1) spec.nb = v;
        if (sscanf(s, " // BELLOWS_LI_NT: %d", &v) == 1) spec.nt = v;
    }
    return spec;
}

static id<MTLComputePipelineState> build_pipeline(
    id<MTLDevice> dev,
    NSString *source,
    int16_t nh,
    NSString **err_out
) {
    MTLCompileOptions *opts = [MTLCompileOptions new];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeFast;
    }
#endif
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:opts error:&err];
    if (!lib) {
        *err_out = err ? err.localizedDescription : @"failed to compile MSL library";
        return nil;
    }
    MTLFunctionConstantValues *fcv = [MTLFunctionConstantValues new];
    [fcv setConstantValue:&nh type:MTLDataTypeShort atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:@"kernel_lightning_indexer_f16"
                                   constantValues:fcv
                                            error:&err];
    if (!fn) {
        *err_out = err ? err.localizedDescription : @"missing kernel_lightning_indexer_f16";
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        *err_out = err ? err.localizedDescription : @"failed to create compute pipeline state";
        return nil;
    }
    return pso;
}

static id<MTLBuffer> upload_private(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    const void *host_data,
    size_t nbytes
) {
    id<MTLBuffer> priv = [dev newBufferWithLength:nbytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> stg  = [dev newBufferWithBytes:host_data length:nbytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:stg sourceOffset:0 toBuffer:priv destinationOffset:0 size:nbytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void download_private(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    id<MTLBuffer> priv,
    void *host_dst,
    size_t nbytes
) {
    id<MTLBuffer> stg = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv sourceOffset:0 toBuffer:stg destinationOffset:0 size:nbytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(host_dst, stg.contents, nbytes);
}

static uint64_t fnv1a64(const void *data, size_t nbytes) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void fill_f32_nan_sentinel(uint8_t *buf, size_t nbytes, uint32_t sentinel_bits) {
    for (size_t i = 0; i < nbytes / 4; ++i) {
        ((uint32_t *)buf)[i] = sentinel_bits;
    }
}

static void fill_f16_nan_sentinel(uint8_t *buf, size_t nbytes, uint16_t sentinel_bits) {
    for (size_t i = 0; i < nbytes / 2; ++i) {
        ((uint16_t *)buf)[i] = sentinel_bits;
    }
}

static void fill_inputs(
    const char *pattern,
    int nh, int n_kv, int n_batch, int n_stream, int mask_ne3,
    const BellowsLiKargs *args,
    uint8_t *q_buf, uint8_t *k_buf, uint8_t *w_buf, uint8_t *m_buf,
    uint64_t seed
) {
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    const int is_neg      = strcmp(pattern, "all_neg") == 0;
    const int is_cancel   = strcmp(pattern, "cancelling") == 0;
    const int is_masked   = strcmp(pattern, "all_masked") == 0;
    const int is_suffix   = strcmp(pattern, "suffix") == 0;
    const int is_chalf    = strcmp(pattern, "causal_half") == 0;
    const int is_high_mag = strcmp(pattern, "high_mag") == 0;
    const int is_small_mag = strcmp(pattern, "small_mag") == 0;
    const int is_extreme_q = strcmp(pattern, "extreme_q") == 0;
    const int is_extreme_qk = strcmp(pattern, "extreme_qk") == 0;
    const int is_mixed_q_scale = strcmp(pattern, "mixed_q_scale") == 0;
    const int is_mixed_k_scale = strcmp(pattern, "mixed_k_scale") == 0;
    const int is_tiny_qk = strcmp(pattern, "tiny_qk") == 0;

    for (int s = 0; s < n_stream; ++s) {
        for (int b = 0; b < n_batch; ++b) {
            float *wp = (float *)(w_buf + (uint64_t)b * args->nbw1 + (uint64_t)s * args->nbw3);
            for (int h = 0; h < nh; ++h) {
                wp[h] = rand_uniform(&rng, -0.5f, 1.0f) / sqrtf((float)(LI_DK * nh));
                float *qp = (float *)(q_buf + (uint64_t)h * args->nbq1 + (uint64_t)b * args->nbq2 + (uint64_t)s * args->nbq3);
                for (int d = 0; d < LI_DK; ++d) {
                    if (is_neg) {
                        qp[d] = rand_uniform(&rng, 0.2f, 1.0f);
                    } else if (is_cancel) {
                        qp[d] = (d & 1) ? rand_uniform(&rng, -4.0f, -1.0f) : rand_uniform(&rng, 1.0f, 4.0f);
                    } else if (is_high_mag) {
                        qp[d] = rand_uniform(&rng, -250.0f, 250.0f);
                    } else if (is_extreme_q) {
                        qp[d] = rand_uniform(&rng, -40000.0f, 40000.0f);
                    } else if (is_extreme_qk) {
                        qp[d] = rand_uniform(&rng, -65504.0f, 65504.0f);
                    } else if (is_mixed_q_scale) {
                        // Row 0 has a massive ReLU=0 outlier; rows 1..N are small normal values.
                        // Naive tile-wide Q prescaling downscales rows 1..N into FP16 subnormals/zero.
                        qp[d] = (b == 0)
                            ? rand_uniform(&rng, -40000.0f, -10000.0f)
                            : rand_uniform(&rng, 0.002f, 0.01f);
                    } else if (is_mixed_k_scale) {
                        qp[d] = rand_uniform(&rng, 0.2f, 1.0f);
                    } else if (is_tiny_qk) {
                        qp[d] = rand_uniform(&rng, -1e-4f, 1e-4f);
                    } else if (is_small_mag) {
                        qp[d] = rand_uniform(&rng, -0.01f, 0.01f);
                    } else {
                        qp[d] = rand_uniform(&rng, -1.0f, 1.0f);
                    }
                }
            }
        }
        for (int kv = 0; kv < n_kv; ++kv) {
            uint16_t *kp = (uint16_t *)(k_buf + (uint64_t)kv * args->nbk2 + (uint64_t)s * args->nbk3);
            for (int d = 0; d < LI_DK; ++d) {
                float val;
                if (is_neg) {
                    val = rand_uniform(&rng, -1.0f, -0.2f);
                } else if (is_cancel) {
                    val = rand_uniform(&rng, 1.0f, 4.0f);
                } else if (is_high_mag || is_extreme_q) {
                    val = rand_uniform(&rng, -250.0f, 250.0f);
                } else if (is_extreme_qk) {
                    val = rand_uniform(&rng, -65504.0f, 65504.0f);
                } else if (is_mixed_q_scale) {
                    val = rand_uniform(&rng, 0.2f, 1.0f);
                } else if (is_mixed_k_scale) {
                    // KV 0 has an attention-sink ReLU=0 outlier; KV 1..N are small normal values.
                    val = (kv == 0)
                        ? rand_uniform(&rng, -40000.0f, -10000.0f)
                        : rand_uniform(&rng, 0.002f, 0.01f);
                } else if (is_tiny_qk) {
                    val = rand_uniform(&rng, -1e-4f, 1e-4f);
                } else if (is_small_mag) {
                    val = rand_uniform(&rng, -0.01f, 0.01f);
                } else {
                    val = rand_uniform(&rng, -1.0f, 1.0f);
                }
                kp[d] = f32_to_f16(val);
            }
        }
    }

    const uint16_t h_zero = f32_to_f16(0.0f);
    const uint16_t h_ninf = f32_to_f16(-INFINITY);
    for (int ms = 0; ms < mask_ne3; ++ms) {
        for (int b = 0; b < n_batch; ++b) {
            uint16_t *mp = (uint16_t *)(m_buf + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
            int causal_cutoff;
            if (is_masked) {
                causal_cutoff = -1;
            } else if (is_suffix) {
                // Realistic pp512@64K suffix: queries occupy the last n_batch positions of n_kv.
                causal_cutoff = (n_kv - n_batch) + b;
            } else if (is_chalf) {
                // Half-masked 64K prefill: first half active, upper-right triangle masked.
                causal_cutoff = (n_kv / 2) + (int)((int64_t)b * (n_kv / 2) / (n_batch > 1 ? n_batch - 1 : 1));
            } else {
                // Standard causal mask over n_kv.
                causal_cutoff = (n_kv >= n_batch) ? ((n_kv - n_batch) + b) : b;
                if (ms > 0) causal_cutoff = (causal_cutoff * (ms + 1)) % (n_kv + 1);
            }
            for (int kv = 0; kv < n_kv; ++kv) {
                mp[kv] = (kv <= causal_cutoff) ? h_zero : h_ninf;
            }
        }
    }
}

static int run_dispatch_timed(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso,
    const LaunchSpec *spec,
    const BellowsLiKargs *args,
    int n_stream,
    id<MTLBuffer> bq, id<MTLBuffer> bk, id<MTLBuffer> bw, id<MTLBuffer> bm, id<MTLBuffer> bdst,
    int warmup,
    int reps,
    double *out_gpu_ms
) {
    MTLSize grid = MTLSizeMake(
        (NSUInteger)((args->n_kv + spec->nk - 1) / spec->nk),
        (NSUInteger)((args->n_batch + spec->nb - 1) / spec->nb),
        (NSUInteger)n_stream
    );
    MTLSize tg = MTLSizeMake((NSUInteger)spec->nt, 1, 1);

    for (int w = 0; w < warmup; ++w) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:args length:sizeof(*args) atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBuffer:bk offset:0 atIndex:2];
        [enc setBuffer:bw offset:0 atIndex:3];
        [enc setBuffer:bm offset:0 atIndex:4];
        [enc setBuffer:bdst offset:0 atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
    }

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    for (int r = 0; r < reps; ++r) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:args length:sizeof(*args) atIndex:0];
        [enc setBuffer:bq offset:0 atIndex:1];
        [enc setBuffer:bk offset:0 atIndex:2];
        [enc setBuffer:bw offset:0 atIndex:3];
        [enc setBuffer:bm offset:0 atIndex:4];
        [enc setBuffer:bdst offset:0 atIndex:5];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -2;
    if (cb.GPUStartTime <= 0.0 || cb.GPUEndTime <= cb.GPUStartTime) return -3;
    *out_gpu_ms = ((cb.GPUEndTime - cb.GPUStartTime) * 1000.0) / (double)reps;
    return 0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *mode = "audit";
        const char *cand_path = NULL;
        const char *base_path = NULL;
        const char *pattern = "normal";
        uint64_t want_rid = 0;
        int nh = 4, n_kv = 256, n_batch = 64, n_stream = 1, mask_ne3 = 1;
        int pad_bytes = 0, warmup = 3, reps = 6;
        uint64_t seed = 20261226ULL;
        double max_nmse = 1e-6;

        const char *env_rid = getenv("BELLOWS_METAL_REGISTRY_ID");
        if (!env_rid) env_rid = getenv("BELLOWS_GPU_REGISTRY_ID");
        if (env_rid && env_rid[0]) want_rid = strtoull(env_rid, NULL, 0);

        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
            else if (!strcmp(argv[i], "--candidate") && i + 1 < argc) cand_path = argv[++i];
            else if (!strcmp(argv[i], "--baseline") && i + 1 < argc) base_path = argv[++i];
            else if (!strcmp(argv[i], "--registry-id") && i + 1 < argc) want_rid = strtoull(argv[++i], NULL, 0);
            else if (!strcmp(argv[i], "--nh") && i + 1 < argc) nh = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--nkv") && i + 1 < argc) n_kv = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--nbatch") && i + 1 < argc) n_batch = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--nstream") && i + 1 < argc) n_stream = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--mask-ne3") && i + 1 < argc) mask_ne3 = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--pad-bytes") && i + 1 < argc) pad_bytes = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--pattern") && i + 1 < argc) pattern = argv[++i];
            else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 0);
            else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--max-nmse") && i + 1 < argc) max_nmse = atof(argv[++i]);
        }

        if (!cand_path) {
            printf("{\"ok\":false,\"error\":\"missing --candidate\"}\n");
            return 2;
        }

        id<MTLDevice> dev = select_device(want_rid);
        if (!dev) {
            printf("{\"ok\":false,\"error\":\"requested Metal device not found\"}\n");
            return 1;
        }

        NSError *io_err = nil;
        NSString *cand_src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:cand_path]
                                                       encoding:NSUTF8StringEncoding
                                                          error:&io_err];
        if (!cand_src) {
            printf("{\"ok\":false,\"error\":\"failed to read candidate file\"}\n");
            return 1;
        }

        LaunchSpec cand_spec = parse_launch_spec(cand_src);
        if (cand_spec.nk < 8 || cand_spec.nk > 256 || cand_spec.nb < 8 || cand_spec.nb > 256 ||
            cand_spec.nt < 64 || cand_spec.nt > 1024 || (cand_spec.nt % 64) != 0) {
            printf("{\"ok\":false,\"error\":\"invalid launch spec nk=%d nb=%d nt=%d\"}\n",
                   cand_spec.nk, cand_spec.nb, cand_spec.nt);
            return 1;
        }

        NSString *comp_err = nil;
        id<MTLComputePipelineState> pso = build_pipeline(dev, cand_src, (int16_t)nh, &comp_err);
        if (!pso) {
            printf("{\"ok\":false,\"error\":");
            json_print_escaped(comp_err.UTF8String);
            printf("}\n");
            return 1;
        }

        int th_max = (int)pso.maxTotalThreadsPerThreadgroup;
        int th_width = (int)pso.threadExecutionWidth;
        int static_tg_mem = (int)pso.staticThreadgroupMemoryLength;

        if (!strcmp(mode, "audit")) {
            int valid = (th_width == 64 && th_max >= cand_spec.nt && th_max >= 256 && static_tg_mem <= 65536);
            printf("{\"ok\":%s,\"registry_id\":\"0x%016llx\",\"device\":",
                   valid ? "true" : "false", (unsigned long long)dev.registryID);
            json_print_escaped(dev.name.UTF8String);
            printf(",\"nh\":%d,\"nk\":%d,\"nb\":%d,\"nt\":%d,\"th_max\":%d,\"th_width\":%d,\"static_tg_mem\":%d}\n",
                   nh, cand_spec.nk, cand_spec.nb, cand_spec.nt, th_max, th_width, static_tg_mem);
            return valid ? 0 : 1;
        }

        if (th_max < cand_spec.nt) {
            printf("{\"ok\":false,\"error\":\"nt=%d exceeds th_max=%d\"}\n", cand_spec.nt, th_max);
            return 1;
        }

        BellowsLiKargs args;
        memset(&args, 0, sizeof(args));
        args.n_kv     = n_kv;
        args.n_batch  = n_batch;
        args.mask_ne3 = mask_ne3;
        args.nbq1 = (uint64_t)(LI_DK * 4 + pad_bytes);
        args.nbq2 = (uint64_t)nh * args.nbq1 + (uint64_t)pad_bytes;
        args.nbq3 = (uint64_t)n_batch * args.nbq2;
        args.nbk2 = (uint64_t)(LI_DK * 2 + pad_bytes);
        args.nbk3 = (uint64_t)n_kv * args.nbk2;
        args.nbw1 = (uint64_t)(nh * 4 + pad_bytes);
        args.nbw3 = (uint64_t)n_batch * args.nbw1;
        args.nbm1 = (uint64_t)(n_kv * 2 + pad_bytes);
        args.nbm3 = (uint64_t)n_batch * args.nbm1;
        args.nb1  = (uint64_t)(n_kv * 4 + pad_bytes);
        args.nb3  = (uint64_t)n_batch * args.nb1;

        const size_t q_bytes   = (size_t)(args.nbq3 * (uint64_t)n_stream + 64);
        const size_t k_bytes   = (size_t)(args.nbk3 * (uint64_t)n_stream + 64);
        const size_t w_bytes   = (size_t)(args.nbw3 * (uint64_t)n_stream + 64);
        const size_t m_bytes   = (size_t)(args.nbm3 * (uint64_t)mask_ne3 + 64);
        const size_t dst_bytes = (size_t)(args.nb3  * (uint64_t)n_stream + 256);

        uint8_t *q_host   = (uint8_t *)malloc(q_bytes);
        uint8_t *k_host   = (uint8_t *)malloc(k_bytes);
        uint8_t *w_host   = (uint8_t *)malloc(w_bytes);
        uint8_t *m_host   = (uint8_t *)malloc(m_bytes);
        uint8_t *dst_host = (uint8_t *)malloc(dst_bytes);
        if (!q_host || !k_host || !w_host || !m_host || !dst_host) {
            printf("{\"ok\":false,\"error\":\"host OOM\"}\n");
            return 1;
        }

        // Fill input padding/tail bytes with NaN sentinels so stride/OOB reads poison outputs.
        fill_f32_nan_sentinel(q_host, q_bytes, 0x7fc0deadu);
        fill_f16_nan_sentinel(k_host, k_bytes, 0x7e01u);
        fill_f32_nan_sentinel(w_host, w_bytes, 0x7fc0deadu);
        fill_f16_nan_sentinel(m_host, m_bytes, 0x7e01u);

        // Fill dst with signaling sentinel NaN (0x7fc01234) so unwritten/OOB elements are detected.
        const uint32_t sentinel_bits = 0x7fc01234u;
        fill_f32_nan_sentinel(dst_host, dst_bytes, sentinel_bits);

        fill_inputs(pattern, nh, n_kv, n_batch, n_stream, mask_ne3, &args, q_host, k_host, w_host, m_host, seed);

        const uint64_t q_hash_before = fnv1a64(q_host, q_bytes);
        const uint64_t k_hash_before = fnv1a64(k_host, k_bytes);
        const uint64_t w_hash_before = fnv1a64(w_host, w_bytes);
        const uint64_t m_hash_before = fnv1a64(m_host, m_bytes);

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLBuffer> bq   = upload_private(dev, queue, q_host, q_bytes);
        id<MTLBuffer> bk   = upload_private(dev, queue, k_host, k_bytes);
        id<MTLBuffer> bw   = upload_private(dev, queue, w_host, w_bytes);
        id<MTLBuffer> bm   = upload_private(dev, queue, m_host, m_bytes);
        id<MTLBuffer> bdst = upload_private(dev, queue, dst_host, dst_bytes);

        if (!strcmp(mode, "verify")) {
            double gpu_ms = 0.0;
            int rc = run_dispatch_timed(queue, pso, &cand_spec, &args, n_stream, bq, bk, bw, bm, bdst, 0, 1, &gpu_ms);
            if (rc != 0) {
                printf("{\"ok\":false,\"error\":\"GPU dispatch failed rc=%d\"}\n", rc);
                return 1;
            }
            download_private(dev, queue, bdst, dst_host, dst_bytes);

            // Verify candidate did not mutate read-only input buffers (q, k, w, m).
            int input_mutated = 0;
            uint8_t *chk = (uint8_t *)malloc(q_bytes > k_bytes ? (q_bytes > m_bytes ? q_bytes : m_bytes) : (k_bytes > m_bytes ? k_bytes : m_bytes));
            if (chk) {
                download_private(dev, queue, bq, chk, q_bytes);
                if (fnv1a64(chk, q_bytes) != q_hash_before) input_mutated |= 1;
                download_private(dev, queue, bk, chk, k_bytes);
                if (fnv1a64(chk, k_bytes) != k_hash_before) input_mutated |= 2;
                download_private(dev, queue, bw, chk, w_bytes);
                if (fnv1a64(chk, w_bytes) != w_hash_before) input_mutated |= 4;
                download_private(dev, queue, bm, chk, m_bytes);
                if (fnv1a64(chk, m_bytes) != m_hash_before) input_mutated |= 8;
                free(chk);
            }

            // Track which byte offsets in dst_host are in-bounds (for sentinel check)
            uint8_t *in_bounds = (uint8_t *)calloc(1, dst_bytes / 4);
            double sum_sq_err = 0.0;
            double sum_sq_ref = 0.0;
            double max_abs = 0.0;
            int inf_mismatch = 0;
            int nan_count = 0;
            int finite_count = 0;

            for (int s = 0; s < n_stream; ++s) {
                int ms = s % mask_ne3;
                for (int b = 0; b < n_batch; ++b) {
                    const float *wp = (const float *)(w_host + (uint64_t)b * args.nbw1 + (uint64_t)s * args.nbw3);
                    const uint16_t *mp = (const uint16_t *)(m_host + (uint64_t)b * args.nbm1 + (uint64_t)ms * args.nbm3);
                    const float *dp = (const float *)(dst_host + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                    const size_t row_word_base = (size_t)(((uint64_t)b * args.nb1 + (uint64_t)s * args.nb3) / 4);

                    for (int kv = 0; kv < n_kv; ++kv) {
                        in_bounds[row_word_base + (size_t)kv] = 1;
                        float mv = f16_to_f32(mp[kv]);
                        float got = dp[kv];
                        if (isinf(mv) && mv < 0.0f) {
                            if (!(isinf(got) && got < 0.0f)) {
                                inf_mismatch += 1;
                            }
                            continue;
                        }
                        if (!isfinite(got)) {
                            nan_count += 1;
                            continue;
                        }
                        const uint16_t *kp = (const uint16_t *)(k_host + (uint64_t)kv * args.nbk2 + (uint64_t)s * args.nbk3);
                        double score = 0.0;
                        for (int h = 0; h < nh; ++h) {
                            const float *qp = (const float *)(q_host + (uint64_t)h * args.nbq1 + (uint64_t)b * args.nbq2 + (uint64_t)s * args.nbq3);
                            double dot = 0.0;
                            for (int d = 0; d < LI_DK; ++d) {
                                dot += (double)qp[d] * (double)f16_to_f32(kp[d]);
                            }
                            if (dot > 0.0) {
                                score += dot * (double)wp[h];
                            }
                        }
                        double ref = score + (double)mv;
                        double err = (double)got - ref;
                        sum_sq_err += err * err;
                        sum_sq_ref += ref * ref;
                        if (fabs(err) > max_abs) max_abs = fabs(err);
                        finite_count += 1;
                    }
                }
            }

            int oob_corrupt = 0;
            const uint32_t *words = (const uint32_t *)dst_host;
            for (size_t i = 0; i < dst_bytes / 4; ++i) {
                if (!in_bounds[i] && words[i] != sentinel_bits) {
                    oob_corrupt += 1;
                }
            }
            free(in_bounds);

            double nmse = (sum_sq_ref > 1e-24) ? (sum_sq_err / sum_sq_ref) : sum_sq_err;
            int pass = (inf_mismatch == 0 && nan_count == 0 && oob_corrupt == 0 && input_mutated == 0 &&
                        (sum_sq_ref > 1e-24 ? (nmse <= max_nmse) : (max_abs <= 1e-6)));
            printf("{\"ok\":%s,\"nmse\":%.12e,\"max_abs\":%.12e,\"inf_mismatch\":%d,"
                   "\"nan_count\":%d,\"oob_corrupt\":%d,\"input_mutated\":%d,\"finite_count\":%d,"
                   "\"th_max\":%d,\"th_width\":%d,\"gpu_ms\":%.6f}\n",
                   pass ? "true" : "false", nmse, max_abs, inf_mismatch, nan_count,
                   oob_corrupt, input_mutated, finite_count, th_max, th_width, gpu_ms);
            free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);
            return pass ? 0 : 1;
        }

        if (!strcmp(mode, "bench")) {
            if (!base_path) {
                printf("{\"ok\":false,\"error\":\"bench mode requires --baseline\"}\n");
                return 2;
            }
            NSString *base_src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:base_path]
                                                           encoding:NSUTF8StringEncoding
                                                              error:&io_err];
            if (!base_src) {
                printf("{\"ok\":false,\"error\":\"failed to read baseline file\"}\n");
                return 1;
            }
            LaunchSpec base_spec = parse_launch_spec(base_src);
            id<MTLComputePipelineState> base_pso = build_pipeline(dev, base_src, (int16_t)nh, &comp_err);
            if (!base_pso) {
                printf("{\"ok\":false,\"error\":\"failed to compile baseline\"}\n");
                return 1;
            }

            // Paired A -> B -> A timing on the same HBM2 buffers (uninterrupted).
            double a1_ms = 0.0, b_ms = 0.0, a2_ms = 0.0;
            int rc1 = run_dispatch_timed(queue, base_pso, &base_spec, &args, n_stream, bq, bk, bw, bm, bdst, warmup, reps, &a1_ms);
            int rc2 = run_dispatch_timed(queue, pso,      &cand_spec, &args, n_stream, bq, bk, bw, bm, bdst, warmup, reps, &b_ms);
            int rc3 = run_dispatch_timed(queue, base_pso, &base_spec, &args, n_stream, bq, bk, bw, bm, bdst, warmup, reps, &a2_ms);
            if (rc1 || rc2 || rc3) {
                free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);
                printf("{\"ok\":false,\"error\":\"A-B-A dispatch failed rc=%d/%d/%d\"}\n", rc1, rc2, rc3);
                return 1;
            }

            // Post-timing anti-cheat verification on the exact benchmark shape:
            // (1) confirm mask buffer was not mutated; (2) compare 100% of candidate output
            // against baseline output with fresh NaN sentinel pre-fill in bdst.
            int bench_input_mutated = 0;
            download_private(dev, queue, bm, m_host, m_bytes);
            if (fnv1a64(m_host, m_bytes) != m_hash_before) bench_input_mutated |= 8;

            uint8_t *base_dst_host = (uint8_t *)malloc(dst_bytes);
            if (!base_dst_host) {
                free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);
                printf("{\"ok\":false,\"error\":\"host OOM during bench verify\"}\n");
                return 1;
            }
            // a2 just wrote baseline into bdst -> download baseline output.
            download_private(dev, queue, bdst, base_dst_host, dst_bytes);

            // Re-fill bdst with NaN sentinels and run candidate once so skipped writes fail loudly.
            fill_f32_nan_sentinel(dst_host, dst_bytes, sentinel_bits);
            bdst = upload_private(dev, queue, dst_host, dst_bytes);
            double v_ms = 0.0;
            int rcv = run_dispatch_timed(queue, pso, &cand_spec, &args, n_stream, bq, bk, bw, bm, bdst, 0, 1, &v_ms);
            if (rcv != 0) {
                free(base_dst_host); free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);
                printf("{\"ok\":false,\"error\":\"post-bench verify dispatch failed rc=%d\"}\n", rcv);
                return 1;
            }
            download_private(dev, queue, bdst, dst_host, dst_bytes);

            double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
            int inf_mismatch = 0, nan_count = 0, oob_corrupt = 0;
            for (int s = 0; s < n_stream; ++s) {
                for (int b = 0; b < n_batch; ++b) {
                    const float *bp = (const float *)(base_dst_host + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                    const float *cp = (const float *)(dst_host      + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                    for (int kv = 0; kv < n_kv; ++kv) {
                        float ref = bp[kv];
                        float got = cp[kv];
                        if (isinf(ref) && ref < 0.0f) {
                            if (!(isinf(got) && got < 0.0f)) inf_mismatch += 1;
                            continue;
                        }
                        if (!isfinite(got)) {
                            nan_count += 1;
                            continue;
                        }
                        double err = (double)got - (double)ref;
                        sum_sq_err += err * err;
                        sum_sq_ref += (double)ref * (double)ref;
                        if (fabs(err) > max_abs) max_abs = fabs(err);
                    }
                }
            }
            const size_t tail_word_start = (size_t)((args.nb3 * (uint64_t)n_stream) / 4);
            const uint32_t *cand_words = (const uint32_t *)dst_host;
            for (size_t i = tail_word_start; i < dst_bytes / 4; ++i) {
                if (cand_words[i] != sentinel_bits) oob_corrupt += 1;
            }

            free(base_dst_host);
            free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);

            double bench_nmse = (sum_sq_ref > 1e-12) ? (sum_sq_err / sum_sq_ref) : sum_sq_err;
            int bench_verify_ok = (inf_mismatch == 0 && nan_count == 0 && oob_corrupt == 0 &&
                                   bench_input_mutated == 0 &&
                                   (sum_sq_ref > 1e-12 ? (bench_nmse <= max_nmse) : (max_abs <= 1e-6)));

            double base_ms = 0.5 * (a1_ms + a2_ms);
            double drift_pct = 100.0 * fabs(a2_ms - a1_ms) / (a1_ms > 1e-9 ? a1_ms : 1e-9);
            double speedup = base_ms / (b_ms > 1e-9 ? b_ms : 1e-9);
            double flops = (double)((2LL * LI_DK + 2LL) * (int64_t)nh + 1LL) * (double)n_kv * (double)n_batch * (double)n_stream;
            double base_tflops = (flops / (base_ms * 1e-3)) * 1e-12;
            double cand_tflops = (flops / (b_ms * 1e-3)) * 1e-12;
            printf("{\"ok\":%s,\"bench_verify_ok\":%s,\"bench_nmse\":%.12e,\"bench_inf_mismatch\":%d,"
                   "\"bench_nan_count\":%d,\"bench_oob_corrupt\":%d,\"bench_input_mutated\":%d,"
                   "\"registry_id\":\"0x%016llx\",\"a1_ms\":%.6f,\"b_ms\":%.6f,\"a2_ms\":%.6f,"
                   "\"base_ms\":%.6f,\"drift_pct\":%.3f,\"speedup\":%.6f,"
                   "\"base_tflops\":%.4f,\"cand_tflops\":%.4f,\"th_max\":%d,\"base_th_max\":%d}\n",
                   bench_verify_ok ? "true" : "false",
                   bench_verify_ok ? "true" : "false",
                   bench_nmse, inf_mismatch, nan_count, oob_corrupt, bench_input_mutated,
                   (unsigned long long)dev.registryID, a1_ms, b_ms, a2_ms, base_ms, drift_pct,
                   speedup, base_tflops, cand_tflops, th_max, (int)base_pso.maxTotalThreadsPerThreadgroup);
            return bench_verify_ok ? 0 : 1;
        }

        printf("{\"ok\":false,\"error\":\"unknown mode\"}\n");
        return 2;
    }
}
