// Frozen standalone Metal micro-judge v2 harness for NemoChonk LIGHTNING_INDEXER (DK=128, K=F16).
// Extends v1 (StorageModePrivate HBM2 buffers, NaN sentinels, input immutability, FP64 oracle,
// batched GPUEndTime - GPUStartTime A-B-A timing) with:
//   - Production Metal TOP_K radix-select (kernel_top_k_f32_i32 from argsort.metal)
//   - Production Metal TOP_K_MASK (kernel_top_k_mask_fill + kernel_top_k_mask from misc.metal)
//   - Independent stable CPU selector (exact ggml_top_k_f2ui + lowest-index tie policy)
//   - Selection-aware metrics (strict overlap, tie-aware recall, non-tied substitutions, regret,
//     boundary gaps, near-tie bins, duplicates, invalid IDs, masked leaks, combined mask audit)
//   - Mandatory deterministic rank-flip, tie, cancellation, mixed-slice, late-outlier, and
//     underfilled fixtures plus binary real-activation replay mode.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#include <dispatch/dispatch.h>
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
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  top_k;
} BellowsTopKKargs;

typedef struct {
    int32_t  n_kv;
    int32_t  m1;
    int32_t  m2;
    int32_t  m3;
    int32_t  n_top;
    int32_t  n_pick;
    int32_t  n_blk;
    int32_t  n_extra;
    int64_t  n_elems;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t nbm1;
    uint64_t nbm2;
    uint64_t nbm3;
    uint64_t nbk0;
    uint64_t nbk1;
    uint64_t nbk2;
    uint64_t nbk3;
    uint64_t nbs0;
    uint64_t nbs1;
    uint64_t nbs2;
    uint64_t nbs3;
    uint64_t nbb0;
    uint64_t nbb1;
    uint64_t nbe0;
    uint64_t nbe1;
    uint64_t nbe2;
    uint64_t nbe3;
} BellowsTopKMaskKargs;

typedef struct {
    int nk;
    int nb;
    int nt;
} LaunchSpec;

// Verbatim production Metal selector and mask kernels from bellows-llama argsort.metal & misc.metal.
static NSString * const kSelectorMSL = @"\n"
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct ggml_metal_kargs_top_k {\n"
"    int32_t  ne00;\n"
"    int32_t  ne01;\n"
"    int32_t  ne02;\n"
"    int32_t  ne03;\n"
"    uint64_t nb01;\n"
"    uint64_t nb02;\n"
"    uint64_t nb03;\n"
"    int32_t  top_k;\n"
"};\n"
"\n"
"struct ggml_metal_kargs_top_k_mask {\n"
"    int32_t  n_kv;\n"
"    int32_t  m1;\n"
"    int32_t  m2;\n"
"    int32_t  m3;\n"
"    int32_t  n_top;\n"
"    int32_t  n_pick;\n"
"    int32_t  n_blk;\n"
"    int32_t  n_extra;\n"
"    int64_t  n_elems;\n"
"    uint64_t nb1;\n"
"    uint64_t nb2;\n"
"    uint64_t nb3;\n"
"    uint64_t nbm1;\n"
"    uint64_t nbm2;\n"
"    uint64_t nbm3;\n"
"    uint64_t nbk0;\n"
"    uint64_t nbk1;\n"
"    uint64_t nbk2;\n"
"    uint64_t nbk3;\n"
"    uint64_t nbs0;\n"
"    uint64_t nbs1;\n"
"    uint64_t nbs2;\n"
"    uint64_t nbs3;\n"
"    uint64_t nbb0;\n"
"    uint64_t nbb1;\n"
"    uint64_t nbe0;\n"
"    uint64_t nbe1;\n"
"    uint64_t nbe2;\n"
"    uint64_t nbe3;\n"
"};\n"
"\n"
"static inline uint ggml_top_k_f2ui(float x) {\n"
"    uint y = as_type<uint>(x);\n"
"    const uint ax = y & 0x7FFFFFFFu;\n"
"    if (ax > 0x7F800000u) return 0u;\n"
"    if (ax == 0u) return 0x80000000u;\n"
"    if ((y & 0x80000000u) != 0u) y ^= 0xFFFFFFFFu;\n"
"    else y |= 0x80000000u;\n"
"    return y;\n"
"}\n"
"\n"
"kernel void kernel_top_k_f32_i32(\n"
"        constant ggml_metal_kargs_top_k & args [[buffer(0)]],\n"
"        device const char * src0               [[buffer(1)]],\n"
"        device int32_t * dst                   [[buffer(2)]],\n"
"        threadgroup atomic_uint * histo        [[threadgroup(0)]],\n"
"        threadgroup uint * sh_bucket           [[threadgroup(1)]],\n"
"        threadgroup uint * sh_above            [[threadgroup(2)]],\n"
"        uint3 tgpig [[threadgroup_position_in_grid]],\n"
"        ushort3 tpitg [[thread_position_in_threadgroup]],\n"
"        ushort3 ntg [[threads_per_threadgroup]],\n"
"        ushort tiisg [[thread_index_in_simdgroup]],\n"
"        ushort sgitg [[simdgroup_index_in_threadgroup]],\n"
"        ushort sgptg [[threads_per_simdgroup]],\n"
"        ushort nsgitg [[simdgroups_per_threadgroup]]) {\n"
"    const uint ncols = args.ne00;\n"
"    const uint top_k = args.top_k;\n"
"    const uint i01   = tgpig[0];\n"
"    const uint i02   = tgpig[1];\n"
"    const uint i03   = tgpig[2];\n"
"    device const float * src0_row = (device const float *)(src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);\n"
"    device int32_t * dst_row = dst + top_k*(i01 + args.ne01*i02 + args.ne01*args.ne02*i03);\n"
"    const uint tid = tpitg.x;\n"
"    const uint ntg_x = ntg.x;\n"
"    const uint lane = tiisg;\n"
"    const uint wg = sgitg;\n"
"    const uint sw = sgptg;\n"
"    const uint nw = nsgitg;\n"
"    uint prefix = 0;\n"
"    uint desired = top_k;\n"
"    for (int shift = 24; shift >= 0; shift -= 8) {\n"
"        for (uint i = tid; i < 256; i += ntg_x) {\n"
"            atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        const uint hi_mask = (shift + 8 >= 32) ? 0u : (0xFFFFFFFFu << uint(shift + 8));\n"
"        const uint prefix_hi = prefix & hi_mask;\n"
"        for (uint i = tid; i < ncols; i += ntg_x) {\n"
"            const uint key = ggml_top_k_f2ui(src0_row[i]);\n"
"            if ((key & hi_mask) == prefix_hi) {\n"
"                atomic_fetch_add_explicit(&histo[(key >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        if (wg == 0u) {\n"
"            const uint bpl = 256u / sw;\n"
"            const uint top = 255u - bpl*lane;\n"
"            uint sum = 0u;\n"
"            for (uint j = 0u; j < bpl; ++j) sum += atomic_load_explicit(&histo[top - j], memory_order_relaxed);\n"
"            uint acc = simd_prefix_exclusive_sum(sum);\n"
"            if (acc < desired && acc + sum >= desired) {\n"
"                uint b = top;\n"
"                for (uint j = 0u; j < bpl; ++j) {\n"
"                    const uint c = atomic_load_explicit(&histo[top - j], memory_order_relaxed);\n"
"                    if (acc + c >= desired) { b = top - j; break; }\n"
"                    acc += c;\n"
"                }\n"
"                *sh_bucket = b;\n"
"                *sh_above  = acc;\n"
"            }\n"
"        }\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"        prefix |= *sh_bucket << uint(shift);\n"
"        desired -= *sh_above;\n"
"        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    }\n"
"    const uint threshold = prefix;\n"
"    const uint chunk = (ncols + nw - 1u) / nw;\n"
"    const uint wlo = wg * chunk;\n"
"    const uint whi = min(wlo + chunk, ncols);\n"
"    const uint wlen = wlo < whi ? whi - wlo : 0u;\n"
"    const uint nstep = (wlen + sw - 1u) / sw;\n"
"    uint ca = 0u;\n"
"    uint ct = 0u;\n"
"    for (uint i = wlo + lane; i < whi; i += sw) {\n"
"        const uint key = ggml_top_k_f2ui(src0_row[i]);\n"
"        ca += (key >  threshold) ? 1u : 0u;\n"
"        ct += (key == threshold) ? 1u : 0u;\n"
"    }\n"
"    const uint wca = simd_sum(ca);\n"
"    const uint wct = simd_sum(ct);\n"
"    if (lane == 0u) {\n"
"        atomic_store_explicit(&histo[wg], wca, memory_order_relaxed);\n"
"        atomic_store_explicit(&histo[64u + wg], wct, memory_order_relaxed);\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    if (wg == 0u) {\n"
"        const bool valid = lane < nw;\n"
"        const uint sa = valid ? atomic_load_explicit(&histo[lane], memory_order_relaxed) : 0u;\n"
"        const uint st = valid ? atomic_load_explicit(&histo[64u + lane], memory_order_relaxed) : 0u;\n"
"        const uint ea = simd_prefix_exclusive_sum(sa);\n"
"        const uint et = simd_prefix_exclusive_sum(st);\n"
"        if (valid) {\n"
"            atomic_store_explicit(&histo[lane], ea, memory_order_relaxed);\n"
"            atomic_store_explicit(&histo[64u + lane], et, memory_order_relaxed);\n"
"        }\n"
"        const uint ta = simd_sum(sa);\n"
"        const uint tt = simd_sum(st);\n"
"        if (lane == 0u) { *sh_bucket = ta; *sh_above = tt; }\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"    const uint above_total = *sh_bucket;\n"
"    const uint tie_total = *sh_above;\n"
"    const uint base_wa = atomic_load_explicit(&histo[wg], memory_order_relaxed);\n"
"    const uint base_wt = above_total + atomic_load_explicit(&histo[64u + wg], memory_order_relaxed);\n"
"    const uint excl_a = simd_prefix_exclusive_sum(ca);\n"
"    const uint excl_t = simd_prefix_exclusive_sum(ct);\n"
"    if (tie_total <= top_k - above_total) {\n"
"        uint na = 0u, nt = 0u;\n"
"        for (uint i = wlo + lane; i < whi; i += sw) {\n"
"            const uint key = ggml_top_k_f2ui(src0_row[i]);\n"
"            if (key > threshold) { dst_row[base_wa + excl_a + na] = (int32_t)i; ++na; }\n"
"            else if (key == threshold) { dst_row[base_wt + excl_t + nt] = (int32_t)i; ++nt; }\n"
"        }\n"
"    } else {\n"
"        uint na = 0u;\n"
"        for (uint i = wlo + lane; i < whi; i += sw) {\n"
"            if (ggml_top_k_f2ui(src0_row[i]) > threshold) { dst_row[base_wa + excl_a + na] = (int32_t)i; ++na; }\n"
"        }\n"
"        uint tt = 0u;\n"
"        for (uint s = 0u; s < nstep; ++s) {\n"
"            const uint i = wlo + sw*s + lane;\n"
"            const bool ok = i < whi;\n"
"            const bool t = ok && ggml_top_k_f2ui(src0_row[i]) == threshold;\n"
"            const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint)t);\n"
"            if (t && pos < top_k) dst_row[pos] = (int32_t)i;\n"
"            tt += simd_sum((uint)t);\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"kernel void kernel_top_k_mask_fill_f16(\n"
"        constant ggml_metal_kargs_top_k_mask & args [[buffer(0)]],\n"
"        device char * dst                           [[buffer(1)]],\n"
"        uint tid [[thread_position_in_grid]],\n"
"        uint ntot [[threads_per_grid]]) {\n"
"    const half ninf = half(-INFINITY);\n"
"    device half * dst_t = (device half *)dst;\n"
"    for (int64_t i = tid; i < args.n_elems; i += ntot) {\n"
"        dst_t[i] = ninf;\n"
"    }\n"
"}\n"
"\n"
"kernel void kernel_top_k_mask_f16(\n"
"        constant ggml_metal_kargs_top_k_mask & args [[buffer(0)]],\n"
"        device const char * mask                    [[buffer(1)]],\n"
"        device const char * top_k                   [[buffer(2)]],\n"
"        device char * dst                           [[buffer(3)]],\n"
"        uint3 tgpig [[threadgroup_position_in_grid]],\n"
"        uint3 tpitg [[thread_position_in_threadgroup]],\n"
"        uint3 ntg_max [[threads_per_threadgroup]]) {\n"
"    const int i1 = tgpig.x;\n"
"    const int i2 = tgpig.y;\n"
"    const int i3 = tgpig.z;\n"
"    const int tiitg = tpitg.x;\n"
"    const int ntg = ntg_max.x;\n"
"    device const half * mask_row = (device const half *)(mask + (i1 % args.m1)*args.nbm1 + (i2 % args.m2)*args.nbm2 + (i3 % args.m3)*args.nbm3);\n"
"    device half * dst_row = (device half *)(dst + i1*args.nb1 + i2*args.nb2 + i3*args.nb3);\n"
"    device const char * top_k_row = top_k + i1*args.nbk1 + i2*args.nbk2 + i3*args.nbk3;\n"
"    for (int i = tiitg; i < args.n_top; i += ntg) {\n"
"        const int32_t p = *(device const int32_t *)(top_k_row + i*args.nbk0);\n"
"        if (p < 0 || p >= args.n_pick) continue;\n"
"        if (p < args.n_kv) dst_row[p] = mask_row[p];\n"
"    }\n"
"}\n";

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

static uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp  = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | 0x7e00u | (mant >> 13));
    }
    int32_t hexp = (int32_t)exp - 127 + 15;
    if (hexp >= 31) return (uint16_t)(sign | 0x7c00u);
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

static uint32_t cpu_top_k_f2ui(float x) {
    uint32_t y = 0;
    memcpy(&y, &x, sizeof(y));
    const uint32_t ax = y & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) return 0u;
    if (ax == 0u) return 0x80000000u;
    if ((y & 0x80000000u) != 0u) y ^= 0xFFFFFFFFu;
    else y |= 0x80000000u;
    return y;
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
        if (d.registryID != disp_rid) fallback = d;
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
    int math_safe,
    NSString **err_out
) {
    MTLCompileOptions *opts = [MTLCompileOptions new];
#if defined(__MAC_15_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_15_0
    if (@available(macOS 15.0, *)) {
        opts.mathMode = math_safe ? MTLMathModeSafe : MTLMathModeFast;
    }
#else
    (void)math_safe;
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

typedef struct {
    id<MTLComputePipelineState> topk_pso;
    id<MTLComputePipelineState> mask_fill_pso;
    id<MTLComputePipelineState> mask_scatter_pso;
} SelectorPipelines;

static int build_selector_pipelines(id<MTLDevice> dev, SelectorPipelines *out, NSString **err_out) {
    MTLCompileOptions *opts = [MTLCompileOptions new];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSelectorMSL options:opts error:&err];
    if (!lib) {
        *err_out = err ? err.localizedDescription : @"failed to compile selector MSL";
        return -1;
    }
    id<MTLFunction> f_tk = [lib newFunctionWithName:@"kernel_top_k_f32_i32"];
    id<MTLFunction> f_mf = [lib newFunctionWithName:@"kernel_top_k_mask_fill_f16"];
    id<MTLFunction> f_ms = [lib newFunctionWithName:@"kernel_top_k_mask_f16"];
    if (!f_tk || !f_mf || !f_ms) {
        *err_out = @"missing selector kernel function";
        return -1;
    }
    out->topk_pso = [dev newComputePipelineStateWithFunction:f_tk error:&err];
    if (!out->topk_pso) { *err_out = err.localizedDescription; return -1; }
    out->mask_fill_pso = [dev newComputePipelineStateWithFunction:f_mf error:&err];
    if (!out->mask_fill_pso) { *err_out = err.localizedDescription; return -1; }
    out->mask_scatter_pso = [dev newComputePipelineStateWithFunction:f_ms error:&err];
    if (!out->mask_scatter_pso) { *err_out = err.localizedDescription; return -1; }
    return 0;
}

static id<MTLBuffer> upload_private(id<MTLDevice> dev, id<MTLCommandQueue> queue, const void *host_data, size_t nbytes) {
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

static void download_private(id<MTLDevice> dev, id<MTLCommandQueue> queue, id<MTLBuffer> priv, void *host_dst, size_t nbytes) {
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
    for (size_t i = 0; i < nbytes / 4; ++i) ((uint32_t *)buf)[i] = sentinel_bits;
}

static void fill_f16_nan_sentinel(uint8_t *buf, size_t nbytes, uint16_t sentinel_bits) {
    for (size_t i = 0; i < nbytes / 2; ++i) ((uint16_t *)buf)[i] = sentinel_bits;
}

static int run_dispatch_timed(
    id<MTLCommandQueue> queue,
    id<MTLComputePipelineState> pso,
    const LaunchSpec *spec,
    const BellowsLiKargs *args,
    int n_stream,
    id<MTLBuffer> bq, id<MTLBuffer> bk, id<MTLBuffer> bw, id<MTLBuffer> bm, id<MTLBuffer> bdst,
    id<MTLBuffer> bcounters,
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
        if (bcounters != nil) [enc setBuffer:bcounters offset:0 atIndex:6];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return -1;
    }

    if (bcounters != nil) {
        memset(bcounters.contents, 0, bcounters.length);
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
        if (bcounters != nil) [enc setBuffer:bcounters offset:0 atIndex:6];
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

static int run_metal_selector_and_mask(
    id<MTLDevice> dev,
    id<MTLCommandQueue> queue,
    const SelectorPipelines *sel,
    id<MTLBuffer> bscores,
    id<MTLBuffer> bmask,
    const BellowsLiKargs *args,
    int n_stream,
    int k_sel,
    int32_t *out_ids,
    uint16_t *out_mask,
    double *out_topk_ms,
    double *out_mask_ms
) {
    const int n_kv = args->n_kv;
    const int n_batch = args->n_batch;
    const size_t ids_bytes = (size_t)k_sel * (size_t)n_batch * (size_t)n_stream * sizeof(int32_t);
    const size_t mask_out_bytes = (size_t)n_kv * (size_t)n_batch * (size_t)n_stream * sizeof(uint16_t);
    id<MTLBuffer> bids = [dev newBufferWithLength:ids_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bout_mask = [dev newBufferWithLength:mask_out_bytes options:MTLResourceStorageModePrivate];

    // 1. kernel_top_k_f32_i32
    BellowsTopKKargs tk_args;
    memset(&tk_args, 0, sizeof(tk_args));
    tk_args.ne00 = n_kv;
    tk_args.ne01 = n_batch;
    tk_args.ne02 = 1;
    tk_args.ne03 = n_stream;
    tk_args.nb01 = args->nb1;
    tk_args.nb02 = args->nb3;
    tk_args.nb03 = args->nb3;
    tk_args.top_k = k_sel;

    const int sw = (int)sel->topk_pso.threadExecutionWidth;
    int nth_tk = (int)sel->topk_pso.maxTotalThreadsPerThreadgroup;
    if (nth_tk > 1024) nth_tk = 1024;
    nth_tk = (nth_tk / sw) * sw;
    if (nth_tk < sw) nth_tk = sw;

    id<MTLCommandBuffer> cb1 = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
    [enc1 setComputePipelineState:sel->topk_pso];
    [enc1 setBytes:&tk_args length:sizeof(tk_args) atIndex:0];
    [enc1 setBuffer:bscores offset:0 atIndex:1];
    [enc1 setBuffer:bids offset:0 atIndex:2];
    [enc1 setThreadgroupMemoryLength:256 * sizeof(uint32_t) atIndex:0];
    [enc1 setThreadgroupMemoryLength:16 atIndex:1];
    [enc1 setThreadgroupMemoryLength:16 atIndex:2];
    [enc1 dispatchThreadgroups:MTLSizeMake((NSUInteger)n_batch, 1, (NSUInteger)n_stream)
         threadsPerThreadgroup:MTLSizeMake((NSUInteger)nth_tk, 1, 1)];
    [enc1 endEncoding];
    [cb1 commit];
    [cb1 waitUntilCompleted];
    if (cb1.status != MTLCommandBufferStatusCompleted) return -1;
    if (out_topk_ms) *out_topk_ms = (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;

    // 2. kernel_top_k_mask_fill_f16 + kernel_top_k_mask_f16
    BellowsTopKMaskKargs mk_args;
    memset(&mk_args, 0, sizeof(mk_args));
    mk_args.n_kv = n_kv;
    mk_args.m1 = n_batch;
    mk_args.m2 = 1;
    mk_args.m3 = args->mask_ne3;
    mk_args.n_top = k_sel;
    mk_args.n_pick = n_kv;
    mk_args.n_elems = (int64_t)n_kv * (int64_t)n_batch * (int64_t)n_stream;
    mk_args.nb1 = (uint64_t)n_kv * sizeof(uint16_t);
    mk_args.nb2 = (uint64_t)n_batch * mk_args.nb1;
    mk_args.nb3 = mk_args.nb2;
    mk_args.nbm1 = args->nbm1;
    mk_args.nbm2 = args->nbm3;
    mk_args.nbm3 = args->nbm3;
    mk_args.nbk0 = sizeof(int32_t);
    mk_args.nbk1 = (uint64_t)k_sel * sizeof(int32_t);
    mk_args.nbk2 = (uint64_t)n_batch * mk_args.nbk1;
    mk_args.nbk3 = mk_args.nbk2;

    id<MTLCommandBuffer> cb2 = [queue commandBuffer];
    {
        id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
        int nth_f = sw;
        int max_f = (int)sel->mask_fill_pso.maxTotalThreadsPerThreadgroup;
        while (nth_f < max_f && nth_f < mk_args.n_elems) nth_f *= 2;
        if (nth_f > max_f) nth_f = max_f;
        NSUInteger ntg_f = (NSUInteger)((mk_args.n_elems + nth_f - 1) / nth_f);
        [enc setComputePipelineState:sel->mask_fill_pso];
        [enc setBytes:&mk_args length:sizeof(mk_args) atIndex:0];
        [enc setBuffer:bout_mask offset:0 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(ntg_f, 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)nth_f, 1, 1)];
        [enc endEncoding];
    }
    {
        id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
        int nth_s = sw;
        int max_s = (int)sel->mask_scatter_pso.maxTotalThreadsPerThreadgroup;
        if (max_s > 512) max_s = 512;
        while (nth_s < max_s && nth_s < k_sel) nth_s *= 2;
        if (nth_s > max_s) nth_s = max_s;
        [enc setComputePipelineState:sel->mask_scatter_pso];
        [enc setBytes:&mk_args length:sizeof(mk_args) atIndex:0];
        [enc setBuffer:bmask offset:0 atIndex:1];
        [enc setBuffer:bids offset:0 atIndex:2];
        [enc setBuffer:bout_mask offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)n_batch, 1, (NSUInteger)n_stream)
            threadsPerThreadgroup:MTLSizeMake((NSUInteger)nth_s, 1, 1)];
        [enc endEncoding];
    }
    [cb2 commit];
    [cb2 waitUntilCompleted];
    if (cb2.status != MTLCommandBufferStatusCompleted) return -2;
    if (out_mask_ms) *out_mask_ms = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;

    download_private(dev, queue, bids, out_ids, ids_bytes);
    download_private(dev, queue, bout_mask, out_mask, mask_out_bytes);
    return 0;
}

static void fill_inputs(
    const char *pattern,
    int nh, int n_kv, int n_batch, int n_stream, int mask_ne3, int top_k_cfg,
    const BellowsLiKargs *args,
    uint8_t *q_buf, uint8_t *k_buf, uint8_t *w_buf, uint8_t *m_buf,
    uint64_t seed,
    int *out_pos_a,
    int *out_pos_b
) {
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    const uint16_t h_zero = f32_to_f16(0.0f);
    const uint16_t h_ninf = f32_to_f16(-INFINITY);
    if (out_pos_a) *out_pos_a = -1;
    if (out_pos_b) *out_pos_b = -1;

    const int is_rank_flip          = strcmp(pattern, "rank_flip") == 0;
    const int is_rank_flip_suffix   = strcmp(pattern, "rank_flip_suffix") == 0;
    const int is_rank_flip_permuted = strcmp(pattern, "rank_flip_permuted") == 0;
    const int is_exact_tie          = strcmp(pattern, "exact_boundary_tie") == 0;
    const int is_near_ties_multi    = strcmp(pattern, "near_ties_multiscale") == 0;
    const int is_signs_cancel       = strcmp(pattern, "signs_cancellation") == 0;
    const int is_mixed_slice        = strcmp(pattern, "mixed_slice_guard") == 0;
    const int is_late_q_outlier     = strcmp(pattern, "late_q_outlier") == 0;
    const int is_underfilled        = strcmp(pattern, "underfilled") == 0;

    if (is_rank_flip || is_rank_flip_suffix || is_rank_flip_permuted) {
        // Mandatory KDA-1 reviewer counterexample:
        // Q[h=0] = [33/32, 1,1,1,1,1,1,1, 0...], other heads 0; W = [1,0,0,0]
        // 2047 leaders = [0, 2, 0...], A = [129/128, 0...], B = [0, 133/128, 0,0,0,0, 1/8192, 0...], rest 0.
        const int k_leaders = (top_k_cfg > 1 && top_k_cfg < n_kv) ? (top_k_cfg - 1) : 2047;
        for (int s = 0; s < n_stream; ++s) {
            for (int b = 0; b < n_batch; ++b) {
                float *wp = (float *)(w_buf + (uint64_t)b * args->nbw1 + (uint64_t)s * args->nbw3);
                for (int h = 0; h < nh; ++h) {
                    wp[h] = (h == 0) ? 1.0f : 0.0f;
                    float *qp = (float *)(q_buf + (uint64_t)h * args->nbq1 + (uint64_t)b * args->nbq2 + (uint64_t)s * args->nbq3);
                    memset(qp, 0, LI_DK * sizeof(float));
                    if (h == 0) {
                        qp[0] = 33.0f / 32.0f;
                        for (int d = 1; d < 8; ++d) qp[d] = 1.0f;
                    }
                }
            }
            int *perm = (int *)malloc((size_t)n_kv * sizeof(int));
            for (int i = 0; i < n_kv; ++i) perm[i] = i;
            if (is_rank_flip_permuted) {
                for (int i = n_kv - 1; i > 0; --i) {
                    int j = (int)(xorshift64(&rng) % (uint64_t)(i + 1));
                    int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
                }
            }
            if (s == 0) {
                if (out_pos_a) *out_pos_a = perm[k_leaders];
                if (out_pos_b) *out_pos_b = perm[k_leaders + 1];
            }
            for (int kv = 0; kv < n_kv; ++kv) {
                uint16_t *kp = (uint16_t *)(k_buf + (uint64_t)kv * args->nbk2 + (uint64_t)s * args->nbk3);
                for (int d = 0; d < LI_DK; ++d) kp[d] = h_zero;
            }
            for (int r = 0; r < k_leaders; ++r) {
                uint16_t *kp = (uint16_t *)(k_buf + (uint64_t)perm[r] * args->nbk2 + (uint64_t)s * args->nbk3);
                kp[1] = f32_to_f16(2.0f);
            }
            {
                uint16_t *kp_a = (uint16_t *)(k_buf + (uint64_t)perm[k_leaders] * args->nbk2 + (uint64_t)s * args->nbk3);
                kp_a[0] = f32_to_f16(129.0f / 128.0f);
            }
            {
                uint16_t *kp_b = (uint16_t *)(k_buf + (uint64_t)perm[k_leaders + 1] * args->nbk2 + (uint64_t)s * args->nbk3);
                kp_b[1] = f32_to_f16(133.0f / 128.0f);
                kp_b[6] = f32_to_f16(1.0f / 8192.0f);
            }
            free(perm);
        }
        for (int ms = 0; ms < mask_ne3; ++ms) {
            for (int b = 0; b < n_batch; ++b) {
                uint16_t *mp = (uint16_t *)(m_buf + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
                int cutoff = is_rank_flip_suffix ? ((n_kv - n_batch) + b) : (n_kv - 1);
                for (int kv = 0; kv < n_kv; ++kv) mp[kv] = (kv <= cutoff) ? h_zero : h_ninf;
            }
        }
        return;
    }

    if (is_exact_tie) {
        // 2040 strict leaders (score 3.0), 24 exact ties at cutoff (score 1.5), rest 0.5.
        const int n_strict = (top_k_cfg > 8) ? (top_k_cfg - 8) : (top_k_cfg / 2);
        const int n_tied = 24;
        for (int s = 0; s < n_stream; ++s) {
            for (int b = 0; b < n_batch; ++b) {
                float *wp = (float *)(w_buf + (uint64_t)b * args->nbw1 + (uint64_t)s * args->nbw3);
                for (int h = 0; h < nh; ++h) {
                    wp[h] = (h == 0) ? 1.0f : 0.0f;
                    float *qp = (float *)(q_buf + (uint64_t)h * args->nbq1 + (uint64_t)b * args->nbq2 + (uint64_t)s * args->nbq3);
                    memset(qp, 0, LI_DK * sizeof(float));
                    if (h == 0) { qp[0] = 1.0f; qp[1] = 1.0f; }
                }
            }
            for (int kv = 0; kv < n_kv; ++kv) {
                uint16_t *kp = (uint16_t *)(k_buf + (uint64_t)kv * args->nbk2 + (uint64_t)s * args->nbk3);
                for (int d = 0; d < LI_DK; ++d) kp[d] = h_zero;
                if (kv < n_strict) {
                    kp[0] = f32_to_f16(2.0f); kp[1] = f32_to_f16(1.0f);
                } else if (kv < n_strict + n_tied) {
                    // Alternate exact decompositions summing to 1.5
                    if (kv & 1) { kp[0] = f32_to_f16(1.0f); kp[1] = f32_to_f16(0.5f); }
                    else        { kp[0] = f32_to_f16(0.75f); kp[1] = f32_to_f16(0.75f); }
                } else {
                    kp[0] = f32_to_f16(0.5f);
                }
            }
        }
        for (int ms = 0; ms < mask_ne3; ++ms) {
            for (int b = 0; b < n_batch; ++b) {
                uint16_t *mp = (uint16_t *)(m_buf + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
                for (int kv = 0; kv < n_kv; ++kv) mp[kv] = h_zero;
            }
        }
        return;
    }

    if (is_mixed_slice || is_late_q_outlier || is_near_ties_multi || is_signs_cancel || is_underfilled) {
        const double scales[4] = {1e-2, 0.25, 1.0, 4.0};
        for (int s = 0; s < n_stream; ++s) {
            for (int b = 0; b < n_batch; ++b) {
                float *wp = (float *)(w_buf + (uint64_t)b * args->nbw1 + (uint64_t)s * args->nbw3);
                double sc = is_near_ties_multi ? scales[b & 3] : 1.0;
                for (int h = 0; h < nh; ++h) {
                    wp[h] = is_near_ties_multi ? ((h == 0) ? 1.0f : 0.25f) : (rand_uniform(&rng, 0.2f, 1.0f) / sqrtf((float)(LI_DK * nh)));
                    float *qp = (float *)(q_buf + (uint64_t)h * args->nbq1 + (uint64_t)b * args->nbq2 + (uint64_t)s * args->nbq3);
                    for (int d = 0; d < LI_DK; ++d) {
                        if (is_mixed_slice) {
                            // Mixes normal (~1.0) and tiny (1/8192) inside the SAME 4-elem float4 slice.
                            qp[d] = ((d & 3) == 0) ? rand_uniform(&rng, 0.5f, 2.0f) : ((d & 3) == 3 ? (1.0f / 8192.0f) : rand_uniform(&rng, -0.5f, 0.5f));
                        } else if (is_late_q_outlier) {
                            // Normal in chunks 0..2; single outlier at d=127 on last head triggers late Q-restart.
                            qp[d] = rand_uniform(&rng, -1.0f, 1.0f);
                            if (h == nh - 1 && d == LI_DK - 1 && (b % 32) == 31) qp[d] = 16.0f;
                        } else if (is_signs_cancel) {
                            // Large cancelling +/- pairs leaving small net dot product.
                            qp[d] = (d & 1) ? -rand_uniform(&rng, 1.0f, 3.0f) : rand_uniform(&rng, 1.0f, 3.0f);
                        } else if (is_near_ties_multi) {
                            qp[d] = (float)(sc * (double)rand_uniform(&rng, -1.0f, 1.0f));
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
                    if (is_mixed_slice) {
                        val = ((d & 15) == 0) ? rand_uniform(&rng, 0.5f, 2.0f) : (((d & 15) == 7) ? (1.0f / 8192.0f) : rand_uniform(&rng, -0.25f, 0.25f));
                    } else if (is_signs_cancel) {
                        val = rand_uniform(&rng, 1.0f, 3.0f);
                    } else {
                        val = rand_uniform(&rng, -1.0f, 1.0f);
                    }
                    kp[d] = f32_to_f16(val);
                }
            }
        }
        for (int ms = 0; ms < mask_ne3; ++ms) {
            for (int b = 0; b < n_batch; ++b) {
                uint16_t *mp = (uint16_t *)(m_buf + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
                int cutoff = n_kv - 1;
                if (is_underfilled) {
                    if (b == 0) cutoff = -1; // empty row (0 valid keys)
                    else if (b == 1) cutoff = 0; // 1 valid key
                    else if (b < n_batch / 2) cutoff = (top_k_cfg / 4) - 1; // underfilled (< K)
                    else cutoff = (top_k_cfg > n_kv ? n_kv : top_k_cfg) + (b % 32) - 1;
                    if (cutoff >= n_kv) cutoff = n_kv - 1;
                }
                for (int kv = 0; kv < n_kv; ++kv) mp[kv] = (kv <= cutoff) ? h_zero : h_ninf;
            }
        }
        return;
    }

    // Standard v1 patterns preserved verbatim
    const int is_neg       = strcmp(pattern, "all_neg") == 0;
    const int is_cancel    = strcmp(pattern, "cancelling") == 0;
    const int is_masked    = strcmp(pattern, "all_masked") == 0;
    const int is_suffix    = strcmp(pattern, "suffix") == 0;
    const int is_chalf     = strcmp(pattern, "causal_half") == 0;
    const int is_high_mag  = strcmp(pattern, "high_mag") == 0;
    const int is_small_mag = strcmp(pattern, "small_mag") == 0;
    const int is_extreme_q = strcmp(pattern, "extreme_q") == 0;
    const int is_extreme_qk = strcmp(pattern, "extreme_qk") == 0;
    const int is_mixed_q_scale = strcmp(pattern, "mixed_q_scale") == 0;
    const int is_mixed_k_scale = strcmp(pattern, "mixed_k_scale") == 0;
    const int is_tiny_qk   = strcmp(pattern, "tiny_qk") == 0;

    for (int s = 0; s < n_stream; ++s) {
        for (int b = 0; b < n_batch; ++b) {
            float *wp = (float *)(w_buf + (uint64_t)b * args->nbw1 + (uint64_t)s * args->nbw3);
            for (int h = 0; h < nh; ++h) {
                wp[h] = rand_uniform(&rng, -0.5f, 1.0f) / sqrtf((float)(LI_DK * nh));
                float *qp = (float *)(q_buf + (uint64_t)h * args->nbq1 + (uint64_t)b * args->nbq2 + (uint64_t)s * args->nbq3);
                for (int d = 0; d < LI_DK; ++d) {
                    if (is_neg) qp[d] = rand_uniform(&rng, 0.2f, 1.0f);
                    else if (is_cancel) qp[d] = (d & 1) ? rand_uniform(&rng, -4.0f, -1.0f) : rand_uniform(&rng, 1.0f, 4.0f);
                    else if (is_high_mag) qp[d] = rand_uniform(&rng, -250.0f, 250.0f);
                    else if (is_extreme_q) qp[d] = rand_uniform(&rng, -40000.0f, 40000.0f);
                    else if (is_extreme_qk) qp[d] = rand_uniform(&rng, -65504.0f, 65504.0f);
                    else if (is_mixed_q_scale) qp[d] = (b == 0) ? rand_uniform(&rng, -40000.0f, -10000.0f) : rand_uniform(&rng, 0.002f, 0.01f);
                    else if (is_mixed_k_scale) qp[d] = rand_uniform(&rng, 0.2f, 1.0f);
                    else if (is_tiny_qk) qp[d] = rand_uniform(&rng, -1e-4f, 1e-4f);
                    else if (is_small_mag) qp[d] = rand_uniform(&rng, -0.01f, 0.01f);
                    else qp[d] = rand_uniform(&rng, -1.0f, 1.0f);
                }
            }
        }
        for (int kv = 0; kv < n_kv; ++kv) {
            uint16_t *kp = (uint16_t *)(k_buf + (uint64_t)kv * args->nbk2 + (uint64_t)s * args->nbk3);
            for (int d = 0; d < LI_DK; ++d) {
                float val;
                if (is_neg) val = rand_uniform(&rng, -1.0f, -0.2f);
                else if (is_cancel) val = rand_uniform(&rng, 1.0f, 4.0f);
                else if (is_high_mag || is_extreme_q) val = rand_uniform(&rng, -250.0f, 250.0f);
                else if (is_extreme_qk) val = rand_uniform(&rng, -65504.0f, 65504.0f);
                else if (is_mixed_q_scale) val = rand_uniform(&rng, 0.2f, 1.0f);
                else if (is_mixed_k_scale) val = (kv == 0) ? rand_uniform(&rng, -40000.0f, -10000.0f) : rand_uniform(&rng, 0.002f, 0.01f);
                else if (is_tiny_qk) val = rand_uniform(&rng, -1e-4f, 1e-4f);
                else if (is_small_mag) val = rand_uniform(&rng, -0.01f, 0.01f);
                else val = rand_uniform(&rng, -1.0f, 1.0f);
                kp[d] = f32_to_f16(val);
            }
        }
    }
    for (int ms = 0; ms < mask_ne3; ++ms) {
        for (int b = 0; b < n_batch; ++b) {
            uint16_t *mp = (uint16_t *)(m_buf + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
            int causal_cutoff;
            if (is_masked) causal_cutoff = -1;
            else if (is_suffix) causal_cutoff = (n_kv - n_batch) + b;
            else if (is_chalf) causal_cutoff = (n_kv / 2) + (int)((int64_t)b * (n_kv / 2) / (n_batch > 1 ? n_batch - 1 : 1));
            else {
                causal_cutoff = (n_kv >= n_batch) ? ((n_kv - n_batch) + b) : b;
                if (ms > 0) causal_cutoff = (causal_cutoff * (ms + 1)) % (n_kv + 1);
            }
            for (int kv = 0; kv < n_kv; ++kv) mp[kv] = (kv <= causal_cutoff) ? h_zero : h_ninf;
        }
    }
}

typedef struct {
    double val;
    int32_t idx;
} DoubleIdx;

typedef struct {
    uint32_t key;
    int32_t idx;
} KeyIdx;

static int cmp_double_idx_desc(const void *a, const void *b) {
    const DoubleIdx *x = (const DoubleIdx *)a;
    const DoubleIdx *y = (const DoubleIdx *)b;
    const int xn = isnan(x->val);
    const int yn = isnan(y->val);
    if (xn != yn) return xn ? 1 : -1;
    if (!xn) {
        if (x->val > y->val) return -1;
        if (x->val < y->val) return 1;
    }
    return (x->idx < y->idx) ? -1 : (x->idx > y->idx ? 1 : 0);
}

static int cmp_key_idx_desc(const void *a, const void *b) {
    const KeyIdx *x = (const KeyIdx *)a;
    const KeyIdx *y = (const KeyIdx *)b;
    if (x->key > y->key) return -1;
    if (x->key < y->key) return 1;
    return (x->idx < y->idx) ? -1 : (x->idx > y->idx ? 1 : 0);
}

static int cmp_double_asc(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

static void stable_cpu_top_k_row(const float *scores, int n_kv, int k_sel, int32_t *out_ids) {
    KeyIdx *arr = (KeyIdx *)malloc((size_t)n_kv * sizeof(KeyIdx));
    for (int i = 0; i < n_kv; ++i) {
        arr[i].key = cpu_top_k_f2ui(scores[i]);
        arr[i].idx = i;
    }
    qsort(arr, (size_t)n_kv, sizeof(KeyIdx), cmp_key_idx_desc);
    for (int i = 0; i < k_sel; ++i) out_ids[i] = arr[i].idx;
    free(arr);
}

typedef struct {
    int rows_total;
    int empty_rows;
    int underfilled_rows;
    int full_rows;
    double min_strict_overlap;
    double mean_strict_overlap;
    double min_tie_aware_recall;
    double mean_tie_aware_recall;
    int64_t non_tied_substitutions;
    int rows_with_non_tied_sub;
    int rows_tie_only_changed;
    int rows_changed;
    int64_t total_unique_dropped;
    int64_t total_unique_added;
    int distinct_dropped_keys;
    int distinct_added_keys;
    double mean_regret;
    double max_regret;
    int gap_count;
    double gap_min, gap_p10, gap_median, gap_p90, gap_max;
    int bin_eq_0, bin_le_1e6, bin_le_1e4, bin_le_1e2, bin_gt_1e2;
    int64_t duplicates;
    int64_t invalid_ids;
    int64_t masked_leaks;
    int64_t forbidden_mask_leaks;
    int64_t mask_mismatch;
} SelSummary;

static void compute_sel_summary(
    int n_rows,
    int n_kv,
    int n_batch,
    int mask_ne3,
    int k_sel,
    const double *ref_scores,
    const uint8_t *m_host,
    const BellowsLiKargs *args,
    const int32_t *cand_ids,
    const uint16_t *cand_mask,
    SelSummary *out
) {
    memset(out, 0, sizeof(*out));
    out->rows_total = n_rows;
    out->min_strict_overlap = 1.0;
    out->min_tie_aware_recall = 1.0;

    double *row_so = (double *)calloc((size_t)n_rows, sizeof(double));
    double *row_tr = (double *)calloc((size_t)n_rows, sizeof(double));
    double *row_reg = (double *)calloc((size_t)n_rows, sizeof(double));
    double *row_gap = (double *)malloc((size_t)n_rows * sizeof(double));
    int *row_has_gap = (int *)calloc((size_t)n_rows, sizeof(int));
    int *row_kind = (int *)calloc((size_t)n_rows, sizeof(int)); // 0=empty,1=underfilled,2=full
    int64_t *row_ntsub = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));
    int *row_changed = (int *)calloc((size_t)n_rows, sizeof(int));
    int *row_tie_only = (int *)calloc((size_t)n_rows, sizeof(int));
    int64_t *row_udrop = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));
    int64_t *row_uadd = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));
    int64_t *row_dup = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));
    int64_t *row_inv = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));
    int64_t *row_mleak = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));
    int64_t *row_fleak = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));
    int64_t *row_mmis = (int64_t *)calloc((size_t)n_rows, sizeof(int64_t));

    uint8_t *global_dropped = (uint8_t *)calloc((size_t)n_kv, 1);
    uint8_t *global_added = (uint8_t *)calloc((size_t)n_kv, 1);

    dispatch_apply((size_t)n_rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        int s = (int)r / n_batch;
        int b = (int)r % n_batch;
        int ms = s % mask_ne3;
        const uint16_t *mp = (const uint16_t *)(m_host + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
        const double *ref_row = ref_scores + r * (size_t)n_kv;
        const int32_t *ids_row = cand_ids + r * (size_t)k_sel;
        const uint16_t *cm_row = cand_mask ? (cand_mask + r * (size_t)n_kv) : NULL;

        uint8_t *is_valid = (uint8_t *)calloc((size_t)n_kv, 1);
        DoubleIdx *vlist = (DoubleIdx *)malloc((size_t)n_kv * sizeof(DoubleIdx));
        int valid_count = 0;
        for (int i = 0; i < n_kv; ++i) {
            float mv = f16_to_f32(mp[i]);
            if (!(isinf(mv) && mv < 0.0f)) {
                is_valid[i] = 1;
                vlist[valid_count].val = ref_row[i];
                vlist[valid_count].idx = i;
                valid_count += 1;
            }
        }
        int k_eff = valid_count < k_sel ? valid_count : k_sel;
        if (valid_count == 0) row_kind[r] = 0;
        else if (valid_count < k_sel) row_kind[r] = 1;
        else row_kind[r] = 2;

        uint8_t *seen = (uint8_t *)calloc((size_t)n_kv, 1);
        int32_t *cand_valid = (int32_t *)malloc((size_t)(k_sel + 1) * sizeof(int32_t));
        int cand_valid_n = 0;
        int masked_in_sel = 0;
        for (int i = 0; i < k_sel; ++i) {
            int32_t id = ids_row[i];
            if (id < 0 || id >= n_kv) { row_inv[r] += 1; continue; }
            if (seen[id]) { row_dup[r] += 1; continue; }
            seen[id] = 1;
            if (is_valid[id]) cand_valid[cand_valid_n++] = id;
            else masked_in_sel += 1;
        }
        int expected_masked = (k_sel > valid_count) ? (k_sel - valid_count) : 0;
        row_mleak[r] = (masked_in_sel > expected_masked) ? (masked_in_sel - expected_masked) : 0;

        if (cm_row) {
            for (int i = 0; i < n_kv; ++i) {
                float cmv = f16_to_f32(cm_row[i]);
                int cm_ninf = (isinf(cmv) && cmv < 0.0f);
                if (!is_valid[i] && !cm_ninf) row_fleak[r] += 1;
                uint16_t exp_m = (seen[i] && is_valid[i]) ? mp[i] : f32_to_f16(-INFINITY);
                if (cm_row[i] != exp_m) row_mmis[r] += 1;
            }
        }

        if (k_eff == 0) {
            row_so[r] = 1.0;
            row_tr[r] = 1.0;
            row_reg[r] = 0.0;
            free(is_valid); free(vlist); free(seen); free(cand_valid);
            return;
        }

        qsort(vlist, (size_t)valid_count, sizeof(DoubleIdx), cmp_double_idx_desc);
        double cutoff = vlist[k_eff - 1].val;
        if (valid_count > k_eff) {
            row_has_gap[r] = 1;
            row_gap[r] = vlist[k_eff - 1].val - vlist[k_eff].val;
        }

        uint8_t *tag = (uint8_t *)calloc((size_t)n_kv, 1); // 3=strict_above, 2=tied, 1=below
        uint8_t *in_ref_canon = (uint8_t *)calloc((size_t)n_kv, 1);
        int strict_count = 0;
        for (int i = 0; i < valid_count; ++i) {
            int idx = vlist[i].idx;
            if (vlist[i].val > cutoff) { tag[idx] = 3; strict_count += 1; }
            else if (vlist[i].val == cutoff) tag[idx] = 2;
            else tag[idx] = 1;
        }
        for (int i = 0; i < k_eff; ++i) {
            in_ref_canon[vlist[i].idx] = 1;
        }

        int use_n = cand_valid_n < k_eff ? cand_valid_n : k_eff;
        int hit_canon = 0, hit_strict = 0, hit_tied = 0;
        uint8_t *in_cand_set = (uint8_t *)calloc((size_t)n_kv, 1);
        for (int i = 0; i < use_n; ++i) {
            int idx = cand_valid[i];
            in_cand_set[idx] = 1;
            if (in_ref_canon[idx]) hit_canon += 1;
            if (tag[idx] == 3) hit_strict += 1;
            else if (tag[idx] == 2) hit_tied += 1;
        }

        int tie_slots = k_eff - strict_count;
        int tie_hits = hit_strict + (hit_tied < tie_slots ? hit_tied : tie_slots);
        row_so[r] = (double)hit_canon / (double)k_eff;
        row_tr[r] = (double)tie_hits / (double)k_eff;
        row_ntsub[r] = (int64_t)(k_eff - tie_hits);

        int64_t dropped = 0, added = 0;
        double dropped_mass = 0.0, added_mass = 0.0;
        for (int i = 0; i < k_eff; ++i) {
            int idx = vlist[i].idx;
            if (!in_cand_set[idx]) {
                dropped += 1;
                dropped_mass += vlist[i].val;
                __atomic_store_n(&global_dropped[idx], 1, __ATOMIC_RELAXED);
            }
        }
        for (int i = 0; i < use_n; ++i) {
            int idx = cand_valid[i];
            if (!in_ref_canon[idx]) {
                added += 1;
                added_mass += ref_row[idx];
                __atomic_store_n(&global_added[idx], 1, __ATOMIC_RELAXED);
            }
        }
        double reg = (dropped == 0 && added == 0) ? 0.0 : (dropped_mass - added_mass);
        row_reg[r] = reg > 0.0 ? reg : 0.0;
        row_udrop[r] = dropped;
        row_uadd[r] = added;
        row_changed[r] = (dropped > 0 || added > 0) ? 1 : 0;
        row_tie_only[r] = (row_changed[r] && row_ntsub[r] == 0) ? 1 : 0;

        free(is_valid); free(vlist); free(seen); free(cand_valid);
        free(tag); free(in_ref_canon); free(in_cand_set);
    });

    double sum_so = 0.0, sum_tr = 0.0, sum_reg = 0.0;
    int active_n = 0;
    double *gaps = (double *)malloc((size_t)n_rows * sizeof(double));
    int gap_n = 0;
    for (int r = 0; r < n_rows; ++r) {
        if (row_kind[r] == 0) out->empty_rows += 1;
        else if (row_kind[r] == 1) out->underfilled_rows += 1;
        else out->full_rows += 1;
        if (row_kind[r] != 0) {
            active_n += 1;
            sum_so += row_so[r];
            sum_tr += row_tr[r];
            sum_reg += row_reg[r];
            if (row_so[r] < out->min_strict_overlap) out->min_strict_overlap = row_so[r];
            if (row_tr[r] < out->min_tie_aware_recall) out->min_tie_aware_recall = row_tr[r];
            if (row_reg[r] > out->max_regret) out->max_regret = row_reg[r];
        }
        out->non_tied_substitutions += row_ntsub[r];
        if (row_ntsub[r] > 0) out->rows_with_non_tied_sub += 1;
        if (row_tie_only[r]) out->rows_tie_only_changed += 1;
        if (row_changed[r]) out->rows_changed += 1;
        out->total_unique_dropped += row_udrop[r];
        out->total_unique_added += row_uadd[r];
        out->duplicates += row_dup[r];
        out->invalid_ids += row_inv[r];
        out->masked_leaks += row_mleak[r];
        out->forbidden_mask_leaks += row_fleak[r];
        out->mask_mismatch += row_mmis[r];
        if (row_has_gap[r]) {
            double g = row_gap[r];
            gaps[gap_n++] = g;
            if (g == 0.0) out->bin_eq_0 += 1;
            else if (g <= 1e-6) out->bin_le_1e6 += 1;
            else if (g <= 1e-4) out->bin_le_1e4 += 1;
            else if (g <= 1e-2) out->bin_le_1e2 += 1;
            else out->bin_gt_1e2 += 1;
        }
    }
    for (int i = 0; i < n_kv; ++i) {
        if (global_dropped[i]) out->distinct_dropped_keys += 1;
        if (global_added[i]) out->distinct_added_keys += 1;
    }
    out->mean_strict_overlap = active_n > 0 ? (sum_so / (double)active_n) : 1.0;
    out->mean_tie_aware_recall = active_n > 0 ? (sum_tr / (double)active_n) : 1.0;
    out->mean_regret = active_n > 0 ? (sum_reg / (double)active_n) : 0.0;
    out->gap_count = gap_n;
    if (gap_n > 0) {
        qsort(gaps, (size_t)gap_n, sizeof(double), cmp_double_asc);
        out->gap_min = gaps[0];
        out->gap_p10 = gaps[(size_t)(0.10 * (gap_n - 1))];
        out->gap_median = gaps[(size_t)(0.50 * (gap_n - 1))];
        out->gap_p90 = gaps[(size_t)(0.90 * (gap_n - 1))];
        out->gap_max = gaps[gap_n - 1];
    }

    free(row_so); free(row_tr); free(row_reg); free(row_gap); free(row_has_gap);
    free(row_kind); free(row_ntsub); free(row_changed); free(row_tie_only);
    free(row_udrop); free(row_uadd); free(row_dup); free(row_inv);
    free(row_mleak); free(row_fleak); free(row_mmis);
    free(global_dropped); free(global_added); free(gaps);
}

static int compare_id_sets(int n_rows, int n_kv, int k_sel, const int32_t *a, const int32_t *b) {
    int mismatches = 0;
    uint8_t *mark = (uint8_t *)calloc((size_t)n_kv, 1);
    for (int r = 0; r < n_rows; ++r) {
        const int32_t *ra = a + (size_t)r * (size_t)k_sel;
        const int32_t *rb = b + (size_t)r * (size_t)k_sel;
        int row_bad = 0;
        for (int i = 0; i < k_sel; ++i) {
            if (ra[i] < 0 || ra[i] >= n_kv || mark[ra[i]] != 0) row_bad = 1;
            else mark[ra[i]] = 1;
        }
        for (int i = 0; i < k_sel; ++i) {
            if (rb[i] < 0 || rb[i] >= n_kv || mark[rb[i]] != 1) row_bad = 1;
            else mark[rb[i]] = 2;
        }
        for (int i = 0; i < k_sel; ++i) {
            if (ra[i] >= 0 && ra[i] < n_kv) mark[ra[i]] = 0;
        }
        if (row_bad) mismatches += 1;
    }
    free(mark);
    return mismatches;
}

static void print_sel_summary_json(const SelSummary *s) {
    printf("{\"rows_total\":%d,\"empty_rows\":%d,\"underfilled_rows\":%d,\"full_rows\":%d,"
           "\"min_strict_overlap\":%.12f,\"mean_strict_overlap\":%.12f,"
           "\"min_tie_aware_recall\":%.12f,\"mean_tie_aware_recall\":%.12f,"
           "\"non_tied_substitutions\":%lld,\"rows_with_non_tied_sub\":%d,"
           "\"non_tied_changed_row_fraction\":%.12f,\"tie_only_changed_row_fraction\":%.12f,"
           "\"changed_row_fraction\":%.12f,\"total_unique_dropped\":%lld,\"total_unique_added\":%lld,"
           "\"distinct_dropped_keys\":%d,\"distinct_added_keys\":%d,"
           "\"mean_regret\":%.12e,\"max_regret\":%.12e,"
           "\"duplicates\":%lld,\"invalid_ids\":%lld,\"masked_leaks\":%lld,"
           "\"forbidden_mask_leaks\":%lld,\"mask_mismatch\":%lld,"
           "\"boundary_gap\":{\"count\":%d,\"min\":%.12e,\"p10\":%.12e,\"median\":%.12e,\"p90\":%.12e,\"max\":%.12e},"
           "\"near_tie_bins\":{\"eq_0\":%d,\"le_1e6\":%d,\"le_1e4\":%d,\"le_1e2\":%d,\"gt_1e2\":%d}}",
           s->rows_total, s->empty_rows, s->underfilled_rows, s->full_rows,
           s->min_strict_overlap, s->mean_strict_overlap,
           s->min_tie_aware_recall, s->mean_tie_aware_recall,
           (long long)s->non_tied_substitutions, s->rows_with_non_tied_sub,
           s->rows_total ? (double)s->rows_with_non_tied_sub / (double)s->rows_total : 0.0,
           s->rows_total ? (double)s->rows_tie_only_changed / (double)s->rows_total : 0.0,
           s->rows_total ? (double)s->rows_changed / (double)s->rows_total : 0.0,
           (long long)s->total_unique_dropped, (long long)s->total_unique_added,
           s->distinct_dropped_keys, s->distinct_added_keys,
           s->mean_regret, s->max_regret,
           (long long)s->duplicates, (long long)s->invalid_ids, (long long)s->masked_leaks,
           (long long)s->forbidden_mask_leaks, (long long)s->mask_mismatch,
           s->gap_count, s->gap_min, s->gap_p10, s->gap_median, s->gap_p90, s->gap_max,
           s->bin_eq_0, s->bin_le_1e6, s->bin_le_1e4, s->bin_le_1e2, s->bin_gt_1e2);
}

static void compute_fp64_oracle(
    int nh, int n_kv, int n_batch, int n_stream, int mask_ne3,
    const BellowsLiKargs *args,
    const uint8_t *q_host, const uint8_t *k_host, const uint8_t *w_host, const uint8_t *m_host,
    double *ref64,
    float *ref32
) {
    // Pre-convert K to FP32/FP64 per stream for fast vectorizable inner loop.
    const int n_rows = n_stream * n_batch;
    for (int s = 0; s < n_stream; ++s) {
        double *k_f64 = (double *)malloc((size_t)n_kv * LI_DK * sizeof(double));
        for (int kv = 0; kv < n_kv; ++kv) {
            const uint16_t *kp = (const uint16_t *)(k_host + (uint64_t)kv * args->nbk2 + (uint64_t)s * args->nbk3);
            double *dst_k = k_f64 + (size_t)kv * LI_DK;
            for (int d = 0; d < LI_DK; ++d) dst_k[d] = (double)f16_to_f32(kp[d]);
        }

        // Detect identical Q+W across rows (exact memcmp) to avoid redundant 512x work on broadcast fixtures.
        int all_rows_identical = 1;
        const size_t q_row_bytes = (size_t)LI_DK * sizeof(float);
        const size_t w_row_bytes = (size_t)nh * sizeof(float);
        const uint8_t *w0 = w_host + (uint64_t)s * args->nbw3;
        for (int b = 1; b < n_batch && all_rows_identical; ++b) {
            const uint8_t *wb = w_host + (uint64_t)b * args->nbw1 + (uint64_t)s * args->nbw3;
            if (memcmp(w0, wb, w_row_bytes) != 0) { all_rows_identical = 0; break; }
            for (int h = 0; h < nh; ++h) {
                const uint8_t *q0 = q_host + (uint64_t)h * args->nbq1 + (uint64_t)s * args->nbq3;
                const uint8_t *qb = q_host + (uint64_t)h * args->nbq1 + (uint64_t)b * args->nbq2 + (uint64_t)s * args->nbq3;
                if (memcmp(q0, qb, q_row_bytes) != 0) { all_rows_identical = 0; break; }
            }
        }

        if (all_rows_identical && n_batch > 1) {
            double *raw0 = (double *)malloc((size_t)n_kv * sizeof(double));
            const float *wp0 = (const float *)w0;
            dispatch_apply((size_t)n_kv, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t kv) {
                const double *kv_vec = k_f64 + kv * LI_DK;
                double sc = 0.0;
                for (int h = 0; h < nh; ++h) {
                    const float *qp = (const float *)(q_host + (uint64_t)h * args->nbq1 + (uint64_t)s * args->nbq3);
                    double dot = 0.0;
                    for (int d = 0; d < LI_DK; ++d) dot += (double)qp[d] * kv_vec[d];
                    if (dot > 0.0) sc += dot * (double)wp0[h];
                }
                raw0[kv] = sc;
            });
            int ms = s % mask_ne3;
            for (int b = 0; b < n_batch; ++b) {
                const uint16_t *mp = (const uint16_t *)(m_host + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
                double *r64 = ref64 + ((size_t)s * (size_t)n_batch + (size_t)b) * (size_t)n_kv;
                float  *r32 = ref32 + ((size_t)s * (size_t)n_batch + (size_t)b) * (size_t)n_kv;
                for (int kv = 0; kv < n_kv; ++kv) {
                    float mv = f16_to_f32(mp[kv]);
                    if (isinf(mv) && mv < 0.0f) { r64[kv] = -INFINITY; r32[kv] = -INFINITY; }
                    else { double v = raw0[kv] + (double)mv; r64[kv] = v; r32[kv] = (float)v; }
                }
            }
            free(raw0);
        } else {
            int ms = s % mask_ne3;
            dispatch_apply((size_t)n_batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
                const float *wp = (const float *)(w_host + (uint64_t)b * args->nbw1 + (uint64_t)s * args->nbw3);
                const uint16_t *mp = (const uint16_t *)(m_host + (uint64_t)b * args->nbm1 + (uint64_t)ms * args->nbm3);
                double *r64 = ref64 + ((size_t)s * (size_t)n_batch + b) * (size_t)n_kv;
                float  *r32 = ref32 + ((size_t)s * (size_t)n_batch + b) * (size_t)n_kv;
                for (int kv = 0; kv < n_kv; ++kv) {
                    float mv = f16_to_f32(mp[kv]);
                    if (isinf(mv) && mv < 0.0f) { r64[kv] = -INFINITY; r32[kv] = -INFINITY; continue; }
                    const double *kv_vec = k_f64 + (size_t)kv * LI_DK;
                    double sc = 0.0;
                    for (int h = 0; h < nh; ++h) {
                        const float *qp = (const float *)(q_host + (uint64_t)h * args->nbq1 + (uint64_t)b * args->nbq2 + (uint64_t)s * args->nbq3);
                        double dot = 0.0;
                        for (int d = 0; d < LI_DK; ++d) dot += (double)qp[d] * kv_vec[d];
                        if (dot > 0.0) sc += dot * (double)wp[h];
                    }
                    double v = sc + (double)mv;
                    r64[kv] = v;
                    r32[kv] = (float)v;
                }
            });
        }
        free(k_f64);
    }
    (void)n_rows;
}

static int read_binary_file(const char *path, void *dst, size_t expected_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    size_t got = fread(dst, 1, expected_bytes, f);
    fclose(f);
    return (got == expected_bytes) ? 0 : -2;
}

static int write_binary_file(const char *path, const void *src, size_t nbytes) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    size_t put = fwrite(src, 1, nbytes, f);
    fclose(f);
    return (put == nbytes) ? 0 : -2;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *mode = "audit";
        const char *cand_path = NULL;
        const char *base_path = NULL;
        const char *pattern = "normal";
        const char *replay_dir = NULL;
        const char *dump_cand_mask = NULL;
        const char *dump_base_mask = NULL;
        uint64_t want_rid = 0;
        int nh = 4, n_kv = 256, n_batch = 64, n_stream = 1, mask_ne3 = 1;
        int pad_bytes = 0, warmup = 3, reps = 6, top_k_arg = 2048;
        int math_safe = 0;
        int counters_u32 = 0;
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
            else if (!strcmp(argv[i], "--top-k") && i + 1 < argc) top_k_arg = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--math-safe")) math_safe = 1;
            else if (!strcmp(argv[i], "--counters-u32") && i + 1 < argc) counters_u32 = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--replay-dir") && i + 1 < argc) replay_dir = argv[++i];
            else if (!strcmp(argv[i], "--dump-cand-mask") && i + 1 < argc) dump_cand_mask = argv[++i];
            else if (!strcmp(argv[i], "--dump-base-mask") && i + 1 < argc) dump_base_mask = argv[++i];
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
        id<MTLComputePipelineState> pso = build_pipeline(dev, cand_src, (int16_t)nh, math_safe, &comp_err);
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
            printf(",\"nh\":%d,\"nk\":%d,\"nb\":%d,\"nt\":%d,\"th_max\":%d,\"th_width\":%d,\"static_tg_mem\":%d,\"math_mode\":\"%s\"}\n",
                   nh, cand_spec.nk, cand_spec.nb, cand_spec.nt, th_max, th_width, static_tg_mem,
                   math_safe ? "safe" : "fast");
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

        fill_f32_nan_sentinel(q_host, q_bytes, 0x7fc0deadu);
        fill_f16_nan_sentinel(k_host, k_bytes, 0x7e01u);
        fill_f32_nan_sentinel(w_host, w_bytes, 0x7fc0deadu);
        fill_f16_nan_sentinel(m_host, m_bytes, 0x7e01u);
        const uint32_t sentinel_bits = 0x7fc01234u;
        fill_f32_nan_sentinel(dst_host, dst_bytes, sentinel_bits);

        int pos_a = -1, pos_b = -1;
        int is_replay = (strcmp(mode, "replay_file") == 0);
        if (is_replay) {
            if (!replay_dir) {
                printf("{\"ok\":false,\"error\":\"replay_file mode requires --replay-dir\"}\n");
                return 2;
            }
            char pbuf[1024];
            snprintf(pbuf, sizeof(pbuf), "%s/q.bin", replay_dir);
            if (read_binary_file(pbuf, q_host, (size_t)(args.nbq3 * (uint64_t)n_stream)) != 0) {
                printf("{\"ok\":false,\"error\":\"failed to read q.bin\"}\n"); return 1;
            }
            snprintf(pbuf, sizeof(pbuf), "%s/k.bin", replay_dir);
            if (read_binary_file(pbuf, k_host, (size_t)(args.nbk3 * (uint64_t)n_stream)) != 0) {
                printf("{\"ok\":false,\"error\":\"failed to read k.bin\"}\n"); return 1;
            }
            snprintf(pbuf, sizeof(pbuf), "%s/w.bin", replay_dir);
            if (read_binary_file(pbuf, w_host, (size_t)(args.nbw3 * (uint64_t)n_stream)) != 0) {
                printf("{\"ok\":false,\"error\":\"failed to read w.bin\"}\n"); return 1;
            }
            snprintf(pbuf, sizeof(pbuf), "%s/m.bin", replay_dir);
            if (read_binary_file(pbuf, m_host, (size_t)(args.nbm3 * (uint64_t)mask_ne3)) != 0) {
                printf("{\"ok\":false,\"error\":\"failed to read m.bin\"}\n"); return 1;
            }
        } else {
            fill_inputs(pattern, nh, n_kv, n_batch, n_stream, mask_ne3, top_k_arg, &args, q_host, k_host, w_host, m_host, seed, &pos_a, &pos_b);
        }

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
        id<MTLBuffer> bcounters = counters_u32 > 0
            ? [dev newBufferWithLength:(size_t)counters_u32 * sizeof(uint32_t) options:MTLResourceStorageModeShared]
            : nil;

        if (!strcmp(mode, "verify") || is_replay) {
            SelectorPipelines sel = {nil, nil, nil};
            int k_sel = (top_k_arg > 0) ? (top_k_arg < n_kv ? top_k_arg : n_kv) : 0;
            if (k_sel > 0) {
                if (build_selector_pipelines(dev, &sel, &comp_err) != 0) {
                    printf("{\"ok\":false,\"error\":");
                    json_print_escaped(comp_err.UTF8String);
                    printf("}\n");
                    return 1;
                }
            }

            double gpu_ms = 0.0;
            int rc = run_dispatch_timed(queue, pso, &cand_spec, &args, n_stream, bq, bk, bw, bm, bdst, bcounters, 0, 1, &gpu_ms);
            if (rc != 0) {
                printf("{\"ok\":false,\"error\":\"GPU dispatch failed rc=%d\"}\n", rc);
                return 1;
            }
            download_private(dev, queue, bdst, dst_host, dst_bytes);

            // Check input immutability
            int input_mutated = 0;
            size_t max_in = q_bytes;
            if (k_bytes > max_in) max_in = k_bytes;
            if (w_bytes > max_in) max_in = w_bytes;
            if (m_bytes > max_in) max_in = m_bytes;
            uint8_t *chk = (uint8_t *)malloc(max_in);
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

            const int n_rows = n_stream * n_batch;
            double *ref64 = (double *)malloc((size_t)n_rows * (size_t)n_kv * sizeof(double));
            float  *ref32 = (float *)malloc((size_t)n_rows * (size_t)n_kv * sizeof(float));
            compute_fp64_oracle(nh, n_kv, n_batch, n_stream, mask_ne3, &args, q_host, k_host, w_host, m_host, ref64, ref32);

            uint8_t *in_bounds = (uint8_t *)calloc(1, dst_bytes / 4);
            double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
            int inf_mismatch = 0, nan_count = 0, finite_count = 0;
            for (int s = 0; s < n_stream; ++s) {
                for (int b = 0; b < n_batch; ++b) {
                    const float *dp = (const float *)(dst_host + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                    const double *r64 = ref64 + ((size_t)s * (size_t)n_batch + (size_t)b) * (size_t)n_kv;
                    const size_t row_word_base = (size_t)(((uint64_t)b * args.nb1 + (uint64_t)s * args.nb3) / 4);
                    for (int kv = 0; kv < n_kv; ++kv) {
                        in_bounds[row_word_base + (size_t)kv] = 1;
                        float got = dp[kv];
                        if (isinf(r64[kv]) && r64[kv] < 0.0) {
                            if (!(isinf(got) && got < 0.0f)) inf_mismatch += 1;
                            continue;
                        }
                        if (!isfinite(got)) { nan_count += 1; continue; }
                        double err = (double)got - r64[kv];
                        sum_sq_err += err * err;
                        sum_sq_ref += r64[kv] * r64[kv];
                        if (fabs(err) > max_abs) max_abs = fabs(err);
                        finite_count += 1;
                    }
                }
            }
            int oob_corrupt = 0;
            const uint32_t *words = (const uint32_t *)dst_host;
            for (size_t i = 0; i < dst_bytes / 4; ++i) {
                if (!in_bounds[i] && words[i] != sentinel_bits) oob_corrupt += 1;
            }
            free(in_bounds);

            double nmse = (sum_sq_ref > 1e-24) ? (sum_sq_err / sum_sq_ref) : sum_sq_err;
            int nmse_ok = (inf_mismatch == 0 && nan_count == 0 && oob_corrupt == 0 && input_mutated == 0 &&
                           (sum_sq_ref > 1e-24 ? (nmse <= max_nmse) : (max_abs <= 1e-6)));

            // Optional baseline GPU run for side-by-side comparison
            uint8_t *base_dst_host = NULL;
            id<MTLBuffer> bbase_dst = nil;
            double base_nmse = 0.0;
            int has_base = 0;
            if (base_path) {
                NSString *base_src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:base_path]
                                                               encoding:NSUTF8StringEncoding error:&io_err];
                if (base_src) {
                    LaunchSpec base_spec = parse_launch_spec(base_src);
                    id<MTLComputePipelineState> base_pso = build_pipeline(dev, base_src, (int16_t)nh, math_safe, &comp_err);
                    if (base_pso) {
                        base_dst_host = (uint8_t *)malloc(dst_bytes);
                        fill_f32_nan_sentinel(base_dst_host, dst_bytes, sentinel_bits);
                        bbase_dst = upload_private(dev, queue, base_dst_host, dst_bytes);
                        double b_ms = 0.0;
                        if (run_dispatch_timed(queue, base_pso, &base_spec, &args, n_stream, bq, bk, bw, bm, bbase_dst, nil, 0, 1, &b_ms) == 0) {
                            download_private(dev, queue, bbase_dst, base_dst_host, dst_bytes);
                            double b_err = 0.0;
                            for (int s = 0; s < n_stream; ++s) {
                                for (int b = 0; b < n_batch; ++b) {
                                    const float *bp = (const float *)(base_dst_host + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                                    const double *r64 = ref64 + ((size_t)s * (size_t)n_batch + (size_t)b) * (size_t)n_kv;
                                    for (int kv = 0; kv < n_kv; ++kv) {
                                        if (isinf(r64[kv]) && r64[kv] < 0.0) continue;
                                        double e = (double)bp[kv] - r64[kv];
                                        b_err += e * e;
                                    }
                                }
                            }
                            base_nmse = (sum_sq_ref > 1e-24) ? (b_err / sum_sq_ref) : b_err;
                            has_base = 1;
                        }
                    }
                }
            }

            // Selection evaluation via production Metal selector AND independent stable CPU selector
            SelSummary cand_vs_oracle, cand_cpu_vs_oracle, base_vs_oracle, ref32_metal_vs_oracle, cand_vs_base;
            memset(&cand_vs_oracle, 0, sizeof(cand_vs_oracle));
            memset(&cand_cpu_vs_oracle, 0, sizeof(cand_cpu_vs_oracle));
            memset(&base_vs_oracle, 0, sizeof(base_vs_oracle));
            memset(&ref32_metal_vs_oracle, 0, sizeof(ref32_metal_vs_oracle));
            memset(&cand_vs_base, 0, sizeof(cand_vs_base));
            int cand_metal_vs_cpu_mismatch = 0;
            int ref32_metal_vs_cpu_mismatch = 0;
            double cand_topk_ms = 0.0, cand_mask_ms = 0.0;

            int32_t *cand_metal_ids = NULL;
            int32_t *cand_cpu_ids = NULL;
            int32_t *base_metal_ids = NULL;
            int32_t *ref32_metal_ids = NULL;
            int32_t *ref32_cpu_ids = NULL;
            uint16_t *cand_metal_mask = NULL;
            uint16_t *base_metal_mask = NULL;

            if (k_sel > 0) {
                const size_t ids_len = (size_t)n_rows * (size_t)k_sel;
                const size_t mask_len = (size_t)n_rows * (size_t)n_kv;
                cand_metal_ids = (int32_t *)malloc(ids_len * sizeof(int32_t));
                cand_cpu_ids = (int32_t *)malloc(ids_len * sizeof(int32_t));
                cand_metal_mask = (uint16_t *)malloc(mask_len * sizeof(uint16_t));
                if (run_metal_selector_and_mask(dev, queue, &sel, bdst, bm, &args, n_stream, k_sel, cand_metal_ids, cand_metal_mask, &cand_topk_ms, &cand_mask_ms) != 0) {
                    printf("{\"ok\":false,\"error\":\"Metal top_k/mask dispatch failed on candidate\"}\n");
                    return 1;
                }
                if (dump_cand_mask) write_binary_file(dump_cand_mask, cand_metal_mask, mask_len * sizeof(uint16_t));

                dispatch_apply((size_t)n_rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                    int s = (int)r / n_batch;
                    int b = (int)r % n_batch;
                    const float *dp = (const float *)(dst_host + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                    stable_cpu_top_k_row(dp, n_kv, k_sel, cand_cpu_ids + r * (size_t)k_sel);
                });
                cand_metal_vs_cpu_mismatch = compare_id_sets(n_rows, n_kv, k_sel, cand_metal_ids, cand_cpu_ids);
                compute_sel_summary(n_rows, n_kv, n_batch, mask_ne3, k_sel, ref64, m_host, &args, cand_metal_ids, cand_metal_mask, &cand_vs_oracle);
                compute_sel_summary(n_rows, n_kv, n_batch, mask_ne3, k_sel, ref64, m_host, &args, cand_cpu_ids, NULL, &cand_cpu_vs_oracle);

                // Verify production Metal selector on ref32 scores vs independent CPU selector
                uint8_t *ref32_padded = (uint8_t *)calloc(1, dst_bytes);
                for (int s = 0; s < n_stream; ++s) {
                    for (int b = 0; b < n_batch; ++b) {
                        float *rp = (float *)(ref32_padded + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                        memcpy(rp, ref32 + ((size_t)s * (size_t)n_batch + (size_t)b) * (size_t)n_kv, (size_t)n_kv * sizeof(float));
                    }
                }
                id<MTLBuffer> bref32 = upload_private(dev, queue, ref32_padded, dst_bytes);
                free(ref32_padded);
                ref32_metal_ids = (int32_t *)malloc(ids_len * sizeof(int32_t));
                ref32_cpu_ids = (int32_t *)malloc(ids_len * sizeof(int32_t));
                uint16_t *ref32_mask = (uint16_t *)malloc(mask_len * sizeof(uint16_t));
                run_metal_selector_and_mask(dev, queue, &sel, bref32, bm, &args, n_stream, k_sel, ref32_metal_ids, ref32_mask, NULL, NULL);
                dispatch_apply((size_t)n_rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                    stable_cpu_top_k_row(ref32 + r * (size_t)n_kv, n_kv, k_sel, ref32_cpu_ids + r * (size_t)k_sel);
                });
                ref32_metal_vs_cpu_mismatch = compare_id_sets(n_rows, n_kv, k_sel, ref32_metal_ids, ref32_cpu_ids);
                compute_sel_summary(n_rows, n_kv, n_batch, mask_ne3, k_sel, ref64, m_host, &args, ref32_metal_ids, ref32_mask, &ref32_metal_vs_oracle);
                free(ref32_mask);

                if (has_base) {
                    base_metal_ids = (int32_t *)malloc(ids_len * sizeof(int32_t));
                    base_metal_mask = (uint16_t *)malloc(mask_len * sizeof(uint16_t));
                    run_metal_selector_and_mask(dev, queue, &sel, bbase_dst, bm, &args, n_stream, k_sel, base_metal_ids, base_metal_mask, NULL, NULL);
                    if (dump_base_mask) write_binary_file(dump_base_mask, base_metal_mask, mask_len * sizeof(uint16_t));
                    compute_sel_summary(n_rows, n_kv, n_batch, mask_ne3, k_sel, ref64, m_host, &args, base_metal_ids, base_metal_mask, &base_vs_oracle);
                    double *base_f64 = (double *)malloc((size_t)n_rows * (size_t)n_kv * sizeof(double));
                    for (int s = 0; s < n_stream; ++s) {
                        for (int b = 0; b < n_batch; ++b) {
                            const float *bp = (const float *)(base_dst_host + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                            double *dst_b64 = base_f64 + ((size_t)s * (size_t)n_batch + (size_t)b) * (size_t)n_kv;
                            for (int kv = 0; kv < n_kv; ++kv) dst_b64[kv] = (double)bp[kv];
                        }
                    }
                    compute_sel_summary(n_rows, n_kv, n_batch, mask_ne3, k_sel, base_f64, m_host, &args, cand_metal_ids, cand_metal_mask, &cand_vs_base);
                    free(base_f64);
                }
            }

            // Optional stock capture verification in replay_file mode
            int has_stock_capture = 0;
            double stock_vs_base_nmse = 0.0, stock_vs_base_max_abs = 0.0;
            if (is_replay && has_base) {
                char spath[1024];
                snprintf(spath, sizeof(spath), "%s/stock_scores.bin", replay_dir);
                size_t sc_bytes = (size_t)n_rows * (size_t)n_kv * sizeof(float);
                float *stock_sc = (float *)malloc(sc_bytes);
                if (stock_sc && read_binary_file(spath, stock_sc, sc_bytes) == 0) {
                    has_stock_capture = 1;
                    double sse = 0.0, ssr = 0.0;
                    for (int s = 0; s < n_stream; ++s) {
                        for (int b = 0; b < n_batch; ++b) {
                            const float *bp = (const float *)(base_dst_host + (uint64_t)b * args.nb1 + (uint64_t)s * args.nb3);
                            const float *sp = stock_sc + ((size_t)s * (size_t)n_batch + (size_t)b) * (size_t)n_kv;
                            for (int kv = 0; kv < n_kv; ++kv) {
                                if (isinf(sp[kv]) && sp[kv] < 0.0f) continue;
                                double e = (double)bp[kv] - (double)sp[kv];
                                sse += e * e;
                                ssr += (double)sp[kv] * (double)sp[kv];
                                if (fabs(e) > stock_vs_base_max_abs) stock_vs_base_max_abs = fabs(e);
                            }
                        }
                    }
                    stock_vs_base_nmse = ssr > 1e-24 ? (sse / ssr) : sse;
                }
                free(stock_sc);
            }

            // Emit JSON payload
            printf("{\"ok\":%s,\"registry_id\":\"0x%016llx\",\"math_mode\":\"%s\","
                   "\"nmse\":%.12e,\"max_abs\":%.12e,\"inf_mismatch\":%d,"
                   "\"nan_count\":%d,\"oob_corrupt\":%d,\"input_mutated\":%d,\"finite_count\":%d,"
                   "\"th_max\":%d,\"th_width\":%d,\"gpu_ms\":%.6f,"
                   "\"k_sel\":%d,\"cand_topk_ms\":%.6f,\"cand_mask_ms\":%.6f",
                   nmse_ok ? "true" : "false", (unsigned long long)dev.registryID,
                   math_safe ? "safe" : "fast",
                   nmse, max_abs, inf_mismatch, nan_count, oob_corrupt, input_mutated, finite_count,
                   th_max, th_width, gpu_ms, k_sel, cand_topk_ms, cand_mask_ms);

            if (k_sel > 0) {
                printf(",\"cand_vs_oracle\":"); print_sel_summary_json(&cand_vs_oracle);
                printf(",\"cand_cpu_vs_oracle\":"); print_sel_summary_json(&cand_cpu_vs_oracle);
                printf(",\"ref32_metal_vs_oracle\":"); print_sel_summary_json(&ref32_metal_vs_oracle);
                printf(",\"selector_parity\":{\"cand_metal_vs_cpu_mismatch\":%d,\"ref32_metal_vs_cpu_mismatch\":%d}",
                       cand_metal_vs_cpu_mismatch, ref32_metal_vs_cpu_mismatch);
                if (has_base) {
                    printf(",\"base_nmse\":%.12e,\"base_vs_oracle\":", base_nmse);
                    print_sel_summary_json(&base_vs_oracle);
                    printf(",\"cand_vs_base\":");
                    print_sel_summary_json(&cand_vs_base);
                }
            }

            if (pos_a >= 0 && pos_b >= 0 && k_sel > 0) {
                const float *cand_r0 = (const float *)dst_host;
                const float *base_r0 = has_base ? (const float *)base_dst_host : NULL;
                int cand_m_has_a = 0, cand_m_has_b = 0, cand_c_has_a = 0, cand_c_has_b = 0;
                int base_m_has_a = 0, base_m_has_b = 0, ref_m_has_a = 0, ref_m_has_b = 0;
                for (int i = 0; i < k_sel; ++i) {
                    if (cand_metal_ids[i] == pos_a) cand_m_has_a = 1;
                    if (cand_metal_ids[i] == pos_b) cand_m_has_b = 1;
                    if (cand_cpu_ids[i] == pos_a) cand_c_has_a = 1;
                    if (cand_cpu_ids[i] == pos_b) cand_c_has_b = 1;
                    if (ref32_metal_ids[i] == pos_a) ref_m_has_a = 1;
                    if (ref32_metal_ids[i] == pos_b) ref_m_has_b = 1;
                    if (has_base) {
                        if (base_metal_ids[i] == pos_a) base_m_has_a = 1;
                        if (base_metal_ids[i] == pos_b) base_m_has_b = 1;
                    }
                }
                int cand_mask_a_vis = (cand_metal_mask && !isinf(f16_to_f32(cand_metal_mask[pos_a]))) ? 1 : 0;
                int cand_mask_b_vis = (cand_metal_mask && !isinf(f16_to_f32(cand_metal_mask[pos_b]))) ? 1 : 0;
                printf(",\"probe_ab\":{\"pos_a\":%d,\"pos_b\":%d,"
                       "\"ref64_a\":%.12f,\"ref64_b\":%.12f,\"cand_a\":%.12f,\"cand_b\":%.12f,"
                       "\"base_a\":%.12f,\"base_b\":%.12f,"
                       "\"ref_metal_has_a\":%s,\"ref_metal_has_b\":%s,"
                       "\"base_metal_has_a\":%s,\"base_metal_has_b\":%s,"
                       "\"cand_metal_has_a\":%s,\"cand_metal_has_b\":%s,"
                       "\"cand_cpu_has_a\":%s,\"cand_cpu_has_b\":%s,"
                       "\"cand_mask_a_visible\":%s,\"cand_mask_b_visible\":%s}",
                       pos_a, pos_b, ref64[pos_a], ref64[pos_b],
                       (double)cand_r0[pos_a], (double)cand_r0[pos_b],
                       base_r0 ? (double)base_r0[pos_a] : 0.0, base_r0 ? (double)base_r0[pos_b] : 0.0,
                       ref_m_has_a ? "true" : "false", ref_m_has_b ? "true" : "false",
                       base_m_has_a ? "true" : "false", base_m_has_b ? "true" : "false",
                       cand_m_has_a ? "true" : "false", cand_m_has_b ? "true" : "false",
                       cand_c_has_a ? "true" : "false", cand_c_has_b ? "true" : "false",
                       cand_mask_a_vis ? "true" : "false", cand_mask_b_vis ? "true" : "false");
            }

            if (has_stock_capture) {
                printf(",\"stock_capture_fidelity\":{\"vs_baseline_nmse\":%.12e,\"vs_baseline_max_abs\":%.12e}",
                       stock_vs_base_nmse, stock_vs_base_max_abs);
            }

            if (bcounters != nil) {
                const uint32_t *ctrs = (const uint32_t *)bcounters.contents;
                printf(",\"counters\":[");
                for (int c = 0; c < counters_u32; ++c) printf("%s%u", c ? "," : "", ctrs[c]);
                printf("]");
            }
            printf("}\n");

            free(ref64); free(ref32);
            free(cand_metal_ids); free(cand_cpu_ids); free(cand_metal_mask);
            free(base_metal_ids); free(base_metal_mask); free(base_dst_host);
            free(ref32_metal_ids); free(ref32_cpu_ids);
            free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);
            return nmse_ok ? 0 : 1;
        }

        if (!strcmp(mode, "bench")) {
            if (!base_path) {
                printf("{\"ok\":false,\"error\":\"bench mode requires --baseline\"}\n");
                return 2;
            }
            NSString *base_src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:base_path]
                                                           encoding:NSUTF8StringEncoding error:&io_err];
            if (!base_src) {
                printf("{\"ok\":false,\"error\":\"failed to read baseline file\"}\n");
                return 1;
            }
            LaunchSpec base_spec = parse_launch_spec(base_src);
            id<MTLComputePipelineState> base_pso = build_pipeline(dev, base_src, (int16_t)nh, math_safe, &comp_err);
            if (!base_pso) {
                printf("{\"ok\":false,\"error\":\"failed to compile baseline\"}\n");
                return 1;
            }

            double a1_ms = 0.0, b_ms = 0.0, a2_ms = 0.0;
            int rc1 = run_dispatch_timed(queue, base_pso, &base_spec, &args, n_stream, bq, bk, bw, bm, bdst, nil, warmup, reps, &a1_ms);
            int rc2 = run_dispatch_timed(queue, pso,      &cand_spec, &args, n_stream, bq, bk, bw, bm, bdst, nil, warmup, reps, &b_ms);
            int rc3 = run_dispatch_timed(queue, base_pso, &base_spec, &args, n_stream, bq, bk, bw, bm, bdst, nil, warmup, reps, &a2_ms);
            if (rc1 || rc2 || rc3) {
                free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);
                printf("{\"ok\":false,\"error\":\"A-B-A dispatch failed rc=%d/%d/%d\"}\n", rc1, rc2, rc3);
                return 1;
            }

            int bench_input_mutated = 0;
            download_private(dev, queue, bm, m_host, m_bytes);
            if (fnv1a64(m_host, m_bytes) != m_hash_before) bench_input_mutated |= 8;

            uint8_t *base_dst_host = (uint8_t *)malloc(dst_bytes);
            if (!base_dst_host) {
                free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);
                printf("{\"ok\":false,\"error\":\"host OOM during bench verify\"}\n");
                return 1;
            }
            download_private(dev, queue, bdst, base_dst_host, dst_bytes);

            fill_f32_nan_sentinel(dst_host, dst_bytes, sentinel_bits);
            bdst = upload_private(dev, queue, dst_host, dst_bytes);
            double v_ms = 0.0;
            int rcv = run_dispatch_timed(queue, pso, &cand_spec, &args, n_stream, bq, bk, bw, bm, bdst, nil, 0, 1, &v_ms);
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
                        if (!isfinite(got)) { nan_count += 1; continue; }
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
            free(base_dst_host); free(q_host); free(k_host); free(w_host); free(m_host); free(dst_host);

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
