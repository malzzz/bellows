#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <objc/runtime.h>
#include <dispatch/dispatch.h>
#include <limits.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline BOOL checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    return !__builtin_mul_overflow(a, b, out);
}

typedef struct {
    uint32_t is_pair;
    int32_t kind1;
    int32_t layout1;
    uint32_t m1;
    uint32_t n1;
    uint32_t k1;
    uint32_t split_k1;
    int32_t kind2;
    int32_t layout2;
    uint32_t m2;
    uint32_t n2;
    uint32_t k2;
    uint32_t split_k2;
    double cpu_pre_commit_s;
} BellowsMetalTracePreCommit;

typedef uint64_t (*BellowsTracePreCommitFn)(const BellowsMetalTracePreCommit *info);
typedef void (*BellowsTracePostCommitFn)(uint64_t seq_id, double cpu_post_commit_s);
typedef void (*BellowsTraceCompleteFn)(
    uint64_t seq_id,
    double kernel_start_s,
    double kernel_end_s,
    double gpu_start_s,
    double gpu_end_s,
    uint64_t status
);

static _Atomic(int) g_bellows_trace_enabled = 0;
static os_unfair_lock g_bellows_trace_lock = OS_UNFAIR_LOCK_INIT;
static BellowsTracePreCommitFn g_bellows_trace_pre = NULL;
static BellowsTracePostCommitFn g_bellows_trace_post = NULL;
static BellowsTraceCompleteFn g_bellows_trace_complete = NULL;

double bellows_metal_now_secs(void) {
    static mach_timebase_info_data_t tb = {1, 1};
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        mach_timebase_info(&tb);
        if (tb.denom == 0) {
            tb.numer = 1;
            tb.denom = 1;
        }
    });
    uint64_t t = mach_absolute_time();
    return ((double)t * (double)tb.numer) / ((double)tb.denom * 1e9);
}

void bellows_metal_set_trace_hooks(
    BellowsTracePreCommitFn pre_fn,
    BellowsTracePostCommitFn post_fn,
    BellowsTraceCompleteFn complete_fn
) {
    os_unfair_lock_lock(&g_bellows_trace_lock);
    atomic_store_explicit(&g_bellows_trace_enabled, 0, memory_order_release);
    g_bellows_trace_pre = pre_fn;
    g_bellows_trace_post = post_fn;
    g_bellows_trace_complete = complete_fn;
    if (pre_fn != NULL && post_fn != NULL && complete_fn != NULL) {
        atomic_store_explicit(&g_bellows_trace_enabled, 1, memory_order_release);
    }
    os_unfair_lock_unlock(&g_bellows_trace_lock);
}

static int snapshot_trace_hooks(
    BellowsTracePreCommitFn *out_pre,
    BellowsTracePostCommitFn *out_post,
    BellowsTraceCompleteFn *out_complete
) {
    if (!atomic_load_explicit(&g_bellows_trace_enabled, memory_order_acquire)) {
        return 0;
    }
    os_unfair_lock_lock(&g_bellows_trace_lock);
    BellowsTracePreCommitFn pre = g_bellows_trace_pre;
    BellowsTracePostCommitFn post = g_bellows_trace_post;
    BellowsTraceCompleteFn comp = g_bellows_trace_complete;
    os_unfair_lock_unlock(&g_bellows_trace_lock);
    if (pre && post && comp) {
        *out_pre = pre;
        *out_post = post;
        *out_complete = comp;
        return 1;
    }
    return 0;
}

typedef enum {
    BELLOWS_LAYOUT_NN = 0, // A[M, K] * B[K, N] -> C[M, N]
    BELLOWS_LAYOUT_NT = 1, // A[M, K] * B[N, K]^T -> C[M, N]
    BELLOWS_LAYOUT_TN = 2, // A[K, M]^T * B[K, N] -> C[M, N]
} BellowsGemmLayout;

typedef enum {
    BELLOWS_GEMM_MPS_F32 = 0,
    BELLOWS_GEMM_MPS_F16_STAGED = 1,
    BELLOWS_GEMM_W64_F32_128x128 = 2,
    BELLOWS_GEMM_W64_F32_128x64 = 3,
    BELLOWS_GEMM_W64_F32_64x64 = 4,
    BELLOWS_GEMM_W64_F16STG_PK_128x128 = 5,
    BELLOWS_GEMM_W64_F16STG_F32ACC_128x128 = 6,
    BELLOWS_GEMM_LLAMA_W64_NK32_ACC_F32 = 7,
    BELLOWS_GEMM_LLAMA_W64_NK32_ACC_F16 = 8,
    BELLOWS_GEMM_LLAMA_W64_C7_BK64_ACC_F32 = 9,
    BELLOWS_GEMM_LLAMA_W64_C7_BK64_ACC_F16 = 10,
    BELLOWS_GEMM_MPS_F32_SWAP_T = 11,
} BellowsGemmKind;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t split_k;
    uint32_t k_slice;
    uint32_t swizzle_w;
} MetalGemmParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t ldc;
    uint32_t split_k;
} MetalSplitKReduceParams;

typedef struct {
    uint32_t rows;
    uint32_t cols;
    uint32_t ld_in;
    uint32_t ld_out;
} MetalTransposeParams;

typedef struct {
    uint32_t count;
} MetalCastParams;

typedef struct {
    int32_t ne00;
    int32_t ne0;
    int32_t ne1;
    uint64_t nb01;
    uint64_t nb11;
    int32_t swz;
    int32_t acc_f32;
} BellowsLlamaMulMmArgs;

typedef struct {
    uint64_t registry_id;
    uint32_t thread_execution_width;
    uint32_t has_unified_memory;
    uint32_t supports_mps;
    uint64_t max_buffer_length;
    uint64_t recommended_max_working_set;
    char name[128];
    char arch_name[128];
} BellowsMetalDeviceInfo;

typedef struct {
    int32_t status; // 0 = ok, non-zero = error
    uint32_t iter_count;
    double batched_total_gpu_ms_per_iter;
    double batched_wall_ms_per_iter;
    double prep_gpu_ms_per_iter;
    double gemm_only_gpu_ms_per_iter;
    char error_msg[256];
} BellowsGemmBenchResult;

typedef struct {
    uint32_t B;
    uint32_t T;
    uint32_t H;
    uint32_t DH;
    float scale;
} MetalCausalAttnParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t split_m;
} MetalBiasGradParams;

typedef struct {
    uint32_t M;
    uint32_t V;
    uint32_t D;
} MetalEmbeddingBwdParams;

typedef struct {
    uint32_t count;
    uint32_t aligned_vec;
} MetalT4CountParams;

typedef struct {
    uint32_t rows;
    uint32_t cols;
} MetalT4Matrix2DParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t split_k;
    uint32_t aligned_vec;
} MetalT4SplitKReduceParams;

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t has_bias;
    uint32_t aligned_vec;
} MetalT4BiasAddParams;

typedef struct {
    uint32_t M;
    uint32_t D;
    uint32_t has_bias;
    uint32_t aligned_vec;
} MetalT4QkvParams;

typedef struct {
    uint32_t M;
    uint32_t D;
    float eps;
    uint32_t split_m;
    uint32_t has_beta;
} MetalT4LnParams;

typedef struct {
    uint32_t B;
    uint32_t T;
    uint32_t H;
    uint32_t DH;
    float scale;
    uint32_t flags;
} MetalT4AttnParams;

typedef struct {
    uint32_t count;
    uint32_t partial_offset;
    uint32_t num_groups;
    uint32_t aligned_vec;
    float inv_scale;
} MetalT6SqNormParams;

typedef struct {
    uint32_t total_partials;
} MetalT6SqNormFinParams;

typedef struct {
    uint32_t count;
    uint32_t first_step;
    uint32_t aligned_vec;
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
} MetalT6AdamWParams;

typedef struct {
    uint32_t count;
    uint32_t aligned_vec;
} MetalT6GradAccumParams;

typedef struct {
    uint32_t count;
    void *buf_g_ptr;
    uint64_t g_offset;
} BellowsRawSqNormOp;

typedef struct {
    uint32_t count;
    uint32_t first_step;
    float wd_factor;
    void *buf_w_in_ptr;
    uint64_t w_in_offset;
    void *buf_g_in_ptr;
    uint64_t g_in_offset;
    void *buf_m1_in_ptr;
    uint64_t m1_in_offset;
    void *buf_m2_in_ptr;
    uint64_t m2_in_offset;
    void *buf_w_out_ptr;
    uint64_t w_out_offset;
    void *buf_m1_out_ptr;
    uint64_t m1_out_offset;
    void *buf_m2_out_ptr;
    uint64_t m2_out_offset;
} BellowsRawAdamWOp;

typedef struct {
    float lr;
    float beta1;
    float beta2;
    float one_minus_beta1;
    float one_minus_beta2;
    float inv_bias_corr1;
    float inv_bias_corr2;
    float eps;
    float grad_scale;
} BellowsRawAdamWHyper;

typedef struct {
    uint32_t count;
    void *buf_a_ptr;
    uint64_t a_offset;
    void *buf_b_ptr;
    uint64_t b_offset;
    void *buf_out_ptr;
    uint64_t out_offset;
} BellowsRawGradAccumOp;

@interface BellowsMetalState : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
@property (nonatomic, strong) NSMutableDictionary<NSString *, MPSMatrixMultiplication *> *mpsOps;
@property (nonatomic, strong) id<MTLBuffer> scratchCT;
@property (nonatomic, assign) size_t scratchCTBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchPartial;
@property (nonatomic, assign) size_t scratchPartialBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchAttnD;
@property (nonatomic, assign) size_t scratchAttnDBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchBiasPartial;
@property (nonatomic, assign) size_t scratchBiasPartialBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchF16A;
@property (nonatomic, assign) size_t scratchF16ABytes;
@property (nonatomic, strong) id<MTLBuffer> scratchF16B;
@property (nonatomic, assign) size_t scratchF16BBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchF16C;
@property (nonatomic, assign) size_t scratchF16CBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchLnPartialDG;
@property (nonatomic, assign) size_t scratchLnPartialDGBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchLnPartialDB;
@property (nonatomic, assign) size_t scratchLnPartialDBBytes;
@property (nonatomic, strong) id<MTLBuffer> scratchOptimPartial;
@property (nonatomic, assign) size_t scratchOptimPartialBytes;
@property (nonatomic, strong) id<MTLCommandBuffer> lastSubmittedCb;
@property (nonatomic, assign) uint64_t asyncErrorCount;
@property (nonatomic, assign) uint32_t threadExecutionWidth;
@end

@implementation BellowsMetalState
@end

static id<MTLComputePipelineState> compile_fn(
    id<MTLDevice> device,
    id<MTLLibrary> lib,
    NSString *name,
    char *err_buf,
    size_t err_cap
) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        snprintf(err_buf, err_cap, "missing MSL function: %s", [name UTF8String]);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        snprintf(err_buf, err_cap, "PSO fail (%s): %s", [name UTF8String],
                 err ? [[err localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    return pso;
}

static id<MTLBuffer> alloc_private_or_shared(id<MTLDevice> device, size_t bytes) {
    size_t len = bytes > 0 ? bytes : 4;
    MTLResourceOptions opts = device.hasUnifiedMemory ? MTLResourceStorageModeShared
                                                      : MTLResourceStorageModePrivate;
    return [device newBufferWithLength:len options:opts];
}

static int upload_buffer(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    id<MTLBuffer> dst,
    const void *src_data,
    size_t bytes
) {
    if (bytes == 0) return 0;
    if (device.hasUnifiedMemory) {
        memcpy(dst.contents, src_data, bytes);
        return 0;
    }
    id<MTLBuffer> stg = [device newBufferWithBytes:src_data
                                            length:bytes
                                           options:MTLResourceStorageModeShared];
    if (!stg) return -1;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return (cb.status == MTLCommandBufferStatusCompleted) ? 0 : -2;
}

static int download_buffer(
    id<MTLDevice> device,
    id<MTLCommandQueue> queue,
    id<MTLBuffer> src,
    void *dst_data,
    size_t bytes
) {
    if (bytes == 0) return 0;
    if (device.hasUnifiedMemory) {
        memcpy(dst_data, src.contents, bytes);
        return 0;
    }
    id<MTLBuffer> stg = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!stg) return -1;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:0 toBuffer:stg destinationOffset:0 size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return -2;
    memcpy(dst_data, stg.contents, bytes);
    return 0;
}

void *bellows_metal_create(
    uint64_t target_registry_id,
    const char *gemm_w64_src,
    const char *llama_w64_src,
    BellowsMetalDeviceInfo *out_info,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
        id<MTLDevice> chosen = nil;
        for (id<MTLDevice> d in devs) {
            if (target_registry_id == 0) {
                if (!d.hasUnifiedMemory) {
                    chosen = d;
                    break;
                }
            } else if (d.registryID == target_registry_id) {
                chosen = d;
                break;
            }
        }
        if (!chosen && target_registry_id == 0 && devs.count > 0) {
            chosen = devs[0];
        }
        if (!chosen) {
            snprintf(err_buf, err_cap, "Metal device with registryID 0x%016llx not found",
                     (unsigned long long)target_registry_id);
            return NULL;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_2;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }

        NSError *err = nil;
        id<MTLLibrary> gemm_lib = [chosen newLibraryWithSource:[NSString stringWithUTF8String:gemm_w64_src]
                                                       options:opts
                                                         error:&err];
        if (!gemm_lib) {
            snprintf(err_buf, err_cap, "failed compiling gemm_w64.metal: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        // For bellows-llama wave64 kernels, match bellows-llama's default fast-math compile mode
        // (packed half2 FMA contraction) just like ggml-metal.
        MTLCompileOptions *llama_opts = [[MTLCompileOptions alloc] init];
        llama_opts.languageVersion = MTLLanguageVersion3_2;
        id<MTLLibrary> llama_lib = [chosen newLibraryWithSource:[NSString stringWithUTF8String:llama_w64_src]
                                                        options:llama_opts
                                                          error:&err];
        if (!llama_lib) {
            snprintf(err_buf, err_cap, "failed compiling bellows_llama_w64.metal: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        BellowsMetalState *state = [[BellowsMetalState alloc] init];
        state.device = chosen;
        state.queue = [chosen newCommandQueue];
        state.pipelines = [NSMutableDictionary dictionary];
        state.mpsOps = [NSMutableDictionary dictionary];

        NSArray<NSString *> *gemm_fns = @[
            @"gemm_w64_f32_128x128_nn",
            @"gemm_w64_f32_128x128_nt",
            @"gemm_w64_f32_128x128_tn",
            @"gemm_w64_f32_128x64_nn",
            @"gemm_w64_f32_128x64_nt",
            @"gemm_w64_f32_128x64_tn",
            @"gemm_w64_f32_64x64_nn",
            @"gemm_w64_f32_64x64_nt",
            @"gemm_w64_f32_64x64_tn",
            @"gemm_w64_f16stg_pk_128x128_nn",
            @"gemm_w64_f16stg_pk_128x128_nt",
            @"gemm_w64_f16stg_pk_128x128_tn",
            @"gemm_w64_f16stg_f32acc_128x128_nn",
            @"gemm_w64_f16stg_f32acc_128x128_nt",
            @"gemm_w64_f16stg_f32acc_128x128_tn",
            @"gemm_splitk_reduce_f32",
            @"transpose_f32_2d",
            @"cast_f32_to_f16",
        ];
        for (NSString *fn_name in gemm_fns) {
            id<MTLComputePipelineState> pso = compile_fn(chosen, gemm_lib, fn_name, err_buf, err_cap);
            if (!pso) return NULL;
            state.pipelines[fn_name] = pso;
            state.threadExecutionWidth = (uint32_t)pso.threadExecutionWidth;
        }

        NSArray<NSString *> *llama_fns = @[
            @"llama_mul_mm_f32_f32_bk64_w64",
            @"llama_mul_mm_f32_f32_bk64m_w64",
            @"llama_mul_mm_f32_f32_nk32_w64",
        ];
        for (NSString *fn_name in llama_fns) {
            id<MTLComputePipelineState> pso = compile_fn(chosen, llama_lib, fn_name, err_buf, err_cap);
            if (!pso) return NULL;
            state.pipelines[fn_name] = pso;
        }

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            out_info->registry_id = chosen.registryID;
            out_info->thread_execution_width = state.threadExecutionWidth;
            out_info->has_unified_memory = chosen.hasUnifiedMemory ? 1 : 0;
            out_info->supports_mps = MPSSupportsMTLDevice(chosen) ? 1 : 0;
            out_info->max_buffer_length = chosen.maxBufferLength;
            out_info->recommended_max_working_set = chosen.recommendedMaxWorkingSetSize;
            snprintf(out_info->name, sizeof(out_info->name), "%s", [chosen.name UTF8String]);
            snprintf(out_info->arch_name, sizeof(out_info->arch_name), "%s",
                     [chosen.architecture.name UTF8String]);
        }

        return (__bridge_retained void *)state;
    }
}

void bellows_metal_destroy(void *ctx_ptr) {
    if (!ctx_ptr) return;
    @autoreleasepool {
        BellowsMetalState *state = (__bridge_transfer BellowsMetalState *)ctx_ptr;
        (void)state;
    }
}

static void encode_transpose_offset(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> src,
    NSUInteger src_offset,
    id<MTLBuffer> dst,
    NSUInteger dst_offset,
    uint32_t rows,
    uint32_t cols,
    uint32_t ld_in,
    uint32_t ld_out
) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> pso = state.pipelines[@"transpose_f32_2d"];
    MetalTransposeParams tp = { rows, cols, ld_in, ld_out };
    [enc setComputePipelineState:pso];
    [enc setBytes:&tp length:sizeof(tp) atIndex:0];
    [enc setBuffer:src offset:src_offset atIndex:1];
    [enc setBuffer:dst offset:dst_offset atIndex:2];
    MTLSize tg = MTLSizeMake(32, 8, 1);
    MTLSize grid = MTLSizeMake((cols + 31) / 32, (rows + 31) / 32, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
}

static void encode_transpose(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> src,
    id<MTLBuffer> dst,
    uint32_t rows,
    uint32_t cols,
    uint32_t ld_in,
    uint32_t ld_out
) {
    encode_transpose_offset(state, cb, src, 0, dst, 0, rows, cols, ld_in, ld_out);
}

static void encode_cast_f32_to_f16(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> src,
    id<MTLBuffer> dst,
    uint32_t count
) {
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> pso = state.pipelines[@"cast_f32_to_f16"];
    MetalCastParams cp = { count };
    [enc setComputePipelineState:pso];
    [enc setBytes:&cp length:sizeof(cp) atIndex:0];
    [enc setBuffer:src offset:0 atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    uint32_t vecs = (count + 3) / 4;
    MTLSize tg = MTLSizeMake(256, 1, 1);
    MTLSize grid = MTLSizeMake((vecs + 255) / 256, 1, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
}

static NSString *w64_fn_name(BellowsGemmKind kind, BellowsGemmLayout layout) {
    const char *suf = (layout == BELLOWS_LAYOUT_NN) ? "nn"
                    : (layout == BELLOWS_LAYOUT_NT) ? "nt" : "tn";
    switch (kind) {
        case BELLOWS_GEMM_W64_F32_128x128:
            return [NSString stringWithFormat:@"gemm_w64_f32_128x128_%s", suf];
        case BELLOWS_GEMM_W64_F32_128x64:
            return [NSString stringWithFormat:@"gemm_w64_f32_128x64_%s", suf];
        case BELLOWS_GEMM_W64_F32_64x64:
            return [NSString stringWithFormat:@"gemm_w64_f32_64x64_%s", suf];
        case BELLOWS_GEMM_W64_F16STG_PK_128x128:
            return [NSString stringWithFormat:@"gemm_w64_f16stg_pk_128x128_%s", suf];
        case BELLOWS_GEMM_W64_F16STG_F32ACC_128x128:
            return [NSString stringWithFormat:@"gemm_w64_f16stg_f32acc_128x128_%s", suf];
        default:
            return nil;
    }
}

void bellows_metal_bench_gemm(
    void *ctx_ptr,
    int32_t kind_raw,
    int32_t layout_raw,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t lda,
    uint32_t ldb,
    uint32_t ldc,
    uint32_t split_k,
    uint32_t swizzle_w,
    uint32_t warmup_iters,
    uint32_t bench_iters,
    const float *host_a,
    size_t a_len,
    const float *host_b,
    size_t b_len,
    float *host_c_out,
    size_t c_len,
    double *out_iter_gpu_ms,
    BellowsGemmBenchResult *out_res
) {
    memset(out_res, 0, sizeof(*out_res));
    if (!ctx_ptr) {
        out_res->status = -1;
        snprintf(out_res->error_msg, sizeof(out_res->error_msg), "null metal context");
        return;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        BellowsGemmKind kind = (BellowsGemmKind)kind_raw;
        BellowsGemmLayout layout = (BellowsGemmLayout)layout_raw;
        if (split_k == 0) split_k = 1;

        if (M == 0 || N == 0 || K == 0) {
            out_res->status = 1;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                     "GEMM dimensions must be > 0 (got M=%u, N=%u, K=%u)", M, N, K);
            return;
        }
        if (bench_iters == 0) {
            out_res->status = 1;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                     "bench_iters must be >= 1");
            return;
        }
        uint32_t min_lda = (layout == BELLOWS_LAYOUT_TN) ? M : K;
        uint32_t min_ldb = (layout == BELLOWS_LAYOUT_NT) ? K : N;
        if (lda < min_lda || ldb < min_ldb || ldc < N) {
            out_res->status = 1;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                     "invalid strides: lda=%u (min %u), ldb=%u (min %u), ldc=%u (min %u)",
                     lda, min_lda, ldb, min_ldb, ldc, N);
            return;
        }

        BOOL is_llama_c7 = (kind == BELLOWS_GEMM_LLAMA_W64_C7_BK64_ACC_F32 ||
                            kind == BELLOWS_GEMM_LLAMA_W64_C7_BK64_ACC_F16);
        BOOL is_llama = is_llama_c7 ||
                        (kind == BELLOWS_GEMM_LLAMA_W64_NK32_ACC_F32 ||
                         kind == BELLOWS_GEMM_LLAMA_W64_NK32_ACC_F16);
        if (is_llama_c7 && (K % 64 != 0)) {
            out_res->status = 2;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                     "bellows-llama C7 BK=64 requires K %% 64 == 0 (got K=%u)", K);
            return;
        }
        if (is_llama_c7 && ((layout == BELLOWS_LAYOUT_NT && ((lda & 3) != 0 || (ldb & 3) != 0)) ||
                            (layout == BELLOWS_LAYOUT_NN && ((lda & 3) != 0)))) {
            out_res->status = 2;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                     "bellows-llama C7 BK=64 requires 16-byte aligned input row strides (got lda=%u, ldb=%u)",
                     lda, ldb);
            return;
        }
        if (is_llama && (ldc != N)) {
            out_res->status = 3;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                     "bellows-llama mul_mm_w64 requires contiguous output ldc == N (got ldc=%u, N=%u)",
                     ldc, N);
            return;
        }

        size_t a_bytes = a_len * sizeof(float);
        size_t b_bytes = b_len * sizeof(float);
        size_t c_bytes = c_len * sizeof(float);

        id<MTLBuffer> bufA = alloc_private_or_shared(state.device, a_bytes);
        id<MTLBuffer> bufB = alloc_private_or_shared(state.device, b_bytes);
        id<MTLBuffer> bufC = alloc_private_or_shared(state.device, c_bytes);
        if (!bufA || !bufB || !bufC) {
            out_res->status = -2;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed allocating VRAM buffers");
            return;
        }

        if (upload_buffer(state.device, state.queue, bufA, host_a, a_bytes) != 0 ||
            upload_buffer(state.device, state.queue, bufB, host_b, b_bytes) != 0) {
            out_res->status = -3;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed uploading A/B to VRAM");
            return;
        }

        // Optional auxiliary buffers depending on kernel path
        id<MTLBuffer> bufPartial = nil;
        id<MTLBuffer> bufAT = nil;
        id<MTLBuffer> bufBT = nil;
        id<MTLBuffer> bufCT = nil;
        id<MTLBuffer> bufAF16 = nil;
        id<MTLBuffer> bufBF16 = nil;

        if (split_k > 1 && (kind >= BELLOWS_GEMM_W64_F32_128x128 && kind <= BELLOWS_GEMM_W64_F16STG_F32ACC_128x128)) {
            size_t p_bytes = (size_t)split_k * (size_t)M * (size_t)N * sizeof(float);
            bufPartial = alloc_private_or_shared(state.device, p_bytes);
            if (!bufPartial) {
                out_res->status = -4;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed allocating split-K partial buffer");
                return;
            }
        }

        if (is_llama) {
            if (layout == BELLOWS_LAYOUT_NN) {
                // Need B^T [N, K]
                bufBT = alloc_private_or_shared(state.device, (size_t)N * K * sizeof(float));
                if (!bufBT) {
                    out_res->status = -4;
                    snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed allocating transpose buffer BT");
                    return;
                }
            } else if (layout == BELLOWS_LAYOUT_TN) {
                // Need A_logical [M, K] = A_phys[K, M]^T and B^T [N, K] = B_phys[K, N]^T
                bufAT = alloc_private_or_shared(state.device, (size_t)M * K * sizeof(float));
                bufBT = alloc_private_or_shared(state.device, (size_t)N * K * sizeof(float));
                if (!bufAT || !bufBT) {
                    out_res->status = -4;
                    snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed allocating transpose buffers AT/BT");
                    return;
                }
            }
        }

        // MPS objects (created once outside timing loop)
        MPSMatrixMultiplication *mpsOp = nil;
        MPSMatrix *mpsA = nil;
        MPSMatrix *mpsB = nil;
        MPSMatrix *mpsC = nil;

        if (kind == BELLOWS_GEMM_MPS_F32) {
            if (!MPSSupportsMTLDevice(state.device)) {
                out_res->status = 4;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg), "MPS not supported on device");
                return;
            }
            BOOL tL = (layout == BELLOWS_LAYOUT_TN);
            BOOL tR = (layout == BELLOWS_LAYOUT_NT);
            NSUInteger aRows = tL ? K : M;
            NSUInteger aCols = tL ? M : K;
            NSUInteger bRows = tR ? N : K;
            NSUInteger bCols = tR ? K : N;
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:aRows
                                                                            columns:aCols
                                                                           rowBytes:(NSUInteger)lda * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:bRows
                                                                            columns:bCols
                                                                           rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                            columns:N
                                                                           rowBytes:(NSUInteger)ldc * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            mpsA = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:dA];
            mpsB = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:dB];
            mpsC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:dC];
            mpsOp = [[MPSMatrixMultiplication alloc] initWithDevice:state.device
                                                      transposeLeft:tL
                                                     transposeRight:tR
                                                         resultRows:M
                                                      resultColumns:N
                                                    interiorColumns:K
                                                              alpha:1.0
                                                               beta:0.0];
        } else if (kind == BELLOWS_GEMM_MPS_F32_SWAP_T) {
            if (!MPSSupportsMTLDevice(state.device)) {
                out_res->status = 4;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg), "MPS not supported on device");
                return;
            }
            // Compute C^T [N, M] = op(B)^T * op(A)^T via MPS_F32, then transpose into C [M, N].
            BOOL tL = (layout == BELLOWS_LAYOUT_NN || layout == BELLOWS_LAYOUT_TN);
            BOOL tR = (layout == BELLOWS_LAYOUT_NN || layout == BELLOWS_LAYOUT_NT);
            NSUInteger bRows = (layout == BELLOWS_LAYOUT_NT) ? N : K;
            NSUInteger bCols = (layout == BELLOWS_LAYOUT_NT) ? K : N;
            NSUInteger aRows = (layout == BELLOWS_LAYOUT_TN) ? K : M;
            NSUInteger aCols = (layout == BELLOWS_LAYOUT_TN) ? M : K;
            bufCT = alloc_private_or_shared(state.device, (size_t)N * (size_t)M * sizeof(float));
            if (!bufCT) {
                out_res->status = -4;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed allocating MPS swap-T output buffer");
                return;
            }
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:bRows
                                                                            columns:bCols
                                                                           rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:aRows
                                                                            columns:aCols
                                                                           rowBytes:(NSUInteger)lda * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor *dCT = [MPSMatrixDescriptor matrixDescriptorWithRows:N
                                                                             columns:M
                                                                            rowBytes:(NSUInteger)M * sizeof(float)
                                                                            dataType:MPSDataTypeFloat32];
            mpsA = [[MPSMatrix alloc] initWithBuffer:bufB descriptor:dB];
            mpsB = [[MPSMatrix alloc] initWithBuffer:bufA descriptor:dA];
            mpsC = [[MPSMatrix alloc] initWithBuffer:bufCT descriptor:dCT];
            mpsOp = [[MPSMatrixMultiplication alloc] initWithDevice:state.device
                                                      transposeLeft:tL
                                                     transposeRight:tR
                                                         resultRows:N
                                                      resultColumns:M
                                                    interiorColumns:K
                                                              alpha:1.0
                                                               beta:0.0];
        } else if (kind == BELLOWS_GEMM_MPS_F16_STAGED) {
            if (!MPSSupportsMTLDevice(state.device)) {
                out_res->status = 4;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg), "MPS not supported on device");
                return;
            }
            BOOL tL = (layout == BELLOWS_LAYOUT_TN);
            BOOL tR = (layout == BELLOWS_LAYOUT_NT);
            NSUInteger aRows = tL ? K : M;
            NSUInteger aCols = tL ? M : K;
            NSUInteger bRows = tR ? N : K;
            NSUInteger bCols = tR ? K : N;
            // For MPS F16 staged, cast contiguous A and B to half (only when lda == aCols && ldb == bCols).
            if (lda != aCols || ldb != bCols || ldc != N) {
                out_res->status = 5;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                         "MPS_F16_STAGED expects contiguous lda/ldb/ldc");
                return;
            }
            bufAF16 = alloc_private_or_shared(state.device, a_len * sizeof(uint16_t));
            bufBF16 = alloc_private_or_shared(state.device, b_len * sizeof(uint16_t));
            if (!bufAF16 || !bufBF16) {
                out_res->status = -4;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed allocating F16 staging buffers");
                return;
            }
            // MPS supports mixed Float16 inputs -> Float32 output natively on macOS!
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:aRows
                                                                            columns:aCols
                                                                           rowBytes:aCols * sizeof(uint16_t)
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:bRows
                                                                            columns:bCols
                                                                           rowBytes:bCols * sizeof(uint16_t)
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                            columns:N
                                                                           rowBytes:(NSUInteger)ldc * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
            mpsA = [[MPSMatrix alloc] initWithBuffer:bufAF16 descriptor:dA];
            mpsB = [[MPSMatrix alloc] initWithBuffer:bufBF16 descriptor:dB];
            mpsC = [[MPSMatrix alloc] initWithBuffer:bufC descriptor:dC];
            mpsOp = [[MPSMatrixMultiplication alloc] initWithDevice:state.device
                                                      transposeLeft:tL
                                                     transposeRight:tR
                                                         resultRows:M
                                                      resultColumns:N
                                                    interiorColumns:K
                                                              alpha:1.0
                                                               beta:0.0];
        }

        // Helper block to encode PREP only (input transpose or F32->F16 cast)
        void (^encode_prep)(id<MTLCommandBuffer>) = ^(id<MTLCommandBuffer> cb) {
            if (kind == BELLOWS_GEMM_MPS_F16_STAGED) {
                encode_cast_f32_to_f16(state, cb, bufA, bufAF16, (uint32_t)a_len);
                encode_cast_f32_to_f16(state, cb, bufB, bufBF16, (uint32_t)b_len);
            } else if (is_llama) {
                if (layout == BELLOWS_LAYOUT_NN) {
                    encode_transpose(state, cb, bufB, bufBT, K, N, ldb, K);
                } else if (layout == BELLOWS_LAYOUT_TN) {
                    encode_transpose(state, cb, bufA, bufAT, K, M, lda, K);
                    encode_transpose(state, cb, bufB, bufBT, K, N, ldb, K);
                }
            }
        };

        // Helper block to encode POST only (output transpose for MPS_F32_SWAP_T)
        void (^encode_post)(id<MTLCommandBuffer>) = ^(id<MTLCommandBuffer> cb) {
            if (kind == BELLOWS_GEMM_MPS_F32_SWAP_T) {
                encode_transpose(state, cb, bufCT, bufC, N, M, M, ldc);
            }
        };

        // Helper block to encode GEMM only (plus split-K reduction when split_k > 1)
        void (^encode_gemm)(id<MTLCommandBuffer>) = ^(id<MTLCommandBuffer> cb) {
            if (kind == BELLOWS_GEMM_MPS_F32 ||
                kind == BELLOWS_GEMM_MPS_F32_SWAP_T ||
                kind == BELLOWS_GEMM_MPS_F16_STAGED) {
                [mpsOp encodeToCommandBuffer:cb leftMatrix:mpsA rightMatrix:mpsB resultMatrix:mpsC];
            } else if (kind >= BELLOWS_GEMM_W64_F32_128x128 && kind <= BELLOWS_GEMM_W64_F16STG_F32ACC_128x128) {
                uint32_t BM = (kind == BELLOWS_GEMM_W64_F32_64x64) ? 64 : 128;
                uint32_t BN = (kind == BELLOWS_GEMM_W64_F32_128x64 || kind == BELLOWS_GEMM_W64_F32_64x64) ? 64 : 128;
                uint32_t BK = (kind >= BELLOWS_GEMM_W64_F16STG_PK_128x128) ? 32 : 16;
                uint32_t k_per = (K + split_k - 1) / split_k;
                uint32_t k_slice = ((k_per + BK - 1) / BK) * BK;
                if (split_k == 1) k_slice = K;

                NSString *fn = w64_fn_name(kind, layout);
                id<MTLComputePipelineState> pso = state.pipelines[fn];
                MetalGemmParams gp = { M, N, K, lda, ldb, ldc, split_k, k_slice, swizzle_w };
                id<MTLBuffer> dstBuf = (split_k > 1) ? bufPartial : bufC;

                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                [enc setBuffer:bufA offset:0 atIndex:1];
                [enc setBuffer:bufB offset:0 atIndex:2];
                [enc setBuffer:dstBuf offset:0 atIndex:3];
                MTLSize tg = MTLSizeMake(256, 1, 1);
                MTLSize grid = MTLSizeMake((N + BN - 1) / BN, (M + BM - 1) / BM, split_k);
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];

                if (split_k > 1) {
                    id<MTLComputeCommandEncoder> renc = [cb computeCommandEncoder];
                    id<MTLComputePipelineState> rpso = state.pipelines[@"gemm_splitk_reduce_f32"];
                    MetalSplitKReduceParams rp = { M, N, ldc, split_k };
                    [renc setComputePipelineState:rpso];
                    [renc setBytes:&rp length:sizeof(rp) atIndex:0];
                    [renc setBuffer:bufPartial offset:0 atIndex:1];
                    [renc setBuffer:bufC offset:0 atIndex:2];
                    uint64_t total = (uint64_t)M * (uint64_t)N;
                    MTLSize rtg = MTLSizeMake(256, 1, 1);
                    MTLSize rgrid = MTLSizeMake((NSUInteger)((total + 255) / 256), 1, 1);
                    [renc dispatchThreadgroups:rgrid threadsPerThreadgroup:rtg];
                    [renc endEncoding];
                }
            } else if (is_llama) {
                // GGML convention: dst[ne1=M, ne0=N] = src1[M, K] * src0[N, K]^T
                // src0 has shape [N, K], src1 has shape [M, K].
                id<MTLBuffer> src0 = nil;
                id<MTLBuffer> src1 = nil;
                uint64_t nb01 = (uint64_t)K * sizeof(float);
                uint64_t nb11 = (uint64_t)K * sizeof(float);
                if (layout == BELLOWS_LAYOUT_NT) {
                    src0 = bufB;
                    nb01 = (uint64_t)ldb * sizeof(float);
                    src1 = bufA;
                    nb11 = (uint64_t)lda * sizeof(float);
                } else if (layout == BELLOWS_LAYOUT_NN) {
                    src0 = bufBT;
                    nb01 = (uint64_t)K * sizeof(float);
                    src1 = bufA;
                    nb11 = (uint64_t)lda * sizeof(float);
                } else {
                    src0 = bufBT;
                    nb01 = (uint64_t)K * sizeof(float);
                    src1 = bufAT;
                    nb11 = (uint64_t)K * sizeof(float);
                }

                BOOL acc_f32 = (kind == BELLOWS_GEMM_LLAMA_W64_NK32_ACC_F32 ||
                                kind == BELLOWS_GEMM_LLAMA_W64_C7_BK64_ACC_F32);
                BellowsLlamaMulMmArgs largs = {
                    (int32_t)K,
                    (int32_t)N,
                    (int32_t)M,
                    nb01,
                    nb11,
                    (int32_t)(is_llama_c7 ? (swizzle_w > 0 ? swizzle_w : 8) : 0),
                    acc_f32 ? 1 : 0,
                };

                NSString *fn = nil;
                uint32_t nr0 = 64, nr1 = 64;
                size_t shmem = 8192;
                if (is_llama_c7) {
                    // Use bk64m (NR0=128, NR1=64) when N >= 128, else bk64 (64x64)
                    if (N >= 128) {
                        fn = @"llama_mul_mm_f32_f32_bk64m_w64";
                        nr0 = 128;
                        nr1 = 64;
                        shmem = (128 + 64) * 8 * 16; // 24576 bytes
                    } else {
                        fn = @"llama_mul_mm_f32_f32_bk64_w64";
                        nr0 = 64;
                        nr1 = 64;
                        shmem = (64 + 64) * 8 * 16; // 16384 bytes
                    }
                } else {
                    fn = @"llama_mul_mm_f32_f32_nk32_w64";
                    nr0 = 64;
                    nr1 = 64;
                    shmem = 8192;
                }

                id<MTLComputePipelineState> pso = state.pipelines[fn];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBytes:&largs length:sizeof(largs) atIndex:0];
                [enc setBuffer:src0 offset:0 atIndex:1];
                [enc setBuffer:src1 offset:0 atIndex:2];
                [enc setBuffer:bufC offset:0 atIndex:3];
                [enc setThreadgroupMemoryLength:shmem atIndex:0];
                MTLSize tg = MTLSizeMake(256, 1, 1);
                MTLSize grid = MTLSizeMake((M + nr1 - 1) / nr1, (N + nr0 - 1) / nr0, 1);
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                [enc endEncoding];
            }
        };

        // 1. Warmup
        for (uint32_t w = 0; w < warmup_iters; ++w) {
            id<MTLCommandBuffer> cb = [state.queue commandBuffer];
            encode_prep(cb);
            encode_gemm(cb);
            encode_post(cb);
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                out_res->status = -5;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                         "warmup GPU error: %s",
                         cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return;
            }
        }

        // 2. Per-iteration measured GPU timestamps (total = prep + gemm + post)
        for (uint32_t it = 0; it < bench_iters; ++it) {
            id<MTLCommandBuffer> cb = [state.queue commandBuffer];
            encode_prep(cb);
            encode_gemm(cb);
            encode_post(cb);
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                out_res->status = -6;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg),
                         "bench GPU error: %s",
                         cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
                return;
            }
            if (out_iter_gpu_ms) {
                out_iter_gpu_ms[it] = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            }
        }

        // 3. Uninterrupted batched run (amortizes command-buffer dispatch gap)
        uint32_t batch_reps = bench_iters > 0 ? bench_iters : 1;
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        id<MTLCommandBuffer> batch_cb = [state.queue commandBuffer];
        for (uint32_t it = 0; it < batch_reps; ++it) {
            encode_prep(batch_cb);
            encode_gemm(batch_cb);
            encode_post(batch_cb);
        }
        [batch_cb commit];
        [batch_cb waitUntilCompleted];
        CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
        if (batch_cb.status != MTLCommandBufferStatusCompleted) {
            out_res->status = -7;
            snprintf(out_res->error_msg, sizeof(out_res->error_msg), "batched GPU error");
            return;
        }
        out_res->batched_total_gpu_ms_per_iter =
            ((batch_cb.GPUEndTime - batch_cb.GPUStartTime) * 1000.0) / (double)batch_reps;
        out_res->batched_wall_ms_per_iter = ((t1 - t0) * 1000.0) / (double)batch_reps;

        // 4. Separate prep/post-only and gemm-only batched GPU timing when auxiliary work is non-empty
        BOOL has_aux = (kind == BELLOWS_GEMM_MPS_F16_STAGED) ||
                       (kind == BELLOWS_GEMM_MPS_F32_SWAP_T) ||
                       (is_llama && layout != BELLOWS_LAYOUT_NT);
        if (has_aux) {
            id<MTLCommandBuffer> aux_cb = [state.queue commandBuffer];
            for (uint32_t it = 0; it < batch_reps; ++it) {
                encode_prep(aux_cb);
                encode_post(aux_cb);
            }
            [aux_cb commit];
            [aux_cb waitUntilCompleted];
            out_res->prep_gpu_ms_per_iter =
                ((aux_cb.GPUEndTime - aux_cb.GPUStartTime) * 1000.0) / (double)batch_reps;

            id<MTLCommandBuffer> gemm_cb = [state.queue commandBuffer];
            for (uint32_t it = 0; it < batch_reps; ++it) {
                encode_gemm(gemm_cb);
            }
            [gemm_cb commit];
            [gemm_cb waitUntilCompleted];
            out_res->gemm_only_gpu_ms_per_iter =
                ((gemm_cb.GPUEndTime - gemm_cb.GPUStartTime) * 1000.0) / (double)batch_reps;
        } else {
            out_res->prep_gpu_ms_per_iter = 0.0;
            out_res->gemm_only_gpu_ms_per_iter = out_res->batched_total_gpu_ms_per_iter;
        }

        // 5. Read back output C for numerical verification
        if (host_c_out && c_len > 0) {
            if (download_buffer(state.device, state.queue, bufC, host_c_out, c_bytes) != 0) {
                out_res->status = -8;
                snprintf(out_res->error_msg, sizeof(out_res->error_msg), "failed downloading C from VRAM");
                return;
            }
        }

        out_res->iter_count = bench_iters;
        out_res->status = 0;
    }
}

typedef void (*BellowsCompletionFn)(void *userdata);

static MPSMatrixMultiplication *get_or_create_mps_op_batched(
    BellowsMetalState *state,
    BOOL tL,
    BOOL tR,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    NSUInteger batch_size
) {
    NSUInteger bs = batch_size > 0 ? batch_size : 1;
    NSString *key = [NSString stringWithFormat:@"%d_%d_%u_%u_%u_b%lu",
                     tL ? 1 : 0, tR ? 1 : 0, M, N, K, (unsigned long)bs];
    MPSMatrixMultiplication *op = state.mpsOps[key];
    if (op) {
        return op;
    }
    if (state.mpsOps.count >= 512) {
        [state.mpsOps removeAllObjects];
    }
    op = [[MPSMatrixMultiplication alloc] initWithDevice:state.device
                                           transposeLeft:tL
                                          transposeRight:tR
                                              resultRows:M
                                           resultColumns:N
                                         interiorColumns:K
                                                   alpha:1.0
                                                    beta:0.0];
    if (op) {
        if (bs > 1) {
            op.batchSize = bs;
        }
        state.mpsOps[key] = op;
    }
    return op;
}

static MPSMatrixMultiplication *get_or_create_mps_op(
    BellowsMetalState *state,
    BOOL tL,
    BOOL tR,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    return get_or_create_mps_op_batched(state, tL, tR, M, N, K, 1);
}

static MPSMatrixMultiplication *get_or_create_mps_op_origin(
    BellowsMetalState *state,
    BOOL tL,
    BOOL tR,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    NSUInteger lx,
    NSUInteger ly,
    NSUInteger rx,
    NSUInteger ry,
    NSUInteger cx,
    NSUInteger cy
) {
    if (lx == 0 && ly == 0 && rx == 0 && ry == 0 && cx == 0 && cy == 0) {
        return get_or_create_mps_op_batched(state, tL, tR, M, N, K, 1);
    }
    NSString *key = [NSString stringWithFormat:@"%d_%d_%u_%u_%u_o%lu_%lu_%lu_%lu_%lu_%lu",
                     tL ? 1 : 0, tR ? 1 : 0, M, N, K,
                     (unsigned long)lx, (unsigned long)ly,
                     (unsigned long)rx, (unsigned long)ry,
                     (unsigned long)cx, (unsigned long)cy];
    MPSMatrixMultiplication *op = state.mpsOps[key];
    if (op) {
        return op;
    }
    if (state.mpsOps.count >= 512) {
        [state.mpsOps removeAllObjects];
    }
    op = [[MPSMatrixMultiplication alloc] initWithDevice:state.device
                                           transposeLeft:tL
                                          transposeRight:tR
                                              resultRows:M
                                           resultColumns:N
                                         interiorColumns:K
                                                   alpha:1.0
                                                    beta:0.0];
    if (op) {
        op.leftMatrixOrigin = MTLOriginMake(lx, ly, 0);
        op.rightMatrixOrigin = MTLOriginMake(rx, ry, 0);
        op.resultMatrixOrigin = MTLOriginMake(cx, cy, 0);
        state.mpsOps[key] = op;
    }
    return op;
}

static id<MTLBuffer> ensure_scratch_ct(BellowsMetalState *state, size_t bytes) {
    if (state.scratchCT && state.scratchCTBytes >= bytes) {
        return state.scratchCT;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) {
        return nil;
    }
    state.scratchCT = buf;
    state.scratchCTBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_partial(BellowsMetalState *state, size_t bytes) {
    if (state.scratchPartial && state.scratchPartialBytes >= bytes) {
        return state.scratchPartial;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) {
        return nil;
    }
    state.scratchPartial = buf;
    state.scratchPartialBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_attn_d(BellowsMetalState *state, size_t bytes) {
    if (state.scratchAttnD && state.scratchAttnDBytes >= bytes) {
        return state.scratchAttnD;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) {
        return nil;
    }
    state.scratchAttnD = buf;
    state.scratchAttnDBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_bias_partial(BellowsMetalState *state, size_t bytes) {
    if (state.scratchBiasPartial && state.scratchBiasPartialBytes >= bytes) {
        return state.scratchBiasPartial;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) {
        return nil;
    }
    state.scratchBiasPartial = buf;
    state.scratchBiasPartialBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_f16_a(BellowsMetalState *state, size_t bytes) {
    if (state.scratchF16A && state.scratchF16ABytes >= bytes) {
        return state.scratchF16A;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) return nil;
    state.scratchF16A = buf;
    state.scratchF16ABytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_f16_b(BellowsMetalState *state, size_t bytes) {
    if (state.scratchF16B && state.scratchF16BBytes >= bytes) {
        return state.scratchF16B;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) return nil;
    state.scratchF16B = buf;
    state.scratchF16BBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_f16_c(BellowsMetalState *state, size_t bytes) {
    if (state.scratchF16C && state.scratchF16CBytes >= bytes) {
        return state.scratchF16C;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) return nil;
    state.scratchF16C = buf;
    state.scratchF16CBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_ln_partial_dg(BellowsMetalState *state, size_t bytes) {
    if (state.scratchLnPartialDG && state.scratchLnPartialDGBytes >= bytes) {
        return state.scratchLnPartialDG;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) return nil;
    state.scratchLnPartialDG = buf;
    state.scratchLnPartialDGBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_ln_partial_db(BellowsMetalState *state, size_t bytes) {
    if (state.scratchLnPartialDB && state.scratchLnPartialDBBytes >= bytes) {
        return state.scratchLnPartialDB;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) return nil;
    state.scratchLnPartialDB = buf;
    state.scratchLnPartialDBBytes = alloc_bytes;
    return buf;
}

static id<MTLBuffer> ensure_scratch_optim_partial(BellowsMetalState *state, size_t bytes) {
    if (state.scratchOptimPartial && state.scratchOptimPartialBytes >= bytes) {
        return state.scratchOptimPartial;
    }
    size_t alloc_bytes = bytes < 4096 ? 4096 : bytes;
    id<MTLBuffer> buf = alloc_private_or_shared(state.device, alloc_bytes);
    if (!buf) return nil;
    state.scratchOptimPartial = buf;
    state.scratchOptimPartialBytes = alloc_bytes;
    return buf;
}

void *bellows_metal_create_external(
    void *mtl_device_ptr,
    void *mtl_queue_ptr,
    const char *gemm_w64_src,
    const char *t5_ops_w64_src,
    const char *t4_ops_w64_src,
    const char *t6_optim_w64_src,
    BellowsMetalDeviceInfo *out_info,
    char *err_buf,
    size_t err_cap
) {
    if (!mtl_device_ptr || !gemm_w64_src || !t5_ops_w64_src || !t4_ops_w64_src || !t6_optim_w64_src) {
        snprintf(err_buf, err_cap, "null MTLDevice or MSL source");
        return NULL;
    }
    @autoreleasepool {
        id<MTLDevice> device = (__bridge id<MTLDevice>)mtl_device_ptr;
        id<MTLCommandQueue> queue = mtl_queue_ptr
            ? (__bridge id<MTLCommandQueue>)mtl_queue_ptr
            : [device newCommandQueue];
        if (!queue) {
            snprintf(err_buf, err_cap, "failed obtaining MTLCommandQueue");
            return NULL;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_2;
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }

        NSError *err = nil;
        id<MTLLibrary> gemm_lib = [device newLibraryWithSource:[NSString stringWithUTF8String:gemm_w64_src]
                                                       options:opts
                                                         error:&err];
        if (!gemm_lib) {
            snprintf(err_buf, err_cap, "failed compiling gemm_w64.metal: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        err = nil;
        id<MTLLibrary> t5_lib = [device newLibraryWithSource:[NSString stringWithUTF8String:t5_ops_w64_src]
                                                     options:opts
                                                       error:&err];
        if (!t5_lib) {
            snprintf(err_buf, err_cap, "failed compiling t5_ops_w64.metal: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        err = nil;
        id<MTLLibrary> t4_lib = [device newLibraryWithSource:[NSString stringWithUTF8String:t4_ops_w64_src]
                                                     options:opts
                                                       error:&err];
        if (!t4_lib) {
            snprintf(err_buf, err_cap, "failed compiling t4_ops_w64.metal: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        err = nil;
        id<MTLLibrary> t6_lib = [device newLibraryWithSource:[NSString stringWithUTF8String:t6_optim_w64_src]
                                                     options:opts
                                                       error:&err];
        if (!t6_lib) {
            snprintf(err_buf, err_cap, "failed compiling t6_optim_w64.metal: %s",
                     err ? [[err localizedDescription] UTF8String] : "unknown");
            return NULL;
        }

        BellowsMetalState *state = [[BellowsMetalState alloc] init];
        state.device = device;
        state.queue = queue;
        state.pipelines = [NSMutableDictionary dictionary];
        state.mpsOps = [NSMutableDictionary dictionary];

        NSArray<NSString *> *gemm_fns = @[
            @"gemm_w64_f32_128x128_nn",
            @"gemm_w64_f32_128x128_nt",
            @"gemm_w64_f32_128x128_tn",
            @"gemm_w64_f32_128x64_nn",
            @"gemm_w64_f32_128x64_nt",
            @"gemm_w64_f32_128x64_tn",
            @"gemm_w64_f32_64x64_nn",
            @"gemm_w64_f32_64x64_nt",
            @"gemm_w64_f32_64x64_tn",
            @"gemm_splitk_reduce_f32",
            @"transpose_f32_2d",
        ];
        for (NSString *fn_name in gemm_fns) {
            id<MTLComputePipelineState> pso = compile_fn(device, gemm_lib, fn_name, err_buf, err_cap);
            if (!pso) return NULL;
            state.pipelines[fn_name] = pso;
            state.threadExecutionWidth = (uint32_t)pso.threadExecutionWidth;
        }

        NSArray<NSString *> *t5_fns = @[
            @"causal_attn_fwd_d16_w64_f32",
            @"causal_attn_fwd_d32_w64_f32",
            @"causal_attn_fwd_d64_w64_f32",
            @"causal_attn_bwd_prep_d16_w64_f32",
            @"causal_attn_bwd_prep_d32_w64_f32",
            @"causal_attn_bwd_prep_d64_w64_f32",
            @"causal_attn_bwd_dkv_d16_w64_f32",
            @"causal_attn_bwd_dkv_d32_w64_f32",
            @"causal_attn_bwd_dkv_d64_w64_f32",
            @"causal_attn_bwd_dq_d16_w64_f32",
            @"causal_attn_bwd_dq_d32_w64_f32",
            @"causal_attn_bwd_dq_d64_w64_f32",
            @"bias_grad_partial_f4_w64_f32",
            @"bias_grad_finalize_f4_w64_f32",
            @"bias_grad_partial_w64_f32",
            @"bias_grad_finalize_w64_f32",
            @"embedding_bwd_i32_f4_w64_f32",
            @"embedding_bwd_i64_f4_w64_f32",
            @"embedding_bwd_i32_w64_f32",
            @"embedding_bwd_i64_w64_f32",
        ];
        for (NSString *fn_name in t5_fns) {
            id<MTLComputePipelineState> pso = compile_fn(device, t5_lib, fn_name, err_buf, err_cap);
            if (!pso) return NULL;
            state.pipelines[fn_name] = pso;
        }

        NSArray<NSString *> *t4_fns = @[
            @"t4_cast_f32_to_f16_w64",
            @"t4_cast_f16_to_f32_w64",
            @"t4_cast_transpose_f32_to_f16_w64",
            @"t4_transpose_f16_to_f32_w64",
            @"t4_splitk_reduce_f16_to_f32_w64",
            @"t4_splitk_reduce_transpose_f16_to_f32_w64",
            @"t4_add_bias_f16_inplace_w64",
            @"t4_cast_bias_f16_to_f32_w64",
            @"t4_pack_qkv_weights_t_w64",
            @"t4_split_qkv_bias_f16_w64",
            @"t4_concat_dqkv_f16_w64",
            @"t4_bias_grad_partial_f16_f4_w64",
            @"t4_bias_grad_partial_f16_w64",
            @"t4_causal_attn_fwd_d16_w64_f16",
            @"t4_causal_attn_fwd_d32_w64_f16",
            @"t4_causal_attn_fwd_d64_w64_f16",
            @"t4_causal_attn_bwd_prep_d16_w64_f16",
            @"t4_causal_attn_bwd_prep_d32_w64_f16",
            @"t4_causal_attn_bwd_prep_d64_w64_f16",
            @"t4_causal_attn_bwd_dkv_d16_w64_f16",
            @"t4_causal_attn_bwd_dkv_d32_w64_f16",
            @"t4_causal_attn_bwd_dkv_d64_w64_f16",
            @"t4_causal_attn_bwd_dq_d16_w64_f16",
            @"t4_causal_attn_bwd_dq_d32_w64_f16",
            @"t4_causal_attn_bwd_dq_d64_w64_f16",
            @"t4_ln_fwd_f32_f4_w64",
            @"t4_ln_fwd_f32_w64",
            @"t4_ln_fwd_f16_f4_w64",
            @"t4_ln_fwd_f16_w64",
            @"t4_ln_bwd_dx_f32_f4_w64",
            @"t4_ln_bwd_dx_f32_w64",
            @"t4_ln_bwd_dx_f16_f4_w64",
            @"t4_ln_bwd_dx_f16_w64",
            @"t4_ln_bwd_gb_part_f32_f4_w64",
            @"t4_ln_bwd_gb_part_f32_w64",
            @"t4_ln_bwd_gb_part_f16_f4_w64",
            @"t4_ln_bwd_gb_part_f16_w64",
            @"t4_ln_bwd_gb_fin_f4_w64",
            @"t4_ln_bwd_gb_fin_w64",
            @"t4_gelu_fwd_f32_w64",
            @"t4_gelu_fwd_f16_w64",
            @"t4_gelu_bwd_f32_w64",
            @"t4_gelu_bwd_f16_w64",
        ];
        for (NSString *fn_name in t4_fns) {
            id<MTLComputePipelineState> pso = compile_fn(device, t4_lib, fn_name, err_buf, err_cap);
            if (!pso) return NULL;
            state.pipelines[fn_name] = pso;
        }

        NSArray<NSString *> *t6_fns = @[
            @"t6_sq_norm_partial_f32_w64",
            @"t6_sq_norm_finalize_f32_w64",
            @"t6_adamw_step_f32_w64",
            @"t6_grad_accum_add_f32_w64",
        ];
        for (NSString *fn_name in t6_fns) {
            id<MTLComputePipelineState> pso = compile_fn(device, t6_lib, fn_name, err_buf, err_cap);
            if (!pso) return NULL;
            state.pipelines[fn_name] = pso;
        }

        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            out_info->registry_id = device.registryID;
            out_info->thread_execution_width = state.threadExecutionWidth;
            out_info->has_unified_memory = device.hasUnifiedMemory ? 1 : 0;
            out_info->supports_mps = MPSSupportsMTLDevice(device) ? 1 : 0;
            out_info->max_buffer_length = device.maxBufferLength;
            out_info->recommended_max_working_set = device.recommendedMaxWorkingSetSize;
            snprintf(out_info->name, sizeof(out_info->name), "%s", [device.name UTF8String]);
            snprintf(out_info->arch_name, sizeof(out_info->arch_name), "%s",
                     [device.architecture.name UTF8String]);
        }

        return (__bridge_retained void *)state;
    }
}

int32_t bellows_metal_audit_pipeline(
    void *ctx_ptr,
    const char *fn_name,
    uint32_t *out_th_max,
    uint32_t *out_th_width
) {
    if (!ctx_ptr || !fn_name) {
        return -1;
    }
    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        NSString *key = [NSString stringWithUTF8String:fn_name];
        id<MTLComputePipelineState> pso = state.pipelines[key];
        if (!pso) {
            return 1;
        }
        if (out_th_max) {
            *out_th_max = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        }
        if (out_th_width) {
            *out_th_width = (uint32_t)pso.threadExecutionWidth;
        }
        return 0;
    }
}

static int32_t validate_and_encode_raw_gemm(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    int32_t kind_raw,
    int32_t layout_raw,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t lda,
    uint32_t ldb,
    uint32_t ldc,
    uint32_t split_k,
    uint32_t swizzle_w,
    void *buf_a_ptr,
    uint64_t a_offset,
    void *buf_b_ptr,
    uint64_t b_offset,
    void *buf_c_ptr,
    uint64_t c_offset,
    char *err_buf,
    size_t err_cap
) {
    if (!buf_a_ptr || !buf_b_ptr || !buf_c_ptr) {
        snprintf(err_buf, err_cap, "null MTLBuffer pointer");
        return -1;
    }
    if (M == 0 || N == 0 || K == 0) {
        snprintf(err_buf, err_cap, "GEMM dimensions must be > 0 (M=%u, N=%u, K=%u)", M, N, K);
        return 1;
    }
    if (split_k == 0) split_k = 1;

    BellowsGemmKind kind = (BellowsGemmKind)kind_raw;
    BellowsGemmLayout layout = (BellowsGemmLayout)layout_raw;

    BOOL is_mps = (kind == BELLOWS_GEMM_MPS_F32 || kind == BELLOWS_GEMM_MPS_F32_SWAP_T);
    BOOL is_w64_f32 = (kind == BELLOWS_GEMM_W64_F32_128x128 ||
                       kind == BELLOWS_GEMM_W64_F32_128x64 ||
                       kind == BELLOWS_GEMM_W64_F32_64x64);
    if (!is_mps && !is_w64_f32) {
        snprintf(err_buf, err_cap, "unsupported non-strict-FP32 GemmKind=%d in raw exec", kind_raw);
        return 2;
    }
    if (layout != BELLOWS_LAYOUT_NN && layout != BELLOWS_LAYOUT_NT && layout != BELLOWS_LAYOUT_TN) {
        snprintf(err_buf, err_cap, "invalid layout=%d", layout_raw);
        return 2;
    }

    uint32_t min_lda = (layout == BELLOWS_LAYOUT_TN) ? M : K;
    uint32_t min_ldb = (layout == BELLOWS_LAYOUT_NT) ? K : N;
    if (lda < min_lda || ldb < min_ldb || ldc < N) {
        snprintf(err_buf, err_cap,
                 "invalid strides: lda=%u (min %u), ldb=%u (min %u), ldc=%u (min %u)",
                 lda, min_lda, ldb, min_ldb, ldc, N);
        return 3;
    }
    if ((a_offset & 3) != 0 || (b_offset & 3) != 0 || (c_offset & 3) != 0) {
        snprintf(err_buf, err_cap,
                 "buffer offsets must be 4-byte aligned (a=%llu, b=%llu, c=%llu)",
                 (unsigned long long)a_offset,
                 (unsigned long long)b_offset,
                 (unsigned long long)c_offset);
        return 4;
    }
    if (is_w64_f32 && (((a_offset & 15) != 0) || ((b_offset & 15) != 0) || ((c_offset & 15) != 0))) {
        snprintf(err_buf, err_cap,
                 "w64_f32 requires 16-byte aligned offsets (a=%llu, b=%llu, c=%llu)",
                 (unsigned long long)a_offset,
                 (unsigned long long)b_offset,
                 (unsigned long long)c_offset);
        return 4;
    }

    id<MTLBuffer> bufA = (__bridge id<MTLBuffer>)buf_a_ptr;
    id<MTLBuffer> bufB = (__bridge id<MTLBuffer>)buf_b_ptr;
    id<MTLBuffer> bufC = (__bridge id<MTLBuffer>)buf_c_ptr;

    uint64_t dev_id = state.device.registryID;
    if (bufA.device.registryID != dev_id ||
        bufB.device.registryID != dev_id ||
        bufC.device.registryID != dev_id) {
        snprintf(err_buf, err_cap, "MTLBuffer device mismatch");
        return 5;
    }

    uint64_t a_rows = (layout == BELLOWS_LAYOUT_TN) ? (uint64_t)K : (uint64_t)M;
    uint64_t b_rows = (layout == BELLOWS_LAYOUT_NT) ? (uint64_t)N : (uint64_t)K;
    uint64_t a_elems = 0, b_elems = 0, c_elems = 0;
    uint64_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
    if (!checked_mul_u64(a_rows, (uint64_t)lda, &a_elems) ||
        !checked_mul_u64(a_elems, sizeof(float), &a_bytes) ||
        !checked_mul_u64(b_rows, (uint64_t)ldb, &b_elems) ||
        !checked_mul_u64(b_elems, sizeof(float), &b_bytes) ||
        !checked_mul_u64((uint64_t)M, (uint64_t)ldc, &c_elems) ||
        !checked_mul_u64(c_elems, sizeof(float), &c_bytes)) {
        snprintf(err_buf, err_cap, "GEMM byte size overflow");
        return 6;
    }

    if (a_offset > (uint64_t)bufA.length || a_bytes > (uint64_t)bufA.length - a_offset ||
        b_offset > (uint64_t)bufB.length || b_bytes > (uint64_t)bufB.length - b_offset ||
        c_offset > (uint64_t)bufC.length || c_bytes > (uint64_t)bufC.length - c_offset) {
        snprintf(err_buf, err_cap,
                 "MTLBuffer bounds exceeded (A %llu+%llu>%llu, B %llu+%llu>%llu, C %llu+%llu>%llu)",
                 (unsigned long long)a_offset, (unsigned long long)a_bytes, (unsigned long long)bufA.length,
                 (unsigned long long)b_offset, (unsigned long long)b_bytes, (unsigned long long)bufB.length,
                 (unsigned long long)c_offset, (unsigned long long)c_bytes, (unsigned long long)bufC.length);
        return 6;
    }

    if (is_mps && !MPSSupportsMTLDevice(state.device)) {
        snprintf(err_buf, err_cap, "MPS not supported on Metal device");
        return 7;
    }

    if (kind == BELLOWS_GEMM_MPS_F32) {
        BOOL tL = (layout == BELLOWS_LAYOUT_TN);
        BOOL tR = (layout == BELLOWS_LAYOUT_NT);
        NSUInteger aRows = tL ? K : M;
        NSUInteger aCols = tL ? M : K;
        NSUInteger bRows = tR ? N : K;
        NSUInteger bCols = tR ? K : N;
        MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:aRows
                                                                        columns:aCols
                                                                       rowBytes:(NSUInteger)lda * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:bRows
                                                                        columns:bCols
                                                                       rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                        columns:N
                                                                       rowBytes:(NSUInteger)ldc * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrix *mpsA = [[MPSMatrix alloc] initWithBuffer:bufA offset:(NSUInteger)a_offset descriptor:dA];
        MPSMatrix *mpsB = [[MPSMatrix alloc] initWithBuffer:bufB offset:(NSUInteger)b_offset descriptor:dB];
        MPSMatrix *mpsC = [[MPSMatrix alloc] initWithBuffer:bufC offset:(NSUInteger)c_offset descriptor:dC];
        MPSMatrixMultiplication *mpsOp = get_or_create_mps_op(state, tL, tR, M, N, K);
        if (!mpsA || !mpsB || !mpsC || !mpsOp) {
            snprintf(err_buf, err_cap, "failed creating MPSMatrix / MPSMatrixMultiplication");
            return -2;
        }
        [mpsOp encodeToCommandBuffer:cb leftMatrix:mpsA rightMatrix:mpsB resultMatrix:mpsC];
    } else if (kind == BELLOWS_GEMM_MPS_F32_SWAP_T) {
        BOOL tL = (layout == BELLOWS_LAYOUT_NN || layout == BELLOWS_LAYOUT_TN);
        BOOL tR = (layout == BELLOWS_LAYOUT_NN || layout == BELLOWS_LAYOUT_NT);
        NSUInteger bRows = (layout == BELLOWS_LAYOUT_NT) ? N : K;
        NSUInteger bCols = (layout == BELLOWS_LAYOUT_NT) ? K : N;
        NSUInteger aRows = (layout == BELLOWS_LAYOUT_TN) ? K : M;
        NSUInteger aCols = (layout == BELLOWS_LAYOUT_TN) ? M : K;
        id<MTLBuffer> bufCT = ensure_scratch_ct(state, (size_t)N * (size_t)M * sizeof(float));
        if (!bufCT) {
            snprintf(err_buf, err_cap, "failed allocating scratchCT buffer");
            return -3;
        }
        MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:bRows
                                                                        columns:bCols
                                                                       rowBytes:(NSUInteger)ldb * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:aRows
                                                                        columns:aCols
                                                                       rowBytes:(NSUInteger)lda * sizeof(float)
                                                                       dataType:MPSDataTypeFloat32];
        MPSMatrixDescriptor *dCT = [MPSMatrixDescriptor matrixDescriptorWithRows:N
                                                                         columns:M
                                                                        rowBytes:(NSUInteger)M * sizeof(float)
                                                                        dataType:MPSDataTypeFloat32];
        MPSMatrix *mpsA = [[MPSMatrix alloc] initWithBuffer:bufB offset:(NSUInteger)b_offset descriptor:dB];
        MPSMatrix *mpsB = [[MPSMatrix alloc] initWithBuffer:bufA offset:(NSUInteger)a_offset descriptor:dA];
        MPSMatrix *mpsC = [[MPSMatrix alloc] initWithBuffer:bufCT offset:0 descriptor:dCT];
        MPSMatrixMultiplication *mpsOp = get_or_create_mps_op(state, tL, tR, N, M, K);
        if (!mpsA || !mpsB || !mpsC || !mpsOp) {
            snprintf(err_buf, err_cap, "failed creating swapped MPSMatrix / MPSMatrixMultiplication");
            return -2;
        }
        [mpsOp encodeToCommandBuffer:cb leftMatrix:mpsA rightMatrix:mpsB resultMatrix:mpsC];
        encode_transpose_offset(state, cb, bufCT, 0, bufC, (NSUInteger)c_offset, N, M, M, ldc);
    } else if (is_w64_f32) {
        id<MTLBuffer> bufPartial = nil;
        if (split_k > 1) {
            uint64_t mn = (uint64_t)M * (uint64_t)N;
            if (mn == 0 || (uint64_t)split_k > (UINT64_MAX / sizeof(float)) / mn) {
                snprintf(err_buf, err_cap, "split-K partial buffer size overflow");
                return 6;
            }
            size_t p_bytes = (size_t)(mn * (uint64_t)split_k * sizeof(float));
            bufPartial = ensure_scratch_partial(state, p_bytes);
            if (!bufPartial) {
                snprintf(err_buf, err_cap, "failed allocating scratchPartial buffer");
                return -3;
            }
        }
        uint32_t BM = (kind == BELLOWS_GEMM_W64_F32_64x64) ? 64 : 128;
        uint32_t BN = (kind == BELLOWS_GEMM_W64_F32_128x64 || kind == BELLOWS_GEMM_W64_F32_64x64) ? 64 : 128;
        uint32_t BK = 16;
        uint32_t k_per = (K + split_k - 1) / split_k;
        uint32_t k_slice = ((k_per + BK - 1) / BK) * BK;
        if (split_k == 1) k_slice = K;

        NSString *fn = w64_fn_name(kind, layout);
        id<MTLComputePipelineState> pso = state.pipelines[fn];
        MetalGemmParams gp = { M, N, K, lda, ldb, ldc, split_k, k_slice, swizzle_w };
        id<MTLBuffer> dstBuf = (split_k > 1) ? bufPartial : bufC;
        NSUInteger dstOffset = (split_k > 1) ? 0 : (NSUInteger)c_offset;

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&gp length:sizeof(gp) atIndex:0];
        [enc setBuffer:bufA offset:(NSUInteger)a_offset atIndex:1];
        [enc setBuffer:bufB offset:(NSUInteger)b_offset atIndex:2];
        [enc setBuffer:dstBuf offset:dstOffset atIndex:3];
        MTLSize tg = MTLSizeMake(256, 1, 1);
        MTLSize grid = MTLSizeMake((N + BN - 1) / BN, (M + BM - 1) / BM, split_k);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];

        if (split_k > 1) {
            id<MTLComputeCommandEncoder> renc = [cb computeCommandEncoder];
            id<MTLComputePipelineState> rpso = state.pipelines[@"gemm_splitk_reduce_f32"];
            MetalSplitKReduceParams rp = { M, N, ldc, split_k };
            [renc setComputePipelineState:rpso];
            [renc setBytes:&rp length:sizeof(rp) atIndex:0];
            [renc setBuffer:bufPartial offset:0 atIndex:1];
            [renc setBuffer:bufC offset:(NSUInteger)c_offset atIndex:2];
            uint64_t total = (uint64_t)M * (uint64_t)N;
            MTLSize rtg = MTLSizeMake(256, 1, 1);
            MTLSize rgrid = MTLSizeMake((NSUInteger)((total + 255) / 256), 1, 1);
            [renc dispatchThreadgroups:rgrid threadsPerThreadgroup:rtg];
            [renc endEncoding];
        }
    }

    return 0;
}

static int32_t commit_and_track_cb(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    BellowsMetalTracePreCommit *tinfo,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    const char *op_label,
    char *err_buf,
    size_t err_cap
) {
    BellowsTracePreCommitFn pre_fn = NULL;
    BellowsTracePostCommitFn trace_post_fn = NULL;
    BellowsTraceCompleteFn trace_complete_fn = NULL;
    int trace_on = snapshot_trace_hooks(&pre_fn, &trace_post_fn, &trace_complete_fn);
    uint64_t trace_seq = 0;
    if (trace_on) {
        tinfo->cpu_pre_commit_s = bellows_metal_now_secs();
        trace_seq = pre_fn(tinfo);
    }

    if (wait_until_completed == 0) {
        BellowsCompletionFn cb_fn = on_complete;
        void *cb_ctx = on_complete_ctx;
        __weak BellowsMetalState *weak_state = state;
        int t_on = trace_on;
        uint64_t t_seq = trace_seq;
        BellowsTraceCompleteFn t_comp = trace_complete_fn;
        const char *label = op_label;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull completed) {
            if (t_on && t_comp) {
                t_comp(
                    t_seq,
                    completed.kernelStartTime,
                    completed.kernelEndTime,
                    completed.GPUStartTime,
                    completed.GPUEndTime,
                    (uint64_t)completed.status
                );
            }
            if (completed.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "bellows-metal: async %s command buffer error: %s\n",
                        label,
                        completed.error ? [[completed.error localizedDescription] UTF8String] : "unknown");
                BellowsMetalState *err_state = weak_state;
                if (err_state) {
                    @synchronized(err_state) {
                        err_state.asyncErrorCount += 1;
                    }
                }
            }
            BellowsMetalState *strong_state = weak_state;
            if (strong_state) {
                @synchronized(strong_state) {
                    if (strong_state.lastSubmittedCb == completed) {
                        strong_state.lastSubmittedCb = nil;
                    }
                }
            }
            if (cb_fn != NULL) {
                cb_fn(cb_ctx);
            }
        }];
        @synchronized(state) {
            state.lastSubmittedCb = cb;
        }
    }

    [cb commit];
    if (trace_on && trace_post_fn) {
        trace_post_fn(trace_seq, bellows_metal_now_secs());
    }

    if (wait_until_completed != 0) {
        [cb waitUntilCompleted];
        if (trace_on && trace_complete_fn) {
            trace_complete_fn(
                trace_seq,
                cb.kernelStartTime,
                cb.kernelEndTime,
                cb.GPUStartTime,
                cb.GPUEndTime,
                (uint64_t)cb.status
            );
        }
        @synchronized(state) {
            state.lastSubmittedCb = nil;
        }
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(err_buf, err_cap, "raw Metal %s GPU error: %s",
                     op_label,
                     cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
            return -5;
        }
    }

    return 0;
}

int32_t bellows_metal_exec_gemm_raw(
    void *ctx_ptr,
    int32_t kind_raw,
    int32_t layout_raw,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t lda,
    uint32_t ldb,
    uint32_t ldc,
    uint32_t split_k,
    uint32_t swizzle_w,
    void *buf_a_ptr,
    uint64_t a_offset,
    void *buf_b_ptr,
    uint64_t b_offset,
    void *buf_c_ptr,
    uint64_t c_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr) {
        snprintf(err_buf, err_cap, "null metal context");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete callback cannot be combined with wait_until_completed");
        return 1;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }
        int32_t rc = validate_and_encode_raw_gemm(
            state, cb, kind_raw, layout_raw, M, N, K, lda, ldb, ldc, split_k, swizzle_w,
            buf_a_ptr, a_offset, buf_b_ptr, b_offset, buf_c_ptr, c_offset, err_buf, err_cap
        );
        if (rc != 0) {
            return rc;
        }

        BellowsMetalTracePreCommit tinfo = {
            0, kind_raw, layout_raw, M, N, K, split_k,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "GEMM", err_buf, err_cap
        );
    }
}

typedef struct {
    int32_t kind_raw;
    int32_t layout_raw;
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t split_k;
    uint32_t swizzle_w;
    void *buf_a_ptr;
    uint64_t a_offset;
    void *buf_b_ptr;
    uint64_t b_offset;
    void *buf_c_ptr;
    uint64_t c_offset;
} BellowsRawGemmOp;

int32_t bellows_metal_exec_gemm_pair_raw(
    void *ctx_ptr,
    const BellowsRawGemmOp *op1,
    const BellowsRawGemmOp *op2,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !op1 || !op2) {
        snprintf(err_buf, err_cap, "null context or GEMM op");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete callback cannot be combined with wait_until_completed");
        return 1;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }
        int32_t rc1 = validate_and_encode_raw_gemm(
            state, cb, op1->kind_raw, op1->layout_raw, op1->M, op1->N, op1->K,
            op1->lda, op1->ldb, op1->ldc, op1->split_k, op1->swizzle_w,
            op1->buf_a_ptr, op1->a_offset, op1->buf_b_ptr, op1->b_offset,
            op1->buf_c_ptr, op1->c_offset, err_buf, err_cap
        );
        if (rc1 != 0) {
            return rc1;
        }
        int32_t rc2 = validate_and_encode_raw_gemm(
            state, cb, op2->kind_raw, op2->layout_raw, op2->M, op2->N, op2->K,
            op2->lda, op2->ldb, op2->ldc, op2->split_k, op2->swizzle_w,
            op2->buf_a_ptr, op2->a_offset, op2->buf_b_ptr, op2->b_offset,
            op2->buf_c_ptr, op2->c_offset, err_buf, err_cap
        );
        if (rc2 != 0) {
            return rc2;
        }

        BellowsMetalTracePreCommit tinfo = {
            1,
            op1->kind_raw, op1->layout_raw, op1->M, op1->N, op1->K, op1->split_k,
            op2->kind_raw, op2->layout_raw, op2->M, op2->N, op2->K, op2->split_k,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "GEMM pair", err_buf, err_cap
        );
    }
}

static int32_t validate_and_encode_bias_grad(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    uint32_t M,
    uint32_t N,
    void *buf_g_ptr,
    uint64_t g_offset,
    void *buf_db_ptr,
    uint64_t db_offset,
    uint32_t *out_split_m,
    char *err_buf,
    size_t err_cap
) {
    if (!buf_g_ptr || !buf_db_ptr) {
        snprintf(err_buf, err_cap, "null MTLBuffer pointer for bias grad");
        return -1;
    }
    if (M == 0 || N == 0) {
        snprintf(err_buf, err_cap, "bias grad dimensions must be > 0 (M=%u, N=%u)", M, N);
        return 1;
    }
    if ((g_offset & 3) != 0 || (db_offset & 3) != 0) {
        snprintf(err_buf, err_cap, "bias grad buffer offsets must be 4-byte aligned");
        return 4;
    }

    id<MTLBuffer> bufG = (__bridge id<MTLBuffer>)buf_g_ptr;
    id<MTLBuffer> bufDb = (__bridge id<MTLBuffer>)buf_db_ptr;
    uint64_t dev_id = state.device.registryID;
    if (bufG.device.registryID != dev_id || bufDb.device.registryID != dev_id) {
        snprintf(err_buf, err_cap, "bias grad MTLBuffer device mismatch");
        return 5;
    }

    uint64_t g_elems = 0, g_bytes = 0, db_bytes = 0;
    if (!checked_mul_u64((uint64_t)M, (uint64_t)N, &g_elems) ||
        !checked_mul_u64(g_elems, sizeof(float), &g_bytes) ||
        !checked_mul_u64((uint64_t)N, sizeof(float), &db_bytes)) {
        snprintf(err_buf, err_cap, "bias grad byte size overflow");
        return 6;
    }
    if (g_offset > (uint64_t)bufG.length || g_bytes > (uint64_t)bufG.length - g_offset ||
        db_offset > (uint64_t)bufDb.length || db_bytes > (uint64_t)bufDb.length - db_offset) {
        snprintf(err_buf, err_cap, "bias grad MTLBuffer bounds exceeded");
        return 6;
    }

    BOOL use_f4 = ((N & 3) == 0) && ((g_offset & 15) == 0) && ((db_offset & 15) == 0);
    uint32_t n_tiles = use_f4 ? (((N >> 2) + 63) / 64) : ((N + 63) / 64);
    uint32_t split_m = 1;
    if (M >= 128) {
        uint32_t target = (256 + n_tiles - 1) / n_tiles;
        uint32_t max_by_m = M / 32;
        if (max_by_m < 1) max_by_m = 1;
        split_m = target;
        if (split_m > 64) split_m = 64;
        if (split_m > max_by_m) split_m = max_by_m;
        if (split_m < 1) split_m = 1;
    }
    if (out_split_m) {
        *out_split_m = split_m;
    }

    NSString *part_name = use_f4 ? @"bias_grad_partial_f4_w64_f32" : @"bias_grad_partial_w64_f32";
    NSString *fin_name = use_f4 ? @"bias_grad_finalize_f4_w64_f32" : @"bias_grad_finalize_w64_f32";
    id<MTLComputePipelineState> pso_part = state.pipelines[part_name];
    MetalBiasGradParams bp = { M, N, split_m };

    if (split_m == 1) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_part];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:bufG offset:(NSUInteger)g_offset atIndex:1];
        [enc setBuffer:bufDb offset:(NSUInteger)db_offset atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];
    } else {
        size_t partial_bytes = (size_t)split_m * (size_t)N * sizeof(float);
        id<MTLBuffer> bufPart = ensure_scratch_bias_partial(state, partial_bytes);
        if (!bufPart) {
            snprintf(err_buf, err_cap, "failed allocating scratchBiasPartial buffer");
            return -3;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_part];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:bufG offset:(NSUInteger)g_offset atIndex:1];
        [enc setBuffer:bufPart offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, split_m, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];

        id<MTLComputePipelineState> pso_fin = state.pipelines[fin_name];
        id<MTLComputeCommandEncoder> fenc = [cb computeCommandEncoder];
        [fenc setComputePipelineState:pso_fin];
        [fenc setBytes:&bp length:sizeof(bp) atIndex:0];
        [fenc setBuffer:bufPart offset:0 atIndex:1];
        [fenc setBuffer:bufDb offset:(NSUInteger)db_offset atIndex:2];
        [fenc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [fenc endEncoding];
    }
    return 0;
}

int32_t bellows_metal_exec_gemm_pair_with_bias_raw(
    void *ctx_ptr,
    const BellowsRawGemmOp *op1,
    const BellowsRawGemmOp *op2,
    uint32_t bias_m,
    uint32_t bias_n,
    void *buf_g_ptr,
    uint64_t g_offset,
    void *buf_db_ptr,
    uint64_t db_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !op1 || !op2) {
        snprintf(err_buf, err_cap, "null context or GEMM op");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete callback cannot be combined with wait_until_completed");
        return 1;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }
        int32_t rc1 = validate_and_encode_raw_gemm(
            state, cb, op1->kind_raw, op1->layout_raw, op1->M, op1->N, op1->K,
            op1->lda, op1->ldb, op1->ldc, op1->split_k, op1->swizzle_w,
            op1->buf_a_ptr, op1->a_offset, op1->buf_b_ptr, op1->b_offset,
            op1->buf_c_ptr, op1->c_offset, err_buf, err_cap
        );
        if (rc1 != 0) return rc1;

        int32_t rc2 = validate_and_encode_raw_gemm(
            state, cb, op2->kind_raw, op2->layout_raw, op2->M, op2->N, op2->K,
            op2->lda, op2->ldb, op2->ldc, op2->split_k, op2->swizzle_w,
            op2->buf_a_ptr, op2->a_offset, op2->buf_b_ptr, op2->b_offset,
            op2->buf_c_ptr, op2->c_offset, err_buf, err_cap
        );
        if (rc2 != 0) return rc2;

        uint32_t split_m = 1;
        int32_t rc3 = validate_and_encode_bias_grad(
            state, cb, bias_m, bias_n, buf_g_ptr, g_offset, buf_db_ptr, db_offset,
            &split_m, err_buf, err_cap
        );
        if (rc3 != 0) return rc3;

        BellowsMetalTracePreCommit tinfo = {
            2,
            op1->kind_raw, op1->layout_raw, op1->M, op1->N, op1->K, op1->split_k,
            op2->kind_raw, op2->layout_raw, op2->M, op2->N, op2->K, op2->split_k,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "GEMM pair+bias", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_bias_grad_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t N,
    void *buf_g_ptr,
    uint64_t g_offset,
    void *buf_db_ptr,
    uint64_t db_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr) {
        snprintf(err_buf, err_cap, "null metal context");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete callback cannot be combined with wait_until_completed");
        return 1;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }
        uint32_t split_m = 1;
        int32_t rc = validate_and_encode_bias_grad(
            state, cb, M, N, buf_g_ptr, g_offset, buf_db_ptr, db_offset,
            &split_m, err_buf, err_cap
        );
        if (rc != 0) return rc;

        BellowsMetalTracePreCommit tinfo = {
            5, 0, 0, M, N, split_m, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "bias_grad", err_buf, err_cap
        );
    }
}

static NSString *attn_fn_name(const char *prefix, uint32_t dh) {
    if (dh == 16) return [NSString stringWithFormat:@"%s_d16_w64_f32", prefix];
    if (dh == 32) return [NSString stringWithFormat:@"%s_d32_w64_f32", prefix];
    if (dh == 64) return [NSString stringWithFormat:@"%s_d64_w64_f32", prefix];
    return nil;
}

int32_t bellows_metal_exec_causal_attn_fwd_raw(
    void *ctx_ptr,
    uint32_t B,
    uint32_t T,
    uint32_t H,
    uint32_t DH,
    float scale,
    void *buf_q_ptr,
    uint64_t q_offset,
    void *buf_k_ptr,
    uint64_t k_offset,
    void *buf_v_ptr,
    uint64_t v_offset,
    void *buf_o_ptr,
    uint64_t o_offset,
    void *buf_lse_ptr,
    uint64_t lse_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_q_ptr || !buf_k_ptr || !buf_v_ptr || !buf_o_ptr || !buf_lse_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for causal attn fwd");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete callback cannot be combined with wait_until_completed");
        return 1;
    }
    if (B == 0 || T == 0 || H == 0 || (DH != 16 && DH != 32 && DH != 64) ||
        H > (UINT32_MAX / DH) || T > (UINT32_MAX - 63)) {
        snprintf(err_buf, err_cap, "invalid causal attn fwd dims (B=%u T=%u H=%u DH=%u)", B, T, H, DH);
        return 1;
    }
    if ((q_offset & 15) != 0 || (k_offset & 15) != 0 || (v_offset & 15) != 0 ||
        (o_offset & 15) != 0 || (lse_offset & 3) != 0) {
        snprintf(err_buf, err_cap, "causal attn fwd requires 16B aligned Q/K/V/O and 4B aligned LSE");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufQ = (__bridge id<MTLBuffer>)buf_q_ptr;
        id<MTLBuffer> bufK = (__bridge id<MTLBuffer>)buf_k_ptr;
        id<MTLBuffer> bufV = (__bridge id<MTLBuffer>)buf_v_ptr;
        id<MTLBuffer> bufO = (__bridge id<MTLBuffer>)buf_o_ptr;
        id<MTLBuffer> bufLSE = (__bridge id<MTLBuffer>)buf_lse_ptr;

        uint64_t dev_id = state.device.registryID;
        if (bufQ.device.registryID != dev_id || bufK.device.registryID != dev_id ||
            bufV.device.registryID != dev_id || bufO.device.registryID != dev_id ||
            bufLSE.device.registryID != dev_id) {
            snprintf(err_buf, err_cap, "causal attn fwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t bt = 0, bth = 0, qkvo_elems = 0, qkvo_bytes = 0, lse_bytes = 0;
        if (!checked_mul_u64((uint64_t)B, (uint64_t)T, &bt) ||
            !checked_mul_u64(bt, (uint64_t)H, &bth) ||
            !checked_mul_u64(bth, (uint64_t)DH, &qkvo_elems) ||
            !checked_mul_u64(qkvo_elems, sizeof(float), &qkvo_bytes) ||
            !checked_mul_u64(bth, sizeof(float), &lse_bytes)) {
            snprintf(err_buf, err_cap, "causal attn fwd byte size overflow");
            return 6;
        }
        if (q_offset > (uint64_t)bufQ.length || qkvo_bytes > (uint64_t)bufQ.length - q_offset ||
            k_offset > (uint64_t)bufK.length || qkvo_bytes > (uint64_t)bufK.length - k_offset ||
            v_offset > (uint64_t)bufV.length || qkvo_bytes > (uint64_t)bufV.length - v_offset ||
            o_offset > (uint64_t)bufO.length || qkvo_bytes > (uint64_t)bufO.length - o_offset ||
            lse_offset > (uint64_t)bufLSE.length || lse_bytes > (uint64_t)bufLSE.length - lse_offset) {
            snprintf(err_buf, err_cap, "causal attn fwd MTLBuffer bounds exceeded");
            return 6;
        }

        NSString *fn = attn_fn_name("causal_attn_fwd", DH);
        id<MTLComputePipelineState> pso = state.pipelines[fn];
        if (!pso) {
            snprintf(err_buf, err_cap, "missing causal attn fwd pipeline");
            return 2;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        MetalCausalAttnParams ap = { B, T, H, DH, scale };
        NSUInteger fwd_tg = (DH == 64) ? 256 : 64;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&ap length:sizeof(ap) atIndex:0];
        [enc setBuffer:bufQ offset:(NSUInteger)q_offset atIndex:1];
        [enc setBuffer:bufK offset:(NSUInteger)k_offset atIndex:2];
        [enc setBuffer:bufV offset:(NSUInteger)v_offset atIndex:3];
        [enc setBuffer:bufO offset:(NSUInteger)o_offset atIndex:4];
        [enc setBuffer:bufLSE offset:(NSUInteger)lse_offset atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, H, B)
            threadsPerThreadgroup:MTLSizeMake(fwd_tg, 1, 1)];
        [enc endEncoding];

        BellowsMetalTracePreCommit tinfo = {
            3, 0, 0, B, T, H, DH,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "causal_attn_fwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_causal_attn_bwd_raw(
    void *ctx_ptr,
    uint32_t B,
    uint32_t T,
    uint32_t H,
    uint32_t DH,
    float scale,
    void *buf_q_ptr,
    uint64_t q_offset,
    void *buf_k_ptr,
    uint64_t k_offset,
    void *buf_v_ptr,
    uint64_t v_offset,
    void *buf_o_ptr,
    uint64_t o_offset,
    void *buf_do_ptr,
    uint64_t do_offset,
    void *buf_lse_ptr,
    uint64_t lse_offset,
    void *buf_dq_ptr,
    uint64_t dq_offset,
    void *buf_dk_ptr,
    uint64_t dk_offset,
    void *buf_dv_ptr,
    uint64_t dv_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_q_ptr || !buf_k_ptr || !buf_v_ptr || !buf_o_ptr ||
        !buf_do_ptr || !buf_lse_ptr || !buf_dq_ptr || !buf_dk_ptr || !buf_dv_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for causal attn bwd");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete callback cannot be combined with wait_until_completed");
        return 1;
    }
    if (B == 0 || T == 0 || H == 0 || (DH != 16 && DH != 32 && DH != 64) ||
        H > (UINT32_MAX / DH) || T > (UINT32_MAX - 63)) {
        snprintf(err_buf, err_cap, "invalid causal attn bwd dims (B=%u T=%u H=%u DH=%u)", B, T, H, DH);
        return 1;
    }
    if ((q_offset & 15) != 0 || (k_offset & 15) != 0 || (v_offset & 15) != 0 ||
        (o_offset & 15) != 0 || (do_offset & 15) != 0 || (lse_offset & 3) != 0 ||
        (dq_offset & 15) != 0 || (dk_offset & 15) != 0 || (dv_offset & 15) != 0) {
        snprintf(err_buf, err_cap, "causal attn bwd requires 16B aligned tensors and 4B aligned LSE");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufQ = (__bridge id<MTLBuffer>)buf_q_ptr;
        id<MTLBuffer> bufK = (__bridge id<MTLBuffer>)buf_k_ptr;
        id<MTLBuffer> bufV = (__bridge id<MTLBuffer>)buf_v_ptr;
        id<MTLBuffer> bufO = (__bridge id<MTLBuffer>)buf_o_ptr;
        id<MTLBuffer> bufDO = (__bridge id<MTLBuffer>)buf_do_ptr;
        id<MTLBuffer> bufLSE = (__bridge id<MTLBuffer>)buf_lse_ptr;
        id<MTLBuffer> bufDQ = (__bridge id<MTLBuffer>)buf_dq_ptr;
        id<MTLBuffer> bufDK = (__bridge id<MTLBuffer>)buf_dk_ptr;
        id<MTLBuffer> bufDV = (__bridge id<MTLBuffer>)buf_dv_ptr;

        uint64_t dev_id = state.device.registryID;
        if (bufQ.device.registryID != dev_id || bufK.device.registryID != dev_id ||
            bufV.device.registryID != dev_id || bufO.device.registryID != dev_id ||
            bufDO.device.registryID != dev_id || bufLSE.device.registryID != dev_id ||
            bufDQ.device.registryID != dev_id || bufDK.device.registryID != dev_id ||
            bufDV.device.registryID != dev_id) {
            snprintf(err_buf, err_cap, "causal attn bwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t bt = 0, bth = 0, qkvo_elems = 0, qkvo_bytes = 0, lse_bytes = 0;
        if (!checked_mul_u64((uint64_t)B, (uint64_t)T, &bt) ||
            !checked_mul_u64(bt, (uint64_t)H, &bth) ||
            !checked_mul_u64(bth, (uint64_t)DH, &qkvo_elems) ||
            !checked_mul_u64(qkvo_elems, sizeof(float), &qkvo_bytes) ||
            !checked_mul_u64(bth, sizeof(float), &lse_bytes)) {
            snprintf(err_buf, err_cap, "causal attn bwd byte size overflow");
            return 6;
        }
        if (q_offset > (uint64_t)bufQ.length || qkvo_bytes > (uint64_t)bufQ.length - q_offset ||
            k_offset > (uint64_t)bufK.length || qkvo_bytes > (uint64_t)bufK.length - k_offset ||
            v_offset > (uint64_t)bufV.length || qkvo_bytes > (uint64_t)bufV.length - v_offset ||
            o_offset > (uint64_t)bufO.length || qkvo_bytes > (uint64_t)bufO.length - o_offset ||
            do_offset > (uint64_t)bufDO.length || qkvo_bytes > (uint64_t)bufDO.length - do_offset ||
            lse_offset > (uint64_t)bufLSE.length || lse_bytes > (uint64_t)bufLSE.length - lse_offset ||
            dq_offset > (uint64_t)bufDQ.length || qkvo_bytes > (uint64_t)bufDQ.length - dq_offset ||
            dk_offset > (uint64_t)bufDK.length || qkvo_bytes > (uint64_t)bufDK.length - dk_offset ||
            dv_offset > (uint64_t)bufDV.length || qkvo_bytes > (uint64_t)bufDV.length - dv_offset) {
            snprintf(err_buf, err_cap, "causal attn bwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLBuffer> bufD = ensure_scratch_attn_d(state, (size_t)lse_bytes);
        if (!bufD) {
            snprintf(err_buf, err_cap, "failed allocating scratchAttnD buffer");
            return -3;
        }

        id<MTLComputePipelineState> pso_prep = state.pipelines[attn_fn_name("causal_attn_bwd_prep", DH)];
        id<MTLComputePipelineState> pso_dkv = state.pipelines[attn_fn_name("causal_attn_bwd_dkv", DH)];
        id<MTLComputePipelineState> pso_dq = state.pipelines[attn_fn_name("causal_attn_bwd_dq", DH)];
        if (!pso_prep || !pso_dkv || !pso_dq) {
            snprintf(err_buf, err_cap, "missing causal attn bwd pipeline");
            return 2;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        MetalCausalAttnParams ap = { B, T, H, DH, scale };

        // Pass 1: D[b, h, q] = dot(O[b, q, h, :], dO[b, q, h, :])
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_prep];
            [enc setBytes:&ap length:sizeof(ap) atIndex:0];
            [enc setBuffer:bufO offset:(NSUInteger)o_offset atIndex:1];
            [enc setBuffer:bufDO offset:(NSUInteger)do_offset atIndex:2];
            [enc setBuffer:bufD offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((T + 15) / 16, H, B)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        }

        NSUInteger bwd_tg = (DH == 16) ? 64 : ((DH == 32) ? 128 : 256);

        // Pass 2: dK, dV (zero atomics)
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_dkv];
            [enc setBytes:&ap length:sizeof(ap) atIndex:0];
            [enc setBuffer:bufQ offset:(NSUInteger)q_offset atIndex:1];
            [enc setBuffer:bufK offset:(NSUInteger)k_offset atIndex:2];
            [enc setBuffer:bufV offset:(NSUInteger)v_offset atIndex:3];
            [enc setBuffer:bufDO offset:(NSUInteger)do_offset atIndex:4];
            [enc setBuffer:bufLSE offset:(NSUInteger)lse_offset atIndex:5];
            [enc setBuffer:bufD offset:0 atIndex:6];
            [enc setBuffer:bufDK offset:(NSUInteger)dk_offset atIndex:7];
            [enc setBuffer:bufDV offset:(NSUInteger)dv_offset atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, H, B)
                threadsPerThreadgroup:MTLSizeMake(bwd_tg, 1, 1)];
            [enc endEncoding];
        }

        // Pass 3: dQ (zero atomics)
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_dq];
            [enc setBytes:&ap length:sizeof(ap) atIndex:0];
            [enc setBuffer:bufQ offset:(NSUInteger)q_offset atIndex:1];
            [enc setBuffer:bufK offset:(NSUInteger)k_offset atIndex:2];
            [enc setBuffer:bufV offset:(NSUInteger)v_offset atIndex:3];
            [enc setBuffer:bufDO offset:(NSUInteger)do_offset atIndex:4];
            [enc setBuffer:bufLSE offset:(NSUInteger)lse_offset atIndex:5];
            [enc setBuffer:bufD offset:0 atIndex:6];
            [enc setBuffer:bufDQ offset:(NSUInteger)dq_offset atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, H, B)
                threadsPerThreadgroup:MTLSizeMake(bwd_tg, 1, 1)];
            [enc endEncoding];
        }

        BellowsMetalTracePreCommit tinfo = {
            4, 0, 0, B, T, H, DH,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "causal_attn_bwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_embedding_bwd_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t V,
    uint32_t D,
    int32_t is_i64,
    void *buf_idx_ptr,
    uint64_t idx_offset,
    void *buf_g_ptr,
    uint64_t g_offset,
    void *buf_dw_ptr,
    uint64_t dw_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_idx_ptr || !buf_g_ptr || !buf_dw_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for embedding bwd");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete callback cannot be combined with wait_until_completed");
        return 1;
    }
    if (M == 0 || V == 0 || D == 0 || V > (uint32_t)INT32_MAX) {
        snprintf(err_buf, err_cap, "embedding bwd dimensions invalid (M=%u V=%u D=%u)", M, V, D);
        return 1;
    }
    uint64_t idx_elem_bytes = is_i64 ? sizeof(int64_t) : sizeof(int32_t);
    if ((idx_offset & (idx_elem_bytes - 1)) != 0 || (g_offset & 3) != 0 || (dw_offset & 3) != 0) {
        snprintf(err_buf, err_cap, "embedding bwd buffer offsets misaligned");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufIdx = (__bridge id<MTLBuffer>)buf_idx_ptr;
        id<MTLBuffer> bufG = (__bridge id<MTLBuffer>)buf_g_ptr;
        id<MTLBuffer> bufDW = (__bridge id<MTLBuffer>)buf_dw_ptr;

        uint64_t dev_id = state.device.registryID;
        if (bufIdx.device.registryID != dev_id ||
            bufG.device.registryID != dev_id ||
            bufDW.device.registryID != dev_id) {
            snprintf(err_buf, err_cap, "embedding bwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t idx_bytes = 0, g_elems = 0, g_bytes = 0, dw_elems = 0, dw_bytes = 0;
        if (!checked_mul_u64((uint64_t)M, idx_elem_bytes, &idx_bytes) ||
            !checked_mul_u64((uint64_t)M, (uint64_t)D, &g_elems) ||
            !checked_mul_u64(g_elems, sizeof(float), &g_bytes) ||
            !checked_mul_u64((uint64_t)V, (uint64_t)D, &dw_elems) ||
            !checked_mul_u64(dw_elems, sizeof(float), &dw_bytes)) {
            snprintf(err_buf, err_cap, "embedding bwd byte size overflow");
            return 6;
        }
        if (idx_offset > (uint64_t)bufIdx.length || idx_bytes > (uint64_t)bufIdx.length - idx_offset ||
            g_offset > (uint64_t)bufG.length || g_bytes > (uint64_t)bufG.length - g_offset ||
            dw_offset > (uint64_t)bufDW.length || dw_bytes > (uint64_t)bufDW.length - dw_offset) {
            snprintf(err_buf, err_cap, "embedding bwd MTLBuffer bounds exceeded");
            return 6;
        }

        BOOL use_f4 = ((D & 3) == 0) && ((g_offset & 15) == 0) && ((dw_offset & 15) == 0);
        NSString *fn = use_f4
            ? (is_i64 ? @"embedding_bwd_i64_f4_w64_f32" : @"embedding_bwd_i32_f4_w64_f32")
            : (is_i64 ? @"embedding_bwd_i64_w64_f32" : @"embedding_bwd_i32_w64_f32");
        id<MTLComputePipelineState> pso = state.pipelines[fn];
        if (!pso) {
            snprintf(err_buf, err_cap, "missing embedding bwd pipeline");
            return 2;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        MetalEmbeddingBwdParams ep = { M, V, D };
        uint32_t d_tiles = use_f4 ? (((D >> 2) + 63) / 64) : ((D + 63) / 64);
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&ep length:sizeof(ep) atIndex:0];
        [enc setBuffer:bufIdx offset:(NSUInteger)idx_offset atIndex:1];
        [enc setBuffer:bufG offset:(NSUInteger)g_offset atIndex:2];
        [enc setBuffer:bufDW offset:(NSUInteger)dw_offset atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(d_tiles, V, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];

        BellowsMetalTracePreCommit tinfo = {
            6, is_i64, 0, M, V, D, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "embedding_bwd", err_buf, err_cap
        );
    }
}

// ============================================================================
// T4 Mixed-Precision & Fused Metal Operators (MTLMathModeSafe, Strict FP32 Acc)
// ============================================================================

static void encode_t4_cast_f32_to_f16(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> src,
    uint64_t src_off,
    id<MTLBuffer> dst,
    uint64_t dst_off,
    uint32_t count
) {
    uint32_t aligned = ((src_off & 15) == 0 && (dst_off & 7) == 0) ? 1u : 0u;
    MetalT4CountParams cp = { count, aligned };
    id<MTLComputePipelineState> pso = state.pipelines[@"t4_cast_f32_to_f16_w64"];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBytes:&cp length:sizeof(cp) atIndex:0];
    [enc setBuffer:src offset:(NSUInteger)src_off atIndex:1];
    [enc setBuffer:dst offset:(NSUInteger)dst_off atIndex:2];
    uint32_t vecs = (count + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake((vecs + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
}

static void encode_t4_cast_f16_to_f32(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    id<MTLBuffer> src,
    uint64_t src_off,
    id<MTLBuffer> dst,
    uint64_t dst_off,
    uint32_t count
) {
    uint32_t aligned = ((src_off & 7) == 0 && (dst_off & 15) == 0) ? 1u : 0u;
    MetalT4CountParams cp = { count, aligned };
    id<MTLComputePipelineState> pso = state.pipelines[@"t4_cast_f16_to_f32_w64"];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBytes:&cp length:sizeof(cp) atIndex:0];
    [enc setBuffer:src offset:(NSUInteger)src_off atIndex:1];
    [enc setBuffer:dst offset:(NSUInteger)dst_off atIndex:2];
    uint32_t vecs = (count + 3) / 4;
    [enc dispatchThreadgroups:MTLSizeMake((vecs + 255) / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [enc endEncoding];
}

static int32_t encode_t4_bias_grad_f16(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    uint32_t M,
    uint32_t N,
    id<MTLBuffer> bufG,
    uint64_t g_offset,
    id<MTLBuffer> bufDb,
    uint64_t db_offset,
    char *err_buf,
    size_t err_cap
) {
    BOOL use_f4 = ((N & 3) == 0) && ((g_offset & 7) == 0) && ((db_offset & 15) == 0);
    uint32_t n_tiles = use_f4 ? (((N >> 2) + 63) / 64) : ((N + 63) / 64);
    uint32_t split_m = 1;
    if (M >= 128) {
        uint32_t target = (256 + n_tiles - 1) / n_tiles;
        uint32_t max_by_m = M / 32;
        if (max_by_m < 1) max_by_m = 1;
        split_m = target;
        if (split_m > 64) split_m = 64;
        if (split_m > max_by_m) split_m = max_by_m;
        if (split_m < 1) split_m = 1;
    }

    NSString *part_name = use_f4 ? @"t4_bias_grad_partial_f16_f4_w64" : @"t4_bias_grad_partial_f16_w64";
    NSString *fin_name = use_f4 ? @"bias_grad_finalize_f4_w64_f32" : @"bias_grad_finalize_w64_f32";
    id<MTLComputePipelineState> pso_part = state.pipelines[part_name];
    MetalBiasGradParams bp = { M, N, split_m };

    if (split_m == 1) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_part];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:bufG offset:(NSUInteger)g_offset atIndex:1];
        [enc setBuffer:bufDb offset:(NSUInteger)db_offset atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];
    } else {
        size_t partial_bytes = (size_t)split_m * (size_t)N * sizeof(float);
        id<MTLBuffer> bufPart = ensure_scratch_bias_partial(state, partial_bytes);
        if (!bufPart) {
            snprintf(err_buf, err_cap, "failed allocating scratchBiasPartial buffer");
            return -3;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_part];
        [enc setBytes:&bp length:sizeof(bp) atIndex:0];
        [enc setBuffer:bufG offset:(NSUInteger)g_offset atIndex:1];
        [enc setBuffer:bufPart offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tiles, split_m, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        [enc endEncoding];

        id<MTLComputePipelineState> pso_fin = state.pipelines[fin_name];
        id<MTLComputeCommandEncoder> fenc = [cb computeCommandEncoder];
        [fenc setComputePipelineState:pso_fin];
        [fenc setBytes:&bp length:sizeof(bp) atIndex:0];
        [fenc setBuffer:bufPart offset:0 atIndex:1];
        [fenc setBuffer:bufDb offset:(NSUInteger)db_offset atIndex:2];
        [fenc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [fenc endEncoding];
    }
    return 0;
}

// Compute dW[d_in, d_out] (FP32) = X_f16[M_tok, d_in]^T * G_f16[M_tok, d_out] using
// MPS_F16 (strict FP32 accumulation!) + batched Split-K or swap_t + FP32 reduction/cast.
// Uses state.scratchF16C for intermediate FP16 dW / Split-K partials.
static int32_t encode_t4_dw_f16_to_f32(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    uint32_t M_tok,
    uint32_t d_in,
    uint32_t d_out,
    id<MTLBuffer> bufX,
    uint64_t x_off,
    id<MTLBuffer> bufG,
    uint64_t g_off,
    id<MTLBuffer> bufDW,
    uint64_t dw_off,
    uint32_t *out_split_k,
    char *err_buf,
    size_t err_cap
) {
    uint64_t mn = (uint64_t)d_in * (uint64_t)d_out;
    uint32_t sk = 1;
    BOOL swap_t = NO;

    if (d_in > 1024 || d_out > 1024) {
        // Large/rectangular MLP dW (e.g., 512x2048, 768x3072, 1024x4096):
        // sk=1 with swap_t when d_in < d_out (and >3072 disjoint M-tiling below).
        sk = 1;
        swap_t = (d_in < d_out) ? YES : NO;
    } else if (M_tok >= 1024) {
        // Small/medium square or narrow tall-K dW (e.g., qkvo_dw 512x512, 768x768, 1024x1024, lm_dw):
        // Batched MPS_F16 Split-K gives 18.9-23.4 TF/s on gfx906 with strict FP32 accumulation
        // vs 6.8-10.6 TF/s at sk=1 (CU underfill).
        if (mn <= (uint64_t)128 * 512 && M_tok >= 2048 && (M_tok % 16) == 0) {
            sk = 16;
        } else if (M_tok >= 4096 && (M_tok % 8) == 0) {
            sk = 8;
        } else if (M_tok >= 2048 && (M_tok % 4) == 0) {
            sk = 4;
        } else if (mn <= (uint64_t)512 * 512 && (M_tok % 8) == 0) {
            sk = 8;
        } else if (mn <= (uint64_t)512 * 512 && (M_tok % 4) == 0) {
            sk = 4;
        } else {
            sk = 1;
        }
        swap_t = NO;
    } else {
        sk = 1;
        swap_t = (d_in < d_out && d_out >= 1024) ? YES : NO;
    }
    if (out_split_k) {
        *out_split_k = sk;
    }

    uint64_t scratch_elems = 0, scratch_bytes = 0;
    if (!checked_mul_u64((uint64_t)sk, mn, &scratch_elems) ||
        !checked_mul_u64(scratch_elems, sizeof(uint16_t), &scratch_bytes)) {
        snprintf(err_buf, err_cap, "AMP dW scratch size overflow");
        return 6;
    }
    id<MTLBuffer> bufScratch = ensure_scratch_f16_c(state, (size_t)scratch_bytes);
    if (!bufScratch) {
        snprintf(err_buf, err_cap, "failed allocating scratchF16C for AMP dW");
        return -3;
    }

    uint32_t k_slice = M_tok / sk;
    uint32_t rM = swap_t ? d_out : d_in;
    uint32_t rN = swap_t ? d_in : d_out;

    MPSMatrixDescriptor *dX = nil;
    MPSMatrixDescriptor *dG = nil;
    MPSMatrixDescriptor *dC = nil;
    if (sk == 1) {
        dX = [MPSMatrixDescriptor matrixDescriptorWithRows:M_tok
                                                   columns:d_in
                                                  rowBytes:(NSUInteger)d_in * 2
                                                  dataType:MPSDataTypeFloat16];
        dG = [MPSMatrixDescriptor matrixDescriptorWithRows:M_tok
                                                   columns:d_out
                                                  rowBytes:(NSUInteger)d_out * 2
                                                  dataType:MPSDataTypeFloat16];
        dC = [MPSMatrixDescriptor matrixDescriptorWithRows:rM
                                                   columns:rN
                                                  rowBytes:(NSUInteger)rN * 2
                                                  dataType:MPSDataTypeFloat16];
    } else {
        dX = [MPSMatrixDescriptor matrixDescriptorWithRows:k_slice
                                                   columns:d_in
                                                  matrices:sk
                                                  rowBytes:(NSUInteger)d_in * 2
                                               matrixBytes:(NSUInteger)k_slice * d_in * 2
                                                  dataType:MPSDataTypeFloat16];
        dG = [MPSMatrixDescriptor matrixDescriptorWithRows:k_slice
                                                   columns:d_out
                                                  matrices:sk
                                                  rowBytes:(NSUInteger)d_out * 2
                                               matrixBytes:(NSUInteger)k_slice * d_out * 2
                                                  dataType:MPSDataTypeFloat16];
        dC = [MPSMatrixDescriptor matrixDescriptorWithRows:rM
                                                   columns:rN
                                                  matrices:sk
                                                  rowBytes:(NSUInteger)rN * 2
                                               matrixBytes:(NSUInteger)rM * rN * 2
                                                  dataType:MPSDataTypeFloat16];
    }

    MPSMatrix *mL = [[MPSMatrix alloc] initWithBuffer:(swap_t ? bufG : bufX)
                                               offset:(NSUInteger)(swap_t ? g_off : x_off)
                                           descriptor:(swap_t ? dG : dX)];
    MPSMatrix *mR = [[MPSMatrix alloc] initWithBuffer:(swap_t ? bufX : bufG)
                                               offset:(NSUInteger)(swap_t ? x_off : g_off)
                                           descriptor:(swap_t ? dX : dG)];
    MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bufScratch offset:0 descriptor:dC];
    if (!mL || !mR || !mC) {
        snprintf(err_buf, err_cap, "failed creating AMP dW MPSMatrix");
        return -2;
    }
    if (sk == 1 && (rM > 3072 || rN > 3072)) {
        // Avoid Apple MPS gfx906 >3072 dispatch cliff (12.6 -> 19.3 TF/s) via disjoint 2D tiling (beta=0).
        const uint32_t tileM = 2048;
        const uint32_t tileN = 2048;
        for (uint32_t m0 = 0; m0 < rM; m0 += tileM) {
            uint32_t curM = (m0 + tileM <= rM) ? tileM : (rM - m0);
            for (uint32_t n0 = 0; n0 < rN; n0 += tileN) {
                uint32_t curN = (n0 + tileN <= rN) ? tileN : (rN - n0);
                MPSMatrixMultiplication *op = get_or_create_mps_op_origin(
                    state, YES, NO, curM, curN, k_slice, 0, m0, 0, n0, m0, n0
                );
                if (!op) {
                    snprintf(err_buf, err_cap, "failed creating tiled AMP dW MPSMatrixMultiplication");
                    return -2;
                }
                [op encodeToCommandBuffer:cb leftMatrix:mL rightMatrix:mR resultMatrix:mC];
            }
        }
    } else {
        MPSMatrixMultiplication *op = get_or_create_mps_op_batched(state, YES, NO, rM, rN, k_slice, sk);
        if (!op) {
            snprintf(err_buf, err_cap, "failed creating AMP dW MPSMatrixMultiplication");
            return -2;
        }
        [op encodeToCommandBuffer:cb leftMatrix:mL rightMatrix:mR resultMatrix:mC];
    }

    if (sk == 1 && !swap_t) {
        encode_t4_cast_f16_to_f32(state, cb, bufScratch, 0, bufDW, dw_off, (uint32_t)mn);
    } else if (sk == 1 && swap_t) {
        MetalT4Matrix2DParams tp = { d_out, d_in };
        id<MTLComputePipelineState> pso = state.pipelines[@"t4_transpose_f16_to_f32_w64"];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&tp length:sizeof(tp) atIndex:0];
        [enc setBuffer:bufScratch offset:0 atIndex:1];
        [enc setBuffer:bufDW offset:(NSUInteger)dw_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((d_in + 31) / 32, (d_out + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    } else if (!swap_t) {
        uint32_t aligned = ((dw_off & 15) == 0 && (mn & 3) == 0) ? 1u : 0u;
        MetalT4SplitKReduceParams rp = { d_in, d_out, sk, aligned };
        id<MTLComputePipelineState> pso = state.pipelines[@"t4_splitk_reduce_f16_to_f32_w64"];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&rp length:sizeof(rp) atIndex:0];
        [enc setBuffer:bufScratch offset:0 atIndex:1];
        [enc setBuffer:bufDW offset:(NSUInteger)dw_off atIndex:2];
        uint64_t vecs = (mn + 3) / 4;
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 255) / 256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
    } else {
        MetalT4SplitKReduceParams rp = { d_in, d_out, sk, 0 };
        id<MTLComputePipelineState> pso = state.pipelines[@"t4_splitk_reduce_transpose_f16_to_f32_w64"];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&rp length:sizeof(rp) atIndex:0];
        [enc setBuffer:bufScratch offset:0 atIndex:1];
        [enc setBuffer:bufDW offset:(NSUInteger)dw_off atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((d_in + 31) / 32, (d_out + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
        [enc endEncoding];
    }
    return 0;
}

int32_t bellows_metal_exec_layernorm_fwd_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t D,
    float eps,
    int32_t out_f16,
    int32_t has_beta,
    void *buf_x_ptr,
    uint64_t x_offset,
    void *buf_g_ptr,
    uint64_t g_offset,
    void *buf_b_ptr,
    uint64_t b_offset,
    void *buf_y_ptr,
    uint64_t y_offset,
    void *buf_mean_ptr,
    uint64_t mean_offset,
    void *buf_rstd_ptr,
    uint64_t rstd_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_x_ptr || !buf_g_ptr || !buf_y_ptr || !buf_mean_ptr || !buf_rstd_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for layernorm fwd");
        return -1;
    }
    if (has_beta && !buf_b_ptr) {
        snprintf(err_buf, err_cap, "null beta buffer when has_beta=1");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (M == 0 || D == 0) {
        snprintf(err_buf, err_cap, "layernorm dims must be > 0 (M=%u D=%u)", M, D);
        return 1;
    }
    uint64_t y_elem = out_f16 ? sizeof(uint16_t) : sizeof(float);
    if ((x_offset & 3) != 0 || (g_offset & 3) != 0 || (has_beta && (b_offset & 3) != 0) ||
        (y_offset & (y_elem - 1)) != 0 || (mean_offset & 3) != 0 || (rstd_offset & 3) != 0) {
        snprintf(err_buf, err_cap, "layernorm fwd buffer offsets misaligned");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)buf_x_ptr;
        id<MTLBuffer> bufG = (__bridge id<MTLBuffer>)buf_g_ptr;
        id<MTLBuffer> bufB = has_beta ? (__bridge id<MTLBuffer>)buf_b_ptr : bufG;
        uint64_t eff_b_off = has_beta ? b_offset : g_offset;
        id<MTLBuffer> bufY = (__bridge id<MTLBuffer>)buf_y_ptr;
        id<MTLBuffer> bufMean = (__bridge id<MTLBuffer>)buf_mean_ptr;
        id<MTLBuffer> bufRstd = (__bridge id<MTLBuffer>)buf_rstd_ptr;

        uint64_t dev_id = state.device.registryID;
        if (bufX.device.registryID != dev_id || bufG.device.registryID != dev_id ||
            bufB.device.registryID != dev_id || bufY.device.registryID != dev_id ||
            bufMean.device.registryID != dev_id || bufRstd.device.registryID != dev_id) {
            snprintf(err_buf, err_cap, "layernorm fwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t md = 0, x_bytes = 0, y_bytes = 0, d_bytes = 0, m_bytes = 0;
        if (!checked_mul_u64((uint64_t)M, (uint64_t)D, &md) ||
            !checked_mul_u64(md, sizeof(float), &x_bytes) ||
            !checked_mul_u64(md, y_elem, &y_bytes) ||
            !checked_mul_u64((uint64_t)D, sizeof(float), &d_bytes) ||
            !checked_mul_u64((uint64_t)M, sizeof(float), &m_bytes)) {
            snprintf(err_buf, err_cap, "layernorm fwd size overflow");
            return 6;
        }
        if (x_offset > (uint64_t)bufX.length || x_bytes > (uint64_t)bufX.length - x_offset ||
            g_offset > (uint64_t)bufG.length || d_bytes > (uint64_t)bufG.length - g_offset ||
            (has_beta && (b_offset > (uint64_t)bufB.length || d_bytes > (uint64_t)bufB.length - b_offset)) ||
            y_offset > (uint64_t)bufY.length || y_bytes > (uint64_t)bufY.length - y_offset ||
            mean_offset > (uint64_t)bufMean.length || m_bytes > (uint64_t)bufMean.length - mean_offset ||
            rstd_offset > (uint64_t)bufRstd.length || m_bytes > (uint64_t)bufRstd.length - rstd_offset) {
            snprintf(err_buf, err_cap, "layernorm fwd MTLBuffer bounds exceeded");
            return 6;
        }

        BOOL use_f4 = ((D & 3) == 0) && ((x_offset & 15) == 0) && ((g_offset & 15) == 0) &&
                      (!has_beta || (b_offset & 15) == 0) &&
                      ((y_offset & (out_f16 ? 7 : 15)) == 0);
        NSString *fn = out_f16
            ? (use_f4 ? @"t4_ln_fwd_f16_f4_w64" : @"t4_ln_fwd_f16_w64")
            : (use_f4 ? @"t4_ln_fwd_f32_f4_w64" : @"t4_ln_fwd_f32_w64");
        id<MTLComputePipelineState> pso = state.pipelines[fn];
        if (!pso) {
            snprintf(err_buf, err_cap, "missing layernorm fwd pipeline");
            return 2;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        MetalT4LnParams lp = { M, D, eps, 1, has_beta ? 1u : 0u };
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&lp length:sizeof(lp) atIndex:0];
        [enc setBuffer:bufX offset:(NSUInteger)x_offset atIndex:1];
        [enc setBuffer:bufG offset:(NSUInteger)g_offset atIndex:2];
        [enc setBuffer:bufB offset:(NSUInteger)eff_b_off atIndex:3];
        [enc setBuffer:(out_f16 ? bufX : bufY) offset:(NSUInteger)(out_f16 ? x_offset : y_offset) atIndex:4];
        [enc setBuffer:(out_f16 ? bufY : bufX) offset:(NSUInteger)(out_f16 ? y_offset : x_offset) atIndex:5];
        [enc setBuffer:bufMean offset:(NSUInteger)mean_offset atIndex:6];
        [enc setBuffer:bufRstd offset:(NSUInteger)rstd_offset atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        BellowsMetalTracePreCommit tinfo = {
            7, out_f16, 0, M, D, has_beta ? 1u : 0u, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "layernorm_fwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_layernorm_bwd_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t D,
    float eps,
    int32_t dy_f16,
    void *buf_x_ptr,
    uint64_t x_offset,
    void *buf_dy_ptr,
    uint64_t dy_offset,
    void *buf_g_ptr,
    uint64_t g_offset,
    void *buf_mean_ptr,
    uint64_t mean_offset,
    void *buf_rstd_ptr,
    uint64_t rstd_offset,
    void *buf_dx_ptr,
    uint64_t dx_offset,
    void *buf_dg_ptr,
    uint64_t dg_offset,
    void *buf_db_ptr,
    uint64_t db_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_x_ptr || !buf_dy_ptr || !buf_g_ptr || !buf_mean_ptr || !buf_rstd_ptr) {
        snprintf(err_buf, err_cap, "null context or input buffer for layernorm bwd");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (M == 0 || D == 0) {
        snprintf(err_buf, err_cap, "layernorm bwd dims must be > 0");
        return 1;
    }
    uint64_t dy_elem = dy_f16 ? sizeof(uint16_t) : sizeof(float);
    if ((x_offset & 3) != 0 || (dy_offset & (dy_elem - 1)) != 0 || (g_offset & 3) != 0 ||
        (mean_offset & 3) != 0 || (rstd_offset & 3) != 0 ||
        (buf_dx_ptr && (dx_offset & 3) != 0) ||
        (buf_dg_ptr && (dg_offset & 3) != 0) ||
        (buf_db_ptr && (db_offset & 3) != 0)) {
        snprintf(err_buf, err_cap, "layernorm bwd offsets misaligned");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)buf_x_ptr;
        id<MTLBuffer> bufDY = (__bridge id<MTLBuffer>)buf_dy_ptr;
        id<MTLBuffer> bufG = (__bridge id<MTLBuffer>)buf_g_ptr;
        id<MTLBuffer> bufMean = (__bridge id<MTLBuffer>)buf_mean_ptr;
        id<MTLBuffer> bufRstd = (__bridge id<MTLBuffer>)buf_rstd_ptr;
        id<MTLBuffer> bufDX = buf_dx_ptr ? (__bridge id<MTLBuffer>)buf_dx_ptr : nil;
        id<MTLBuffer> bufDG = buf_dg_ptr ? (__bridge id<MTLBuffer>)buf_dg_ptr : nil;
        id<MTLBuffer> bufDB = buf_db_ptr ? (__bridge id<MTLBuffer>)buf_db_ptr : nil;

        uint64_t dev_id = state.device.registryID;
        if (bufX.device.registryID != dev_id || bufDY.device.registryID != dev_id ||
            bufG.device.registryID != dev_id || bufMean.device.registryID != dev_id ||
            bufRstd.device.registryID != dev_id ||
            (bufDX && bufDX.device.registryID != dev_id) ||
            (bufDG && bufDG.device.registryID != dev_id) ||
            (bufDB && bufDB.device.registryID != dev_id)) {
            snprintf(err_buf, err_cap, "layernorm bwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t md = 0, x_bytes = 0, dy_bytes = 0, d_bytes = 0, m_bytes = 0;
        if (!checked_mul_u64((uint64_t)M, (uint64_t)D, &md) ||
            !checked_mul_u64(md, sizeof(float), &x_bytes) ||
            !checked_mul_u64(md, dy_elem, &dy_bytes) ||
            !checked_mul_u64((uint64_t)D, sizeof(float), &d_bytes) ||
            !checked_mul_u64((uint64_t)M, sizeof(float), &m_bytes)) {
            snprintf(err_buf, err_cap, "layernorm bwd size overflow");
            return 6;
        }
        if (x_offset > (uint64_t)bufX.length || x_bytes > (uint64_t)bufX.length - x_offset ||
            dy_offset > (uint64_t)bufDY.length || dy_bytes > (uint64_t)bufDY.length - dy_offset ||
            g_offset > (uint64_t)bufG.length || d_bytes > (uint64_t)bufG.length - g_offset ||
            mean_offset > (uint64_t)bufMean.length || m_bytes > (uint64_t)bufMean.length - mean_offset ||
            rstd_offset > (uint64_t)bufRstd.length || m_bytes > (uint64_t)bufRstd.length - rstd_offset ||
            (bufDX && (dx_offset > (uint64_t)bufDX.length || x_bytes > (uint64_t)bufDX.length - dx_offset)) ||
            (bufDG && (dg_offset > (uint64_t)bufDG.length || d_bytes > (uint64_t)bufDG.length - dg_offset)) ||
            (bufDB && (db_offset > (uint64_t)bufDB.length || d_bytes > (uint64_t)bufDB.length - db_offset))) {
            snprintf(err_buf, err_cap, "layernorm bwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        if (bufDX) {
            BOOL use_f4_dx = ((D & 3) == 0) && ((x_offset & 15) == 0) &&
                             ((dy_offset & (dy_f16 ? 7 : 15)) == 0) &&
                             ((g_offset & 15) == 0) && ((dx_offset & 15) == 0);
            NSString *fn_dx = dy_f16
                ? (use_f4_dx ? @"t4_ln_bwd_dx_f16_f4_w64" : @"t4_ln_bwd_dx_f16_w64")
                : (use_f4_dx ? @"t4_ln_bwd_dx_f32_f4_w64" : @"t4_ln_bwd_dx_f32_w64");
            MetalT4LnParams lp = { M, D, eps, 1, 0 };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:state.pipelines[fn_dx]];
            [enc setBytes:&lp length:sizeof(lp) atIndex:0];
            [enc setBuffer:bufX offset:(NSUInteger)x_offset atIndex:1];
            [enc setBuffer:(dy_f16 ? bufX : bufDY) offset:(NSUInteger)(dy_f16 ? x_offset : dy_offset) atIndex:2];
            [enc setBuffer:(dy_f16 ? bufDY : bufX) offset:(NSUInteger)(dy_f16 ? dy_offset : x_offset) atIndex:3];
            [enc setBuffer:bufG offset:(NSUInteger)g_offset atIndex:4];
            [enc setBuffer:bufMean offset:(NSUInteger)mean_offset atIndex:5];
            [enc setBuffer:bufRstd offset:(NSUInteger)rstd_offset atIndex:6];
            [enc setBuffer:bufDX offset:(NSUInteger)dx_offset atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((M + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        if (bufDG || bufDB) {
            BOOL want_db = (bufDB != nil);
            BOOL use_f4_gb = ((D & 3) == 0) && ((x_offset & 15) == 0) &&
                             ((dy_offset & (dy_f16 ? 7 : 15)) == 0) &&
                             (!bufDG || (dg_offset & 15) == 0) &&
                             (!bufDB || (db_offset & 15) == 0);
            uint32_t d_tiles = use_f4_gb ? (((D >> 2) + 63) / 64) : ((D + 63) / 64);
            uint32_t split_m = 1;
            if (M >= 128) {
                uint32_t target = (256 + d_tiles - 1) / d_tiles;
                uint32_t max_by_m = M / 32;
                if (max_by_m < 1) max_by_m = 1;
                split_m = target;
                if (split_m > 64) split_m = 64;
                if (split_m > max_by_m) split_m = max_by_m;
                if (split_m < 1) split_m = 1;
            }
            NSString *fn_part = dy_f16
                ? (use_f4_gb ? @"t4_ln_bwd_gb_part_f16_f4_w64" : @"t4_ln_bwd_gb_part_f16_w64")
                : (use_f4_gb ? @"t4_ln_bwd_gb_part_f32_f4_w64" : @"t4_ln_bwd_gb_part_f32_w64");
            NSString *fn_fin = use_f4_gb ? @"t4_ln_bwd_gb_fin_f4_w64" : @"t4_ln_bwd_gb_fin_w64";

            size_t part_bytes = (size_t)split_m * (size_t)D * sizeof(float);
            id<MTLBuffer> pDG = ensure_scratch_ln_partial_dg(state, part_bytes);
            id<MTLBuffer> pDB = want_db ? ensure_scratch_ln_partial_db(state, part_bytes) : pDG;
            // If caller only requested dbeta (frozen gamma), sink dgamma into scratchBiasPartial
            // so Pass 2 never aliases read (pDG) and write (dstDG) onto the same buffer.
            id<MTLBuffer> dstDG = bufDG ? bufDG : ensure_scratch_bias_partial(state, (size_t)d_bytes);
            if (!pDG || !pDB || !dstDG) {
                snprintf(err_buf, err_cap, "failed allocating layernorm bwd partial buffers");
                return -3;
            }
            uint64_t eff_dg_off = bufDG ? dg_offset : 0;
            id<MTLBuffer> dstDB = bufDB ? bufDB : dstDG;
            uint64_t eff_db_off = bufDB ? db_offset : eff_dg_off;

            MetalT4LnParams lp = { M, D, eps, split_m, want_db ? 1u : 0u };
            if (split_m == 1) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:state.pipelines[fn_part]];
                [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                [enc setBuffer:bufX offset:(NSUInteger)x_offset atIndex:1];
                [enc setBuffer:(dy_f16 ? bufX : bufDY) offset:(NSUInteger)(dy_f16 ? x_offset : dy_offset) atIndex:2];
                [enc setBuffer:(dy_f16 ? bufDY : bufX) offset:(NSUInteger)(dy_f16 ? dy_offset : x_offset) atIndex:3];
                [enc setBuffer:bufMean offset:(NSUInteger)mean_offset atIndex:4];
                [enc setBuffer:bufRstd offset:(NSUInteger)rstd_offset atIndex:5];
                [enc setBuffer:dstDG offset:(NSUInteger)eff_dg_off atIndex:6];
                [enc setBuffer:dstDB offset:(NSUInteger)eff_db_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(d_tiles, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];
            } else {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:state.pipelines[fn_part]];
                [enc setBytes:&lp length:sizeof(lp) atIndex:0];
                [enc setBuffer:bufX offset:(NSUInteger)x_offset atIndex:1];
                [enc setBuffer:(dy_f16 ? bufX : bufDY) offset:(NSUInteger)(dy_f16 ? x_offset : dy_offset) atIndex:2];
                [enc setBuffer:(dy_f16 ? bufDY : bufX) offset:(NSUInteger)(dy_f16 ? dy_offset : x_offset) atIndex:3];
                [enc setBuffer:bufMean offset:(NSUInteger)mean_offset atIndex:4];
                [enc setBuffer:bufRstd offset:(NSUInteger)rstd_offset atIndex:5];
                [enc setBuffer:pDG offset:0 atIndex:6];
                [enc setBuffer:pDB offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(d_tiles, split_m, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
                [enc endEncoding];

                id<MTLComputeCommandEncoder> fenc = [cb computeCommandEncoder];
                [fenc setComputePipelineState:state.pipelines[fn_fin]];
                [fenc setBytes:&lp length:sizeof(lp) atIndex:0];
                [fenc setBuffer:pDG offset:0 atIndex:1];
                [fenc setBuffer:pDB offset:0 atIndex:2];
                [fenc setBuffer:dstDG offset:(NSUInteger)eff_dg_off atIndex:3];
                [fenc setBuffer:dstDB offset:(NSUInteger)eff_db_off atIndex:4];
                [fenc dispatchThreadgroups:MTLSizeMake(d_tiles, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [fenc endEncoding];
            }
        }

        BellowsMetalTracePreCommit tinfo = {
            8, dy_f16, 0, M, D, 0, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "layernorm_bwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_gelu_fwd_raw(
    void *ctx_ptr,
    uint32_t count,
    int32_t is_f16,
    void *buf_x_ptr,
    uint64_t x_offset,
    void *buf_y_ptr,
    uint64_t y_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_x_ptr || !buf_y_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for gelu fwd");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (count == 0) {
        snprintf(err_buf, err_cap, "gelu count must be > 0");
        return 1;
    }
    uint64_t elem_b = is_f16 ? sizeof(uint16_t) : sizeof(float);
    if ((x_offset & (elem_b - 1)) != 0 || (y_offset & (elem_b - 1)) != 0) {
        snprintf(err_buf, err_cap, "gelu fwd offsets misaligned");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)buf_x_ptr;
        id<MTLBuffer> bufY = (__bridge id<MTLBuffer>)buf_y_ptr;
        uint64_t dev_id = state.device.registryID;
        if (bufX.device.registryID != dev_id || bufY.device.registryID != dev_id) {
            snprintf(err_buf, err_cap, "gelu fwd MTLBuffer device mismatch");
            return 5;
        }
        uint64_t bytes = 0;
        if (!checked_mul_u64((uint64_t)count, elem_b, &bytes) ||
            x_offset > (uint64_t)bufX.length || bytes > (uint64_t)bufX.length - x_offset ||
            y_offset > (uint64_t)bufY.length || bytes > (uint64_t)bufY.length - y_offset) {
            snprintf(err_buf, err_cap, "gelu fwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }
        uint64_t vec_align = is_f16 ? 7 : 15;
        uint32_t aligned = ((x_offset & vec_align) == 0 && (y_offset & vec_align) == 0) ? 1u : 0u;
        MetalT4CountParams cp = { count, aligned };
        id<MTLComputePipelineState> pso = state.pipelines[is_f16 ? @"t4_gelu_fwd_f16_w64" : @"t4_gelu_fwd_f32_w64"];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&cp length:sizeof(cp) atIndex:0];
        [enc setBuffer:bufX offset:(NSUInteger)x_offset atIndex:1];
        [enc setBuffer:bufY offset:(NSUInteger)y_offset atIndex:2];
        uint32_t vecs = (count + 3) / 4;
        [enc dispatchThreadgroups:MTLSizeMake((vecs + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        BellowsMetalTracePreCommit tinfo = {
            9, is_f16, 0, count, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "gelu_fwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_gelu_bwd_raw(
    void *ctx_ptr,
    uint32_t count,
    int32_t is_f16,
    void *buf_x_ptr,
    uint64_t x_offset,
    void *buf_dy_ptr,
    uint64_t dy_offset,
    void *buf_dx_ptr,
    uint64_t dx_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_x_ptr || !buf_dy_ptr || !buf_dx_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for gelu bwd");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (count == 0) {
        snprintf(err_buf, err_cap, "gelu bwd count must be > 0");
        return 1;
    }
    uint64_t elem_b = is_f16 ? sizeof(uint16_t) : sizeof(float);
    if ((x_offset & (elem_b - 1)) != 0 || (dy_offset & (elem_b - 1)) != 0 || (dx_offset & (elem_b - 1)) != 0) {
        snprintf(err_buf, err_cap, "gelu bwd offsets misaligned");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)buf_x_ptr;
        id<MTLBuffer> bufDY = (__bridge id<MTLBuffer>)buf_dy_ptr;
        id<MTLBuffer> bufDX = (__bridge id<MTLBuffer>)buf_dx_ptr;
        uint64_t dev_id = state.device.registryID;
        if (bufX.device.registryID != dev_id || bufDY.device.registryID != dev_id ||
            bufDX.device.registryID != dev_id) {
            snprintf(err_buf, err_cap, "gelu bwd MTLBuffer device mismatch");
            return 5;
        }
        uint64_t bytes = 0;
        if (!checked_mul_u64((uint64_t)count, elem_b, &bytes) ||
            x_offset > (uint64_t)bufX.length || bytes > (uint64_t)bufX.length - x_offset ||
            dy_offset > (uint64_t)bufDY.length || bytes > (uint64_t)bufDY.length - dy_offset ||
            dx_offset > (uint64_t)bufDX.length || bytes > (uint64_t)bufDX.length - dx_offset) {
            snprintf(err_buf, err_cap, "gelu bwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }
        uint64_t vec_align = is_f16 ? 7 : 15;
        uint32_t aligned = ((x_offset & vec_align) == 0 &&
                            (dy_offset & vec_align) == 0 &&
                            (dx_offset & vec_align) == 0) ? 1u : 0u;
        MetalT4CountParams cp = { count, aligned };
        id<MTLComputePipelineState> pso = state.pipelines[is_f16 ? @"t4_gelu_bwd_f16_w64" : @"t4_gelu_bwd_f32_w64"];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&cp length:sizeof(cp) atIndex:0];
        [enc setBuffer:bufX offset:(NSUInteger)x_offset atIndex:1];
        [enc setBuffer:bufDY offset:(NSUInteger)dy_offset atIndex:2];
        [enc setBuffer:bufDX offset:(NSUInteger)dx_offset atIndex:3];
        uint32_t vecs = (count + 3) / 4;
        [enc dispatchThreadgroups:MTLSizeMake((vecs + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];

        BellowsMetalTracePreCommit tinfo = {
            10, is_f16, 0, count, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "gelu_bwd", err_buf, err_cap
        );
    }
}

static NSString *t4_attn_f16_fn_name(const char *prefix, uint32_t dh) {
    if (dh == 16) return [NSString stringWithFormat:@"%s_d16_w64_f16", prefix];
    if (dh == 32) return [NSString stringWithFormat:@"%s_d32_w64_f16", prefix];
    if (dh == 64) return [NSString stringWithFormat:@"%s_d64_w64_f16", prefix];
    return nil;
}

int32_t bellows_metal_exec_causal_attn_fwd_f16_raw(
    void *ctx_ptr,
    uint32_t B,
    uint32_t T,
    uint32_t H,
    uint32_t DH,
    float scale,
    void *buf_q_ptr,
    uint64_t q_offset,
    void *buf_k_ptr,
    uint64_t k_offset,
    void *buf_v_ptr,
    uint64_t v_offset,
    void *buf_o_ptr,
    uint64_t o_offset,
    void *buf_lse_ptr,
    uint64_t lse_offset,
    void *buf_o_f32_ptr,
    uint64_t o_f32_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_q_ptr || !buf_k_ptr || !buf_v_ptr || !buf_o_ptr || !buf_lse_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for causal attn fwd f16");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (B == 0 || T == 0 || H == 0 || (DH != 16 && DH != 32 && DH != 64) ||
        H > (UINT32_MAX / DH) || T > (UINT32_MAX - 63)) {
        snprintf(err_buf, err_cap, "invalid causal attn fwd f16 dims");
        return 1;
    }
    if ((q_offset & 7) != 0 || (k_offset & 7) != 0 || (v_offset & 7) != 0 ||
        (o_offset & 7) != 0 || (lse_offset & 3) != 0 ||
        (buf_o_f32_ptr && (o_f32_offset & 15) != 0)) {
        snprintf(err_buf, err_cap, "causal attn fwd f16 requires 8B aligned Q/K/V/O, 16B O_f32, and 4B aligned LSE");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufQ = (__bridge id<MTLBuffer>)buf_q_ptr;
        id<MTLBuffer> bufK = (__bridge id<MTLBuffer>)buf_k_ptr;
        id<MTLBuffer> bufV = (__bridge id<MTLBuffer>)buf_v_ptr;
        id<MTLBuffer> bufO = (__bridge id<MTLBuffer>)buf_o_ptr;
        id<MTLBuffer> bufLSE = (__bridge id<MTLBuffer>)buf_lse_ptr;
        id<MTLBuffer> bufOF32 = buf_o_f32_ptr ? (__bridge id<MTLBuffer>)buf_o_f32_ptr : nil;

        uint64_t dev_id = state.device.registryID;
        if (bufQ.device.registryID != dev_id || bufK.device.registryID != dev_id ||
            bufV.device.registryID != dev_id || bufO.device.registryID != dev_id ||
            bufLSE.device.registryID != dev_id ||
            (bufOF32 && bufOF32.device.registryID != dev_id)) {
            snprintf(err_buf, err_cap, "causal attn fwd f16 MTLBuffer device mismatch");
            return 5;
        }

        uint64_t bt = 0, bth = 0, qkvo_elems = 0, qkvo_bytes = 0, o_f32_bytes = 0, lse_bytes = 0;
        if (!checked_mul_u64((uint64_t)B, (uint64_t)T, &bt) ||
            !checked_mul_u64(bt, (uint64_t)H, &bth) ||
            !checked_mul_u64(bth, (uint64_t)DH, &qkvo_elems) ||
            !checked_mul_u64(qkvo_elems, sizeof(uint16_t), &qkvo_bytes) ||
            !checked_mul_u64(qkvo_elems, sizeof(float), &o_f32_bytes) ||
            !checked_mul_u64(bth, sizeof(float), &lse_bytes)) {
            snprintf(err_buf, err_cap, "causal attn fwd f16 size overflow");
            return 6;
        }
        if (q_offset > (uint64_t)bufQ.length || qkvo_bytes > (uint64_t)bufQ.length - q_offset ||
            k_offset > (uint64_t)bufK.length || qkvo_bytes > (uint64_t)bufK.length - k_offset ||
            v_offset > (uint64_t)bufV.length || qkvo_bytes > (uint64_t)bufV.length - v_offset ||
            o_offset > (uint64_t)bufO.length || qkvo_bytes > (uint64_t)bufO.length - o_offset ||
            lse_offset > (uint64_t)bufLSE.length || lse_bytes > (uint64_t)bufLSE.length - lse_offset ||
            (bufOF32 && (o_f32_offset > (uint64_t)bufOF32.length || o_f32_bytes > (uint64_t)bufOF32.length - o_f32_offset))) {
            snprintf(err_buf, err_cap, "causal attn fwd f16 MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLComputePipelineState> pso = state.pipelines[t4_attn_f16_fn_name("t4_causal_attn_fwd", DH)];
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!pso || !cb) {
            snprintf(err_buf, err_cap, "missing causal attn fwd f16 pipeline or CB");
            return -4;
        }

        MetalT4AttnParams ap = { B, T, H, DH, scale, bufOF32 ? 1u : 0u };
        NSUInteger fwd_tg = (DH == 64) ? 256 : 64;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&ap length:sizeof(ap) atIndex:0];
        [enc setBuffer:bufQ offset:(NSUInteger)q_offset atIndex:1];
        [enc setBuffer:bufK offset:(NSUInteger)k_offset atIndex:2];
        [enc setBuffer:bufV offset:(NSUInteger)v_offset atIndex:3];
        [enc setBuffer:bufO offset:(NSUInteger)o_offset atIndex:4];
        [enc setBuffer:bufLSE offset:(NSUInteger)lse_offset atIndex:5];
        [enc setBuffer:(bufOF32 ? bufOF32 : bufLSE) offset:(NSUInteger)(bufOF32 ? o_f32_offset : lse_offset) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((T + 63) / 64, H, B)
            threadsPerThreadgroup:MTLSizeMake(fwd_tg, 1, 1)];
        [enc endEncoding];

        BellowsMetalTracePreCommit tinfo = {
            11, 0, 0, B, T, H, DH,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "causal_attn_fwd_f16", err_buf, err_cap
        );
    }
}

static void encode_bias_finalize_f32(
    BellowsMetalState *state,
    id<MTLCommandBuffer> cb,
    uint32_t split_m,
    uint32_t D,
    id<MTLBuffer> bufPart,
    id<MTLBuffer> bufDb,
    uint64_t db_offset
) {
    BOOL use_f4 = ((D & 3) == 0) && ((db_offset & 15) == 0);
    NSString *fin_name = use_f4 ? @"bias_grad_finalize_f4_w64_f32" : @"bias_grad_finalize_w64_f32";
    uint32_t n_tiles = use_f4 ? (((D >> 2) + 63) / 64) : ((D + 63) / 64);
    MetalBiasGradParams bp = { split_m, D, split_m };
    id<MTLComputeCommandEncoder> fenc = [cb computeCommandEncoder];
    [fenc setComputePipelineState:state.pipelines[fin_name]];
    [fenc setBytes:&bp length:sizeof(bp) atIndex:0];
    [fenc setBuffer:bufPart offset:0 atIndex:1];
    [fenc setBuffer:bufDb offset:(NSUInteger)db_offset atIndex:2];
    [fenc dispatchThreadgroups:MTLSizeMake(n_tiles, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [fenc endEncoding];
}

int32_t bellows_metal_exec_causal_attn_bwd_f16_raw(
    void *ctx_ptr,
    uint32_t B,
    uint32_t T,
    uint32_t H,
    uint32_t DH,
    float scale,
    int32_t o_is_f32,
    void *buf_q_ptr,
    uint64_t q_offset,
    void *buf_k_ptr,
    uint64_t k_offset,
    void *buf_v_ptr,
    uint64_t v_offset,
    void *buf_o_ptr,
    uint64_t o_offset,
    void *buf_do_ptr,
    uint64_t do_offset,
    void *buf_lse_ptr,
    uint64_t lse_offset,
    void *buf_dq_ptr,
    uint64_t dq_offset,
    void *buf_dk_ptr,
    uint64_t dk_offset,
    void *buf_dv_ptr,
    uint64_t dv_offset,
    void *buf_dbq_f32_ptr,
    uint64_t dbq_offset,
    void *buf_dbk_f32_ptr,
    uint64_t dbk_offset,
    void *buf_dbv_f32_ptr,
    uint64_t dbv_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_q_ptr || !buf_k_ptr || !buf_v_ptr || !buf_o_ptr ||
        !buf_do_ptr || !buf_lse_ptr || !buf_dq_ptr || !buf_dk_ptr || !buf_dv_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for causal attn bwd f16");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (B == 0 || T == 0 || H == 0 || (DH != 16 && DH != 32 && DH != 64) ||
        H > (UINT32_MAX / DH) || T > (UINT32_MAX - 63)) {
        snprintf(err_buf, err_cap, "invalid causal attn bwd f16 dims");
        return 1;
    }
    if ((q_offset & 7) != 0 || (k_offset & 7) != 0 || (v_offset & 7) != 0 ||
        (o_offset & (o_is_f32 ? 15 : 7)) != 0 || (do_offset & 7) != 0 || (lse_offset & 3) != 0 ||
        (dq_offset & 7) != 0 || (dk_offset & 7) != 0 || (dv_offset & 7) != 0 ||
        (buf_dbq_f32_ptr && (dbq_offset & 3) != 0) ||
        (buf_dbk_f32_ptr && (dbk_offset & 3) != 0) ||
        (buf_dbv_f32_ptr && (dbv_offset & 3) != 0)) {
        snprintf(err_buf, err_cap, "causal attn bwd f16 alignment error");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufQ = (__bridge id<MTLBuffer>)buf_q_ptr;
        id<MTLBuffer> bufK = (__bridge id<MTLBuffer>)buf_k_ptr;
        id<MTLBuffer> bufV = (__bridge id<MTLBuffer>)buf_v_ptr;
        id<MTLBuffer> bufO = (__bridge id<MTLBuffer>)buf_o_ptr;
        id<MTLBuffer> bufDO = (__bridge id<MTLBuffer>)buf_do_ptr;
        id<MTLBuffer> bufLSE = (__bridge id<MTLBuffer>)buf_lse_ptr;
        id<MTLBuffer> bufDQ = (__bridge id<MTLBuffer>)buf_dq_ptr;
        id<MTLBuffer> bufDK = (__bridge id<MTLBuffer>)buf_dk_ptr;
        id<MTLBuffer> bufDV = (__bridge id<MTLBuffer>)buf_dv_ptr;
        id<MTLBuffer> bufDBq = buf_dbq_f32_ptr ? (__bridge id<MTLBuffer>)buf_dbq_f32_ptr : nil;
        id<MTLBuffer> bufDBk = buf_dbk_f32_ptr ? (__bridge id<MTLBuffer>)buf_dbk_f32_ptr : nil;
        id<MTLBuffer> bufDBv = buf_dbv_f32_ptr ? (__bridge id<MTLBuffer>)buf_dbv_f32_ptr : nil;

        uint64_t dev_id = state.device.registryID;
        if (bufQ.device.registryID != dev_id || bufK.device.registryID != dev_id ||
            bufV.device.registryID != dev_id || bufO.device.registryID != dev_id ||
            bufDO.device.registryID != dev_id || bufLSE.device.registryID != dev_id ||
            bufDQ.device.registryID != dev_id || bufDK.device.registryID != dev_id ||
            bufDV.device.registryID != dev_id ||
            (bufDBq && bufDBq.device.registryID != dev_id) ||
            (bufDBk && bufDBk.device.registryID != dev_id) ||
            (bufDBv && bufDBv.device.registryID != dev_id)) {
            snprintf(err_buf, err_cap, "causal attn bwd f16 MTLBuffer device mismatch");
            return 5;
        }

        uint32_t D = H * DH;
        uint32_t n_blocks = (T + 63) / 64;
        uint64_t bt = 0, bth = 0, qkvo_elems = 0, qkvo_bytes = 0, o_bytes = 0, lse_bytes = 0;
        uint64_t db_bytes = 0, split_m64 = 0, part_elems = 0, part_bytes = 0;
        if (!checked_mul_u64((uint64_t)B, (uint64_t)T, &bt) ||
            !checked_mul_u64(bt, (uint64_t)H, &bth) ||
            !checked_mul_u64(bth, (uint64_t)DH, &qkvo_elems) ||
            !checked_mul_u64(qkvo_elems, sizeof(uint16_t), &qkvo_bytes) ||
            !checked_mul_u64(qkvo_elems, o_is_f32 ? sizeof(float) : sizeof(uint16_t), &o_bytes) ||
            !checked_mul_u64(bth, sizeof(float), &lse_bytes) ||
            !checked_mul_u64((uint64_t)D, sizeof(float), &db_bytes) ||
            !checked_mul_u64((uint64_t)B, (uint64_t)n_blocks, &split_m64) ||
            split_m64 > UINT32_MAX ||
            !checked_mul_u64(split_m64, (uint64_t)D, &part_elems) ||
            !checked_mul_u64(part_elems, sizeof(float), &part_bytes)) {
            snprintf(err_buf, err_cap, "causal attn bwd f16 size overflow");
            return 6;
        }
        if (q_offset > (uint64_t)bufQ.length || qkvo_bytes > (uint64_t)bufQ.length - q_offset ||
            k_offset > (uint64_t)bufK.length || qkvo_bytes > (uint64_t)bufK.length - k_offset ||
            v_offset > (uint64_t)bufV.length || qkvo_bytes > (uint64_t)bufV.length - v_offset ||
            o_offset > (uint64_t)bufO.length || o_bytes > (uint64_t)bufO.length - o_offset ||
            do_offset > (uint64_t)bufDO.length || qkvo_bytes > (uint64_t)bufDO.length - do_offset ||
            lse_offset > (uint64_t)bufLSE.length || lse_bytes > (uint64_t)bufLSE.length - lse_offset ||
            dq_offset > (uint64_t)bufDQ.length || qkvo_bytes > (uint64_t)bufDQ.length - dq_offset ||
            dk_offset > (uint64_t)bufDK.length || qkvo_bytes > (uint64_t)bufDK.length - dk_offset ||
            dv_offset > (uint64_t)bufDV.length || qkvo_bytes > (uint64_t)bufDV.length - dv_offset ||
            (bufDBq && (dbq_offset > (uint64_t)bufDBq.length || db_bytes > (uint64_t)bufDBq.length - dbq_offset)) ||
            (bufDBk && (dbk_offset > (uint64_t)bufDBk.length || db_bytes > (uint64_t)bufDBk.length - dbk_offset)) ||
            (bufDBv && (dbv_offset > (uint64_t)bufDBv.length || db_bytes > (uint64_t)bufDBv.length - dbv_offset))) {
            snprintf(err_buf, err_cap, "causal attn bwd f16 MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLBuffer> bufD = ensure_scratch_attn_d(state, (size_t)lse_bytes);
        if (!bufD) {
            snprintf(err_buf, err_cap, "failed allocating scratchAttnD");
            return -3;
        }
        BOOL want_kv_bias = (bufDBk != nil || bufDBv != nil);
        BOOL want_q_bias = (bufDBq != nil);
        id<MTLBuffer> bufPartA = (want_kv_bias || want_q_bias)
            ? ensure_scratch_ln_partial_dg(state, (size_t)part_bytes)
            : bufD;
        id<MTLBuffer> bufPartB = want_kv_bias
            ? ensure_scratch_ln_partial_db(state, (size_t)part_bytes)
            : bufD;
        if (!bufPartA || !bufPartB) {
            snprintf(err_buf, err_cap, "failed allocating causal attn f16 bias partial scratch");
            return -3;
        }
        id<MTLComputePipelineState> pso_prep = state.pipelines[t4_attn_f16_fn_name("t4_causal_attn_bwd_prep", DH)];
        id<MTLComputePipelineState> pso_dkv = state.pipelines[t4_attn_f16_fn_name("t4_causal_attn_bwd_dkv", DH)];
        id<MTLComputePipelineState> pso_dq = state.pipelines[t4_attn_f16_fn_name("t4_causal_attn_bwd_dq", DH)];
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!pso_prep || !pso_dkv || !pso_dq || !cb) {
            snprintf(err_buf, err_cap, "missing causal attn bwd f16 pipeline or CB");
            return -4;
        }

        MetalT4AttnParams ap_prep = { B, T, H, DH, scale, o_is_f32 ? 1u : 0u };
        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_prep];
            [enc setBytes:&ap_prep length:sizeof(ap_prep) atIndex:0];
            [enc setBuffer:(o_is_f32 ? bufDO : bufO) offset:(NSUInteger)(o_is_f32 ? do_offset : o_offset) atIndex:1];
            [enc setBuffer:bufDO offset:(NSUInteger)do_offset atIndex:2];
            [enc setBuffer:bufD offset:0 atIndex:3];
            [enc setBuffer:(o_is_f32 ? bufO : bufD) offset:(NSUInteger)(o_is_f32 ? o_offset : 0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((T + 15) / 16, H, B)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        }
        NSUInteger bwd_tg = (DH == 16) ? 64 : ((DH == 32) ? 128 : 256);
        {
            MetalT4AttnParams ap_dkv = { B, T, H, DH, scale, want_kv_bias ? 1u : 0u };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_dkv];
            [enc setBytes:&ap_dkv length:sizeof(ap_dkv) atIndex:0];
            [enc setBuffer:bufQ offset:(NSUInteger)q_offset atIndex:1];
            [enc setBuffer:bufK offset:(NSUInteger)k_offset atIndex:2];
            [enc setBuffer:bufV offset:(NSUInteger)v_offset atIndex:3];
            [enc setBuffer:bufDO offset:(NSUInteger)do_offset atIndex:4];
            [enc setBuffer:bufLSE offset:(NSUInteger)lse_offset atIndex:5];
            [enc setBuffer:bufD offset:0 atIndex:6];
            [enc setBuffer:bufDK offset:(NSUInteger)dk_offset atIndex:7];
            [enc setBuffer:bufDV offset:(NSUInteger)dv_offset atIndex:8];
            [enc setBuffer:bufPartA offset:0 atIndex:9];
            [enc setBuffer:bufPartB offset:0 atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(n_blocks, H, B)
                threadsPerThreadgroup:MTLSizeMake(bwd_tg, 1, 1)];
            [enc endEncoding];
        }
        if (bufDBk) {
            encode_bias_finalize_f32(state, cb, (uint32_t)split_m64, D, bufPartA, bufDBk, dbk_offset);
        }
        if (bufDBv) {
            encode_bias_finalize_f32(state, cb, (uint32_t)split_m64, D, bufPartB, bufDBv, dbv_offset);
        }
        {
            MetalT4AttnParams ap_dq = { B, T, H, DH, scale, want_q_bias ? 1u : 0u };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_dq];
            [enc setBytes:&ap_dq length:sizeof(ap_dq) atIndex:0];
            [enc setBuffer:bufQ offset:(NSUInteger)q_offset atIndex:1];
            [enc setBuffer:bufK offset:(NSUInteger)k_offset atIndex:2];
            [enc setBuffer:bufV offset:(NSUInteger)v_offset atIndex:3];
            [enc setBuffer:bufDO offset:(NSUInteger)do_offset atIndex:4];
            [enc setBuffer:bufLSE offset:(NSUInteger)lse_offset atIndex:5];
            [enc setBuffer:bufD offset:0 atIndex:6];
            [enc setBuffer:bufDQ offset:(NSUInteger)dq_offset atIndex:7];
            [enc setBuffer:bufPartA offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_blocks, H, B)
                threadsPerThreadgroup:MTLSizeMake(bwd_tg, 1, 1)];
            [enc endEncoding];
        }
        if (bufDBq) {
            encode_bias_finalize_f32(state, cb, (uint32_t)split_m64, D, bufPartA, bufDBq, dbq_offset);
        }

        BellowsMetalTracePreCommit tinfo = {
            12, 0, 0, B, T, H, DH,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "causal_attn_bwd_f16", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_amp_linear_fwd_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t d_in,
    uint32_t d_out,
    int32_t x_is_f16,
    int32_t out_is_f16,
    int32_t has_bias,
    int32_t store_w_transposed,
    void *buf_x_ptr,
    uint64_t x_offset,
    void *buf_w_f32_ptr,
    uint64_t w_f32_offset,
    void *buf_bias_f32_ptr,
    uint64_t bias_offset,
    void *buf_w_f16_out_ptr,
    uint64_t w_f16_offset,
    void *buf_y_out_ptr,
    uint64_t y_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_x_ptr || !buf_w_f32_ptr || !buf_y_out_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for amp linear fwd");
        return -1;
    }
    if (has_bias && !buf_bias_f32_ptr) {
        snprintf(err_buf, err_cap, "null bias buffer when has_bias=1");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (M == 0 || d_in == 0 || d_out == 0) {
        snprintf(err_buf, err_cap, "amp linear dims must be > 0");
        return 1;
    }
    // MPSMatrixDescriptor Float16 requires 4-byte aligned rowBytes (even column counts) and 4-byte offsets.
    if ((d_in & 1) != 0 || (d_out & 1) != 0 ||
        (x_offset & 3) != 0 || (w_f32_offset & 3) != 0 || (y_offset & 3) != 0 ||
        (has_bias && (bias_offset & 3) != 0) ||
        (buf_w_f16_out_ptr && (w_f16_offset & 3) != 0)) {
        snprintf(err_buf, err_cap, "amp linear fwd requires even d_in/d_out and 4B aligned offsets");
        return 2;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        if (!MPSSupportsMTLDevice(state.device)) {
            snprintf(err_buf, err_cap, "MPS not supported");
            return 7;
        }
        id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)buf_x_ptr;
        id<MTLBuffer> bufWF32 = (__bridge id<MTLBuffer>)buf_w_f32_ptr;
        id<MTLBuffer> bufBias = has_bias ? (__bridge id<MTLBuffer>)buf_bias_f32_ptr : bufWF32;
        uint64_t eff_bias_off = has_bias ? bias_offset : w_f32_offset;
        id<MTLBuffer> bufWF16Out = buf_w_f16_out_ptr ? (__bridge id<MTLBuffer>)buf_w_f16_out_ptr : nil;
        id<MTLBuffer> bufY = (__bridge id<MTLBuffer>)buf_y_out_ptr;

        uint64_t dev_id = state.device.registryID;
        if (bufX.device.registryID != dev_id || bufWF32.device.registryID != dev_id ||
            bufBias.device.registryID != dev_id || bufY.device.registryID != dev_id ||
            (bufWF16Out && bufWF16Out.device.registryID != dev_id)) {
            snprintf(err_buf, err_cap, "amp linear fwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t x_elems = 0, w_elems = 0, y_elems = 0;
        uint64_t x_bytes = 0, w_f32_bytes = 0, w_f16_bytes = 0, y_bytes = 0, b_bytes = 0;
        uint64_t x_elem_b = x_is_f16 ? 2 : 4;
        uint64_t y_elem_b = out_is_f16 ? 2 : 4;
        if (!checked_mul_u64((uint64_t)M, (uint64_t)d_in, &x_elems) ||
            !checked_mul_u64((uint64_t)d_in, (uint64_t)d_out, &w_elems) ||
            !checked_mul_u64((uint64_t)M, (uint64_t)d_out, &y_elems) ||
            !checked_mul_u64(x_elems, x_elem_b, &x_bytes) ||
            !checked_mul_u64(w_elems, 4, &w_f32_bytes) ||
            !checked_mul_u64(w_elems, 2, &w_f16_bytes) ||
            !checked_mul_u64(y_elems, y_elem_b, &y_bytes) ||
            !checked_mul_u64((uint64_t)d_out, 4, &b_bytes)) {
            snprintf(err_buf, err_cap, "amp linear fwd byte size overflow");
            return 6;
        }
        if (x_offset > (uint64_t)bufX.length || x_bytes > (uint64_t)bufX.length - x_offset ||
            w_f32_offset > (uint64_t)bufWF32.length || w_f32_bytes > (uint64_t)bufWF32.length - w_f32_offset ||
            (has_bias && (bias_offset > (uint64_t)bufBias.length || b_bytes > (uint64_t)bufBias.length - bias_offset)) ||
            (bufWF16Out && (w_f16_offset > (uint64_t)bufWF16Out.length || w_f16_bytes > (uint64_t)bufWF16Out.length - w_f16_offset)) ||
            y_offset > (uint64_t)bufY.length || y_bytes > (uint64_t)bufY.length - y_offset) {
            snprintf(err_buf, err_cap, "amp linear fwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        // 1. Cast master weight W_f32 -> W_f16 (or transposed W_T_f16)
        id<MTLBuffer> bufWF16 = bufWF16Out;
        uint64_t eff_w_f16_off = bufWF16Out ? w_f16_offset : 0;
        if (!bufWF16) {
            bufWF16 = ensure_scratch_f16_b(state, (size_t)w_f16_bytes);
            if (!bufWF16) {
                snprintf(err_buf, err_cap, "failed allocating scratchF16B for W_f16");
                return -3;
            }
        }
        if (store_w_transposed) {
            MetalT4Matrix2DParams tp = { d_in, d_out };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:state.pipelines[@"t4_cast_transpose_f32_to_f16_w64"]];
            [enc setBytes:&tp length:sizeof(tp) atIndex:0];
            [enc setBuffer:bufWF32 offset:(NSUInteger)w_f32_offset atIndex:1];
            [enc setBuffer:bufWF16 offset:(NSUInteger)eff_w_f16_off atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((d_out + 31) / 32, (d_in + 31) / 32, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        } else {
            encode_t4_cast_f32_to_f16(state, cb, bufWF32, w_f32_offset, bufWF16, eff_w_f16_off, (uint32_t)w_elems);
        }

        // 2. Ensure X is FP16
        id<MTLBuffer> bufXF16 = bufX;
        uint64_t eff_x_off = x_offset;
        if (!x_is_f16) {
            bufXF16 = ensure_scratch_f16_a(state, (size_t)(x_elems * 2));
            if (!bufXF16) {
                snprintf(err_buf, err_cap, "failed allocating scratchF16A for X_f16");
                return -3;
            }
            eff_x_off = 0;
            encode_t4_cast_f32_to_f16(state, cb, bufX, x_offset, bufXF16, 0, (uint32_t)x_elems);
        }

        // 3. MPS_F16 GEMM (strict FP32 accumulation!)
        id<MTLBuffer> bufYMps = bufY;
        uint64_t eff_y_mps_off = y_offset;
        if (!out_is_f16) {
            bufYMps = ensure_scratch_f16_c(state, (size_t)(y_elems * 2));
            if (!bufYMps) {
                snprintf(err_buf, err_cap, "failed allocating scratchF16C for Y_f16");
                return -3;
            }
            eff_y_mps_off = 0;
        }

        BOOL tR = store_w_transposed ? YES : NO;
        NSUInteger wRows = tR ? d_out : d_in;
        NSUInteger wCols = tR ? d_in : d_out;
        MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                        columns:d_in
                                                                       rowBytes:(NSUInteger)d_in * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:wRows
                                                                        columns:wCols
                                                                       rowBytes:(NSUInteger)wCols * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                        columns:d_out
                                                                       rowBytes:(NSUInteger)d_out * 2
                                                                       dataType:MPSDataTypeFloat16];
        MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bufXF16 offset:(NSUInteger)eff_x_off descriptor:dA];
        MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bufWF16 offset:(NSUInteger)eff_w_f16_off descriptor:dB];
        MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bufYMps offset:(NSUInteger)eff_y_mps_off descriptor:dC];
        if (!mA || !mB || !mC) {
            snprintf(err_buf, err_cap, "failed creating AMP fwd MPSMatrix");
            return -2;
        }
        if (d_out > 3072) {
            // Avoid Apple MPS gfx906 >3072 output-column cliff (12.7 -> 20.3 TF/s) via disjoint N-tiling (beta=0).
            const uint32_t tileN = 2048;
            for (uint32_t n0 = 0; n0 < d_out; n0 += tileN) {
                uint32_t curN = (n0 + tileN <= d_out) ? tileN : (d_out - n0);
                NSUInteger rx = tR ? n0 : 0;
                NSUInteger ry = tR ? 0 : n0;
                MPSMatrixMultiplication *op = get_or_create_mps_op_origin(
                    state, NO, tR, M, curN, d_in, 0, 0, rx, ry, 0, n0
                );
                if (!op) {
                    snprintf(err_buf, err_cap, "failed creating tiled AMP fwd MPSMatrixMultiplication");
                    return -2;
                }
                [op encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
            }
        } else {
            MPSMatrixMultiplication *op = get_or_create_mps_op(state, NO, tR, M, d_out, d_in);
            if (!op) {
                snprintf(err_buf, err_cap, "failed creating AMP fwd MPSMatrixMultiplication");
                return -2;
            }
            [op encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        }

        // 4. Epilogue: add FP32 bias in-place (if out_f16) or cast + optional bias to FP32!
        if (out_is_f16) {
            if (has_bias) {
                uint32_t aligned = ((d_out & 3) == 0 && (y_offset & 7) == 0 && (bias_offset & 15) == 0) ? 1u : 0u;
                MetalT4BiasAddParams bp = { M, d_out, 1, aligned };
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:state.pipelines[@"t4_add_bias_f16_inplace_w64"]];
                [enc setBytes:&bp length:sizeof(bp) atIndex:0];
                [enc setBuffer:bufY offset:(NSUInteger)y_offset atIndex:1];
                [enc setBuffer:bufBias offset:(NSUInteger)eff_bias_off atIndex:2];
                uint64_t vecs = (y_elems + 3) / 4;
                [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 255) / 256), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }
        } else {
            uint32_t aligned = ((d_out & 3) == 0 && (y_offset & 15) == 0 && (!has_bias || (bias_offset & 15) == 0)) ? 1u : 0u;
            MetalT4BiasAddParams bp = { M, d_out, has_bias ? 1u : 0u, aligned };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:state.pipelines[@"t4_cast_bias_f16_to_f32_w64"]];
            [enc setBytes:&bp length:sizeof(bp) atIndex:0];
            [enc setBuffer:bufYMps offset:0 atIndex:1];
            [enc setBuffer:bufBias offset:(NSUInteger)eff_bias_off atIndex:2];
            [enc setBuffer:bufY offset:(NSUInteger)y_offset atIndex:3];
            uint64_t vecs = (y_elems + 3) / 4;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 255) / 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        BellowsMetalTracePreCommit tinfo = {
            13, store_w_transposed ? 1 : 0, out_is_f16 ? 1 : 0, M, d_out, d_in, 1,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "amp_linear_fwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_amp_linear_bwd_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t d_in,
    uint32_t d_out,
    int32_t x_is_f16,
    int32_t g_is_f16,
    int32_t dx_is_f16,
    int32_t w_is_transposed,
    void *buf_x_ptr,
    uint64_t x_offset,
    void *buf_w_f16_ptr,
    uint64_t w_f16_offset,
    void *buf_g_ptr,
    uint64_t g_offset,
    void *buf_dx_ptr,
    uint64_t dx_offset,
    void *buf_dw_f32_ptr,
    uint64_t dw_offset,
    void *buf_db_f32_ptr,
    uint64_t db_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_g_ptr) {
        snprintf(err_buf, err_cap, "null context or grad buffer for amp linear bwd");
        return -1;
    }
    if (buf_dx_ptr && !buf_w_f16_ptr) {
        snprintf(err_buf, err_cap, "null w_f16 buffer when computing dX");
        return -1;
    }
    if (buf_dw_f32_ptr && !buf_x_ptr) {
        snprintf(err_buf, err_cap, "null x buffer when computing dW");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (M == 0 || d_in == 0 || d_out == 0) {
        snprintf(err_buf, err_cap, "amp linear bwd dims must be > 0");
        return 1;
    }
    if ((d_in & 1) != 0 || (d_out & 1) != 0 || (g_offset & 3) != 0 ||
        (buf_x_ptr && (x_offset & 3) != 0) ||
        (buf_w_f16_ptr && (w_f16_offset & 3) != 0) ||
        (buf_dx_ptr && (dx_offset & 3) != 0) ||
        (buf_dw_f32_ptr && (dw_offset & 3) != 0) ||
        (buf_db_f32_ptr && (db_offset & 3) != 0)) {
        snprintf(err_buf, err_cap, "amp linear bwd requires even d_in/d_out and 4B aligned offsets");
        return 2;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        if (!MPSSupportsMTLDevice(state.device)) {
            snprintf(err_buf, err_cap, "MPS not supported");
            return 7;
        }
        id<MTLBuffer> bufG = (__bridge id<MTLBuffer>)buf_g_ptr;
        id<MTLBuffer> bufX = buf_x_ptr ? (__bridge id<MTLBuffer>)buf_x_ptr : nil;
        id<MTLBuffer> bufWF16 = buf_w_f16_ptr ? (__bridge id<MTLBuffer>)buf_w_f16_ptr : nil;
        id<MTLBuffer> bufDX = buf_dx_ptr ? (__bridge id<MTLBuffer>)buf_dx_ptr : nil;
        id<MTLBuffer> bufDW = buf_dw_f32_ptr ? (__bridge id<MTLBuffer>)buf_dw_f32_ptr : nil;
        id<MTLBuffer> bufDB = buf_db_f32_ptr ? (__bridge id<MTLBuffer>)buf_db_f32_ptr : nil;

        uint64_t dev_id = state.device.registryID;
        if (bufG.device.registryID != dev_id ||
            (bufX && bufX.device.registryID != dev_id) ||
            (bufWF16 && bufWF16.device.registryID != dev_id) ||
            (bufDX && bufDX.device.registryID != dev_id) ||
            (bufDW && bufDW.device.registryID != dev_id) ||
            (bufDB && bufDB.device.registryID != dev_id)) {
            snprintf(err_buf, err_cap, "amp linear bwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t x_elems = 0, w_elems = 0, g_elems = 0;
        uint64_t x_bytes = 0, w_f16_bytes = 0, g_bytes = 0, dx_bytes = 0, dw_bytes = 0, db_bytes = 0;
        if (!checked_mul_u64((uint64_t)M, (uint64_t)d_in, &x_elems) ||
            !checked_mul_u64((uint64_t)d_in, (uint64_t)d_out, &w_elems) ||
            !checked_mul_u64((uint64_t)M, (uint64_t)d_out, &g_elems) ||
            !checked_mul_u64(x_elems, x_is_f16 ? 2 : 4, &x_bytes) ||
            !checked_mul_u64(w_elems, 2, &w_f16_bytes) ||
            !checked_mul_u64(g_elems, g_is_f16 ? 2 : 4, &g_bytes) ||
            !checked_mul_u64(x_elems, dx_is_f16 ? 2 : 4, &dx_bytes) ||
            !checked_mul_u64(w_elems, 4, &dw_bytes) ||
            !checked_mul_u64((uint64_t)d_out, 4, &db_bytes)) {
            snprintf(err_buf, err_cap, "amp linear bwd byte size overflow");
            return 6;
        }
        if (g_offset > (uint64_t)bufG.length || g_bytes > (uint64_t)bufG.length - g_offset ||
            (bufX && (x_offset > (uint64_t)bufX.length || x_bytes > (uint64_t)bufX.length - x_offset)) ||
            (bufWF16 && (w_f16_offset > (uint64_t)bufWF16.length || w_f16_bytes > (uint64_t)bufWF16.length - w_f16_offset)) ||
            (bufDX && (dx_offset > (uint64_t)bufDX.length || dx_bytes > (uint64_t)bufDX.length - dx_offset)) ||
            (bufDW && (dw_offset > (uint64_t)bufDW.length || dw_bytes > (uint64_t)bufDW.length - dw_offset)) ||
            (bufDB && (db_offset > (uint64_t)bufDB.length || db_bytes > (uint64_t)bufDB.length - db_offset))) {
            snprintf(err_buf, err_cap, "amp linear bwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        // 1. Bias grad directly on input G (FP32 or FP16 -> strict FP32 accumulation)
        if (bufDB) {
            if (!g_is_f16) {
                uint32_t split_m = 1;
                int32_t rcb = validate_and_encode_bias_grad(
                    state, cb, M, d_out, buf_g_ptr, g_offset, buf_db_f32_ptr, db_offset,
                    &split_m, err_buf, err_cap
                );
                if (rcb != 0) return rcb;
            } else {
                int32_t rcb = encode_t4_bias_grad_f16(
                    state, cb, M, d_out, bufG, g_offset, bufDB, db_offset, err_buf, err_cap
                );
                if (rcb != 0) return rcb;
            }
        }

        // 2. Ensure G is FP16 for dX and dW
        id<MTLBuffer> bufGF16 = bufG;
        uint64_t eff_g_off = g_offset;
        if ((bufDX || bufDW) && !g_is_f16) {
            bufGF16 = ensure_scratch_f16_a(state, (size_t)(g_elems * 2));
            if (!bufGF16) {
                snprintf(err_buf, err_cap, "failed allocating scratchF16A for G_f16");
                return -3;
            }
            eff_g_off = 0;
            encode_t4_cast_f32_to_f16(state, cb, bufG, g_offset, bufGF16, 0, (uint32_t)g_elems);
        }

        // 3. dX = G_f16 @ W^T
        if (bufDX) {
            id<MTLBuffer> bufDXMps = bufDX;
            uint64_t eff_dx_off = dx_offset;
            if (!dx_is_f16) {
                bufDXMps = ensure_scratch_f16_c(state, (size_t)(x_elems * 2));
                if (!bufDXMps) {
                    snprintf(err_buf, err_cap, "failed allocating scratchF16C for dX_f16");
                    return -3;
                }
                eff_dx_off = 0;
            }
            // If W is stored transposed [d_out, d_in], then dX = G @ W_T (NN)!
            // If W is stored non-transposed [d_in, d_out], then dX = G @ W^T (NT)!
            BOOL tR = w_is_transposed ? NO : YES;
            NSUInteger wRows = w_is_transposed ? d_out : d_in;
            NSUInteger wCols = w_is_transposed ? d_in : d_out;
            MPSMatrixDescriptor *dG = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                            columns:d_out
                                                                           rowBytes:(NSUInteger)d_out * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dW = [MPSMatrixDescriptor matrixDescriptorWithRows:wRows
                                                                            columns:wCols
                                                                           rowBytes:(NSUInteger)wCols * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dDX = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                             columns:d_in
                                                                            rowBytes:(NSUInteger)d_in * 2
                                                                            dataType:MPSDataTypeFloat16];
            MPSMatrix *mG = [[MPSMatrix alloc] initWithBuffer:bufGF16 offset:(NSUInteger)eff_g_off descriptor:dG];
            MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:bufWF16 offset:(NSUInteger)w_f16_offset descriptor:dW];
            MPSMatrix *mDX = [[MPSMatrix alloc] initWithBuffer:bufDXMps offset:(NSUInteger)eff_dx_off descriptor:dDX];
            if (!mG || !mW || !mDX) {
                snprintf(err_buf, err_cap, "failed creating AMP dX MPSMatrix");
                return -2;
            }
            if (d_in > 3072) {
                // Avoid Apple MPS gfx906 >3072 output-column cliff (12.7 -> 20.3 TF/s) via disjoint N-tiling (beta=0).
                const uint32_t tileN = 2048;
                for (uint32_t n0 = 0; n0 < d_in; n0 += tileN) {
                    uint32_t curN = (n0 + tileN <= d_in) ? tileN : (d_in - n0);
                    NSUInteger rx = tR ? n0 : 0;
                    NSUInteger ry = tR ? 0 : n0;
                    MPSMatrixMultiplication *op = get_or_create_mps_op_origin(
                        state, NO, tR, M, curN, d_out, 0, 0, rx, ry, 0, n0
                    );
                    if (!op) {
                        snprintf(err_buf, err_cap, "failed creating tiled AMP dX MPSMatrixMultiplication");
                        return -2;
                    }
                    [op encodeToCommandBuffer:cb leftMatrix:mG rightMatrix:mW resultMatrix:mDX];
                }
            } else {
                MPSMatrixMultiplication *op = get_or_create_mps_op(state, NO, tR, M, d_in, d_out);
                if (!op) {
                    snprintf(err_buf, err_cap, "failed creating AMP dX MPSMatrixMultiplication");
                    return -2;
                }
                [op encodeToCommandBuffer:cb leftMatrix:mG rightMatrix:mW resultMatrix:mDX];
            }
            if (!dx_is_f16) {
                encode_t4_cast_f16_to_f32(state, cb, bufDXMps, 0, bufDX, dx_offset, (uint32_t)x_elems);
            }
        }

        // 4. dW = X_f16^T @ G_f16 -> FP32
        uint32_t dw_sk = 1;
        if (bufDW) {
            id<MTLBuffer> bufXF16 = bufX;
            uint64_t eff_x_off = x_offset;
            if (!x_is_f16) {
                bufXF16 = ensure_scratch_f16_b(state, (size_t)(x_elems * 2));
                if (!bufXF16) {
                    snprintf(err_buf, err_cap, "failed allocating scratchF16B for X_f16");
                    return -3;
                }
                eff_x_off = 0;
                encode_t4_cast_f32_to_f16(state, cb, bufX, x_offset, bufXF16, 0, (uint32_t)x_elems);
            }
            int32_t rcdw = encode_t4_dw_f16_to_f32(
                state, cb, M, d_in, d_out, bufXF16, eff_x_off, bufGF16, eff_g_off,
                bufDW, dw_offset, &dw_sk, err_buf, err_cap
            );
            if (rcdw != 0) return rcdw;
        }

        BellowsMetalTracePreCommit tinfo = {
            14, bufDX ? 1 : 0, bufDW ? 1 : 0, M, d_in, d_out, dw_sk,
            bufDB ? 1 : 0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "amp_linear_bwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_amp_qkv_fwd_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t D,
    int32_t has_bias,
    void *buf_x_f16_ptr,
    uint64_t x_offset,
    void *buf_wq_f32_ptr,
    uint64_t wq_offset,
    void *buf_wk_f32_ptr,
    uint64_t wk_offset,
    void *buf_wv_f32_ptr,
    uint64_t wv_offset,
    void *buf_bq_f32_ptr,
    uint64_t bq_offset,
    void *buf_bk_f32_ptr,
    uint64_t bk_offset,
    void *buf_bv_f32_ptr,
    uint64_t bv_offset,
    void *buf_wqkv_t_f16_ptr,
    uint64_t wqkv_offset,
    void *buf_q_f16_ptr,
    uint64_t q_offset,
    void *buf_k_f16_ptr,
    uint64_t k_offset,
    void *buf_v_f16_ptr,
    uint64_t v_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_x_f16_ptr || !buf_wq_f32_ptr || !buf_wk_f32_ptr || !buf_wv_f32_ptr ||
        !buf_q_f16_ptr || !buf_k_f16_ptr || !buf_v_f16_ptr) {
        snprintf(err_buf, err_cap, "null context or buffer for amp qkv fwd");
        return -1;
    }
    if (has_bias && (!buf_bq_f32_ptr || !buf_bk_f32_ptr || !buf_bv_f32_ptr)) {
        snprintf(err_buf, err_cap, "null bias buffer for amp qkv fwd");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (M == 0 || D == 0 || (D & 1) != 0 || D > (UINT32_MAX / 3)) {
        snprintf(err_buf, err_cap, "amp qkv fwd requires even D > 0");
        return 2;
    }
    if ((x_offset & 3) != 0 || (wq_offset & 3) != 0 || (wk_offset & 3) != 0 || (wv_offset & 3) != 0 ||
        (q_offset & 3) != 0 || (k_offset & 3) != 0 || (v_offset & 3) != 0 ||
        (buf_wqkv_t_f16_ptr && (wqkv_offset & 3) != 0) ||
        (has_bias && ((bq_offset & 3) != 0 || (bk_offset & 3) != 0 || (bv_offset & 3) != 0))) {
        snprintf(err_buf, err_cap, "amp qkv fwd requires 4B aligned offsets");
        return 2;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        if (!MPSSupportsMTLDevice(state.device)) {
            snprintf(err_buf, err_cap, "MPS not supported");
            return 7;
        }
        id<MTLBuffer> bufX = (__bridge id<MTLBuffer>)buf_x_f16_ptr;
        id<MTLBuffer> bufWq = (__bridge id<MTLBuffer>)buf_wq_f32_ptr;
        id<MTLBuffer> bufWk = (__bridge id<MTLBuffer>)buf_wk_f32_ptr;
        id<MTLBuffer> bufWv = (__bridge id<MTLBuffer>)buf_wv_f32_ptr;
        id<MTLBuffer> bufBq = has_bias ? (__bridge id<MTLBuffer>)buf_bq_f32_ptr : bufWq;
        id<MTLBuffer> bufBk = has_bias ? (__bridge id<MTLBuffer>)buf_bk_f32_ptr : bufWk;
        id<MTLBuffer> bufBv = has_bias ? (__bridge id<MTLBuffer>)buf_bv_f32_ptr : bufWv;
        uint64_t eff_bq = has_bias ? bq_offset : wq_offset;
        uint64_t eff_bk = has_bias ? bk_offset : wk_offset;
        uint64_t eff_bv = has_bias ? bv_offset : wv_offset;
        id<MTLBuffer> bufWqkvOut = buf_wqkv_t_f16_ptr ? (__bridge id<MTLBuffer>)buf_wqkv_t_f16_ptr : nil;
        id<MTLBuffer> bufQ = (__bridge id<MTLBuffer>)buf_q_f16_ptr;
        id<MTLBuffer> bufK = (__bridge id<MTLBuffer>)buf_k_f16_ptr;
        id<MTLBuffer> bufV = (__bridge id<MTLBuffer>)buf_v_f16_ptr;

        uint64_t dev_id = state.device.registryID;
        if (bufX.device.registryID != dev_id || bufWq.device.registryID != dev_id ||
            bufWk.device.registryID != dev_id || bufWv.device.registryID != dev_id ||
            bufBq.device.registryID != dev_id || bufBk.device.registryID != dev_id ||
            bufBv.device.registryID != dev_id || bufQ.device.registryID != dev_id ||
            bufK.device.registryID != dev_id || bufV.device.registryID != dev_id ||
            (bufWqkvOut && bufWqkvOut.device.registryID != dev_id)) {
            snprintf(err_buf, err_cap, "amp qkv fwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t md = 0, dd = 0, act_bytes = 0, w_bytes = 0, wqkv_bytes = 0, qkv_bytes = 0, b_bytes = 0;
        if (!checked_mul_u64((uint64_t)M, (uint64_t)D, &md) ||
            !checked_mul_u64((uint64_t)D, (uint64_t)D, &dd) ||
            !checked_mul_u64(md, 2, &act_bytes) ||
            !checked_mul_u64(dd, 4, &w_bytes) ||
            !checked_mul_u64(dd, 6, &wqkv_bytes) ||
            !checked_mul_u64(md, 6, &qkv_bytes) ||
            !checked_mul_u64((uint64_t)D, 4, &b_bytes)) {
            snprintf(err_buf, err_cap, "amp qkv fwd size overflow");
            return 6;
        }
        if (x_offset > (uint64_t)bufX.length || act_bytes > (uint64_t)bufX.length - x_offset ||
            wq_offset > (uint64_t)bufWq.length || w_bytes > (uint64_t)bufWq.length - wq_offset ||
            wk_offset > (uint64_t)bufWk.length || w_bytes > (uint64_t)bufWk.length - wk_offset ||
            wv_offset > (uint64_t)bufWv.length || w_bytes > (uint64_t)bufWv.length - wv_offset ||
            q_offset > (uint64_t)bufQ.length || act_bytes > (uint64_t)bufQ.length - q_offset ||
            k_offset > (uint64_t)bufK.length || act_bytes > (uint64_t)bufK.length - k_offset ||
            v_offset > (uint64_t)bufV.length || act_bytes > (uint64_t)bufV.length - v_offset ||
            (bufWqkvOut && (wqkv_offset > (uint64_t)bufWqkvOut.length || wqkv_bytes > (uint64_t)bufWqkvOut.length - wqkv_offset)) ||
            (has_bias && (bq_offset > (uint64_t)bufBq.length || b_bytes > (uint64_t)bufBq.length - bq_offset ||
                          bk_offset > (uint64_t)bufBk.length || b_bytes > (uint64_t)bufBk.length - bk_offset ||
                          bv_offset > (uint64_t)bufBv.length || b_bytes > (uint64_t)bufBv.length - bv_offset))) {
            snprintf(err_buf, err_cap, "amp qkv fwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLBuffer> bufWqkv = bufWqkvOut;
        uint64_t eff_wqkv_off = bufWqkvOut ? wqkv_offset : 0;
        if (!bufWqkv) {
            bufWqkv = ensure_scratch_f16_b(state, (size_t)wqkv_bytes);
            if (!bufWqkv) {
                snprintf(err_buf, err_cap, "failed allocating scratchF16B for W_qkv_T");
                return -3;
            }
        }
        id<MTLBuffer> bufQKV = ensure_scratch_f16_c(state, (size_t)qkv_bytes);
        if (!bufQKV) {
            snprintf(err_buf, err_cap, "failed allocating scratchF16C for QKV");
            return -3;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        // 1. Pack & transpose Wq/Wk/Wv -> W_qkv_T [3*D, D] FP16
        {
            MetalT4QkvParams qp = { M, D, has_bias ? 1u : 0u, 0 };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:state.pipelines[@"t4_pack_qkv_weights_t_w64"]];
            [enc setBytes:&qp length:sizeof(qp) atIndex:0];
            [enc setBuffer:bufWq offset:(NSUInteger)wq_offset atIndex:1];
            [enc setBuffer:bufWk offset:(NSUInteger)wk_offset atIndex:2];
            [enc setBuffer:bufWv offset:(NSUInteger)wv_offset atIndex:3];
            [enc setBuffer:bufWqkv offset:(NSUInteger)eff_wqkv_off atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((D + 31) / 32, (D + 31) / 32, 3)
                threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
            [enc endEncoding];
        }

        // 2. Single MPS_F16 NT GEMM: QKV [M, 3*D] = X [M, D] @ W_qkv_T [3*D, D]^T (21.2 TF/s!)
        {
            uint32_t d3 = 3 * D;
            MPSMatrixDescriptor *dA = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                            columns:D
                                                                           rowBytes:(NSUInteger)D * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dB = [MPSMatrixDescriptor matrixDescriptorWithRows:d3
                                                                            columns:D
                                                                           rowBytes:(NSUInteger)D * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dC = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                            columns:d3
                                                                           rowBytes:(NSUInteger)d3 * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrix *mA = [[MPSMatrix alloc] initWithBuffer:bufX offset:(NSUInteger)x_offset descriptor:dA];
            MPSMatrix *mB = [[MPSMatrix alloc] initWithBuffer:bufWqkv offset:(NSUInteger)eff_wqkv_off descriptor:dB];
            MPSMatrix *mC = [[MPSMatrix alloc] initWithBuffer:bufQKV offset:0 descriptor:dC];
            MPSMatrixMultiplication *op = get_or_create_mps_op(state, NO, YES, M, d3, D);
            if (!mA || !mB || !mC || !op) {
                snprintf(err_buf, err_cap, "failed creating AMP QKV fwd MPS op");
                return -2;
            }
            [op encodeToCommandBuffer:cb leftMatrix:mA rightMatrix:mB resultMatrix:mC];
        }

        // 3. Split QKV + add optional FP32 biases -> (Q, K, V) FP16
        {
            uint32_t aligned = ((D & 3) == 0 && (q_offset & 7) == 0 && (k_offset & 7) == 0 && (v_offset & 7) == 0 &&
                                (!has_bias || ((bq_offset & 15) == 0 && (bk_offset & 15) == 0 && (bv_offset & 15) == 0))) ? 1u : 0u;
            MetalT4QkvParams qp = { M, D, has_bias ? 1u : 0u, aligned };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:state.pipelines[@"t4_split_qkv_bias_f16_w64"]];
            [enc setBytes:&qp length:sizeof(qp) atIndex:0];
            [enc setBuffer:bufQKV offset:0 atIndex:1];
            [enc setBuffer:bufBq offset:(NSUInteger)eff_bq atIndex:2];
            [enc setBuffer:bufBk offset:(NSUInteger)eff_bk atIndex:3];
            [enc setBuffer:bufBv offset:(NSUInteger)eff_bv atIndex:4];
            [enc setBuffer:bufQ offset:(NSUInteger)q_offset atIndex:5];
            [enc setBuffer:bufK offset:(NSUInteger)k_offset atIndex:6];
            [enc setBuffer:bufV offset:(NSUInteger)v_offset atIndex:7];
            uint64_t vecs = (md + 3) / 4;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 255) / 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        BellowsMetalTracePreCommit tinfo = {
            15, has_bias ? 1 : 0, 0, M, 3 * D, D, 1,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "amp_qkv_fwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_amp_qkv_bwd_raw(
    void *ctx_ptr,
    uint32_t M,
    uint32_t D,
    void *buf_x_f16_ptr,
    uint64_t x_offset,
    void *buf_wqkv_t_f16_ptr,
    uint64_t wqkv_offset,
    void *buf_dq_f16_ptr,
    uint64_t dq_offset,
    void *buf_dk_f16_ptr,
    uint64_t dk_offset,
    void *buf_dv_f16_ptr,
    uint64_t dv_offset,
    void *buf_dx_f16_ptr,
    uint64_t dx_offset,
    void *buf_dwq_f32_ptr,
    uint64_t dwq_offset,
    void *buf_dwk_f32_ptr,
    uint64_t dwk_offset,
    void *buf_dwv_f32_ptr,
    uint64_t dwv_offset,
    void *buf_dbq_f32_ptr,
    uint64_t dbq_offset,
    void *buf_dbk_f32_ptr,
    uint64_t dbk_offset,
    void *buf_dbv_f32_ptr,
    uint64_t dbv_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !buf_dq_f16_ptr || !buf_dk_f16_ptr || !buf_dv_f16_ptr) {
        snprintf(err_buf, err_cap, "null context or dQ/dK/dV buffer for amp qkv bwd");
        return -1;
    }
    if (buf_dx_f16_ptr && !buf_wqkv_t_f16_ptr) {
        snprintf(err_buf, err_cap, "null wqkv_t buffer when computing dX");
        return -1;
    }
    if ((buf_dwq_f32_ptr || buf_dwk_f32_ptr || buf_dwv_f32_ptr) && !buf_x_f16_ptr) {
        snprintf(err_buf, err_cap, "null x_f16 buffer when computing dWq/dWk/dWv");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if (M == 0 || D == 0 || (D & 1) != 0 || D > (UINT32_MAX / 3)) {
        snprintf(err_buf, err_cap, "amp qkv bwd requires even D > 0");
        return 2;
    }
    if ((dq_offset & 3) != 0 || (dk_offset & 3) != 0 || (dv_offset & 3) != 0 ||
        (buf_x_f16_ptr && (x_offset & 3) != 0) ||
        (buf_wqkv_t_f16_ptr && (wqkv_offset & 3) != 0) ||
        (buf_dx_f16_ptr && (dx_offset & 3) != 0) ||
        (buf_dwq_f32_ptr && (dwq_offset & 3) != 0) ||
        (buf_dwk_f32_ptr && (dwk_offset & 3) != 0) ||
        (buf_dwv_f32_ptr && (dwv_offset & 3) != 0) ||
        (buf_dbq_f32_ptr && (dbq_offset & 3) != 0) ||
        (buf_dbk_f32_ptr && (dbk_offset & 3) != 0) ||
        (buf_dbv_f32_ptr && (dbv_offset & 3) != 0)) {
        snprintf(err_buf, err_cap, "amp qkv bwd requires 4B aligned offsets");
        return 2;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        if (!MPSSupportsMTLDevice(state.device)) {
            snprintf(err_buf, err_cap, "MPS not supported");
            return 7;
        }
        id<MTLBuffer> bufDQ = (__bridge id<MTLBuffer>)buf_dq_f16_ptr;
        id<MTLBuffer> bufDK = (__bridge id<MTLBuffer>)buf_dk_f16_ptr;
        id<MTLBuffer> bufDV = (__bridge id<MTLBuffer>)buf_dv_f16_ptr;
        id<MTLBuffer> bufX = buf_x_f16_ptr ? (__bridge id<MTLBuffer>)buf_x_f16_ptr : nil;
        id<MTLBuffer> bufWqkv = buf_wqkv_t_f16_ptr ? (__bridge id<MTLBuffer>)buf_wqkv_t_f16_ptr : nil;
        id<MTLBuffer> bufDX = buf_dx_f16_ptr ? (__bridge id<MTLBuffer>)buf_dx_f16_ptr : nil;
        id<MTLBuffer> bufDWq = buf_dwq_f32_ptr ? (__bridge id<MTLBuffer>)buf_dwq_f32_ptr : nil;
        id<MTLBuffer> bufDWk = buf_dwk_f32_ptr ? (__bridge id<MTLBuffer>)buf_dwk_f32_ptr : nil;
        id<MTLBuffer> bufDWv = buf_dwv_f32_ptr ? (__bridge id<MTLBuffer>)buf_dwv_f32_ptr : nil;
        id<MTLBuffer> bufDBq = buf_dbq_f32_ptr ? (__bridge id<MTLBuffer>)buf_dbq_f32_ptr : nil;
        id<MTLBuffer> bufDBk = buf_dbk_f32_ptr ? (__bridge id<MTLBuffer>)buf_dbk_f32_ptr : nil;
        id<MTLBuffer> bufDBv = buf_dbv_f32_ptr ? (__bridge id<MTLBuffer>)buf_dbv_f32_ptr : nil;

        uint64_t dev_id = state.device.registryID;
        if (bufDQ.device.registryID != dev_id || bufDK.device.registryID != dev_id ||
            bufDV.device.registryID != dev_id ||
            (bufX && bufX.device.registryID != dev_id) ||
            (bufWqkv && bufWqkv.device.registryID != dev_id) ||
            (bufDX && bufDX.device.registryID != dev_id) ||
            (bufDWq && bufDWq.device.registryID != dev_id) ||
            (bufDWk && bufDWk.device.registryID != dev_id) ||
            (bufDWv && bufDWv.device.registryID != dev_id) ||
            (bufDBq && bufDBq.device.registryID != dev_id) ||
            (bufDBk && bufDBk.device.registryID != dev_id) ||
            (bufDBv && bufDBv.device.registryID != dev_id)) {
            snprintf(err_buf, err_cap, "amp qkv bwd MTLBuffer device mismatch");
            return 5;
        }

        uint64_t md = 0, dd = 0, act_bytes = 0, w_bytes = 0, wqkv_bytes = 0, qkv_bytes = 0, b_bytes = 0;
        if (!checked_mul_u64((uint64_t)M, (uint64_t)D, &md) ||
            !checked_mul_u64((uint64_t)D, (uint64_t)D, &dd) ||
            !checked_mul_u64(md, 2, &act_bytes) ||
            !checked_mul_u64(dd, 4, &w_bytes) ||
            !checked_mul_u64(dd, 6, &wqkv_bytes) ||
            !checked_mul_u64(md, 6, &qkv_bytes) ||
            !checked_mul_u64((uint64_t)D, 4, &b_bytes)) {
            snprintf(err_buf, err_cap, "amp qkv bwd size overflow");
            return 6;
        }
        if (dq_offset > (uint64_t)bufDQ.length || act_bytes > (uint64_t)bufDQ.length - dq_offset ||
            dk_offset > (uint64_t)bufDK.length || act_bytes > (uint64_t)bufDK.length - dk_offset ||
            dv_offset > (uint64_t)bufDV.length || act_bytes > (uint64_t)bufDV.length - dv_offset ||
            (bufX && (x_offset > (uint64_t)bufX.length || act_bytes > (uint64_t)bufX.length - x_offset)) ||
            (bufWqkv && (wqkv_offset > (uint64_t)bufWqkv.length || wqkv_bytes > (uint64_t)bufWqkv.length - wqkv_offset)) ||
            (bufDX && (dx_offset > (uint64_t)bufDX.length || act_bytes > (uint64_t)bufDX.length - dx_offset)) ||
            (bufDWq && (dwq_offset > (uint64_t)bufDWq.length || w_bytes > (uint64_t)bufDWq.length - dwq_offset)) ||
            (bufDWk && (dwk_offset > (uint64_t)bufDWk.length || w_bytes > (uint64_t)bufDWk.length - dwk_offset)) ||
            (bufDWv && (dwv_offset > (uint64_t)bufDWv.length || w_bytes > (uint64_t)bufDWv.length - dwv_offset)) ||
            (bufDBq && (dbq_offset > (uint64_t)bufDBq.length || b_bytes > (uint64_t)bufDBq.length - dbq_offset)) ||
            (bufDBk && (dbk_offset > (uint64_t)bufDBk.length || b_bytes > (uint64_t)bufDBk.length - dbk_offset)) ||
            (bufDBv && (dbv_offset > (uint64_t)bufDBv.length || b_bytes > (uint64_t)bufDBv.length - dbv_offset))) {
            snprintf(err_buf, err_cap, "amp qkv bwd MTLBuffer bounds exceeded");
            return 6;
        }

        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!cb) {
            snprintf(err_buf, err_cap, "failed creating MTLCommandBuffer");
            return -4;
        }

        // 1. Single fused dX = dQKV [M, 3*D] @ W_qkv_T [3*D, D] (NN, 21.1 TF/s!)
        if (bufDX) {
            id<MTLBuffer> bufDQKV = ensure_scratch_f16_a(state, (size_t)qkv_bytes);
            if (!bufDQKV) {
                snprintf(err_buf, err_cap, "failed allocating scratchF16A for dQKV");
                return -3;
            }
            uint32_t aligned = ((D & 3) == 0 && (dq_offset & 7) == 0 && (dk_offset & 7) == 0 && (dv_offset & 7) == 0) ? 1u : 0u;
            MetalT4QkvParams qp = { M, D, 0, aligned };
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:state.pipelines[@"t4_concat_dqkv_f16_w64"]];
            [enc setBytes:&qp length:sizeof(qp) atIndex:0];
            [enc setBuffer:bufDQ offset:(NSUInteger)dq_offset atIndex:1];
            [enc setBuffer:bufDK offset:(NSUInteger)dk_offset atIndex:2];
            [enc setBuffer:bufDV offset:(NSUInteger)dv_offset atIndex:3];
            [enc setBuffer:bufDQKV offset:0 atIndex:4];
            uint64_t vecs = (md + 3) / 4;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((vecs + 255) / 256), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];

            uint32_t d3 = 3 * D;
            MPSMatrixDescriptor *dG = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                            columns:d3
                                                                           rowBytes:(NSUInteger)d3 * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dW = [MPSMatrixDescriptor matrixDescriptorWithRows:d3
                                                                            columns:D
                                                                           rowBytes:(NSUInteger)D * 2
                                                                           dataType:MPSDataTypeFloat16];
            MPSMatrixDescriptor *dDX = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                             columns:D
                                                                            rowBytes:(NSUInteger)D * 2
                                                                            dataType:MPSDataTypeFloat16];
            MPSMatrix *mG = [[MPSMatrix alloc] initWithBuffer:bufDQKV offset:0 descriptor:dG];
            MPSMatrix *mW = [[MPSMatrix alloc] initWithBuffer:bufWqkv offset:(NSUInteger)wqkv_offset descriptor:dW];
            MPSMatrix *mDX = [[MPSMatrix alloc] initWithBuffer:bufDX offset:(NSUInteger)dx_offset descriptor:dDX];
            MPSMatrixMultiplication *op = get_or_create_mps_op(state, NO, NO, M, D, d3);
            if (!mG || !mW || !mDX || !op) {
                snprintf(err_buf, err_cap, "failed creating AMP QKV dX MPS op");
                return -2;
            }
            [op encodeToCommandBuffer:cb leftMatrix:mG rightMatrix:mW resultMatrix:mDX];
        }

        // 2. Three batched Split-K MPS_F16 dW GEMMs -> FP32 (19.0 TF/s each!)
        uint32_t sk_out = 1;
        if (bufDWq) {
            int32_t rc = encode_t4_dw_f16_to_f32(state, cb, M, D, D, bufX, x_offset, bufDQ, dq_offset, bufDWq, dwq_offset, &sk_out, err_buf, err_cap);
            if (rc != 0) return rc;
        }
        if (bufDWk) {
            int32_t rc = encode_t4_dw_f16_to_f32(state, cb, M, D, D, bufX, x_offset, bufDK, dk_offset, bufDWk, dwk_offset, &sk_out, err_buf, err_cap);
            if (rc != 0) return rc;
        }
        if (bufDWv) {
            int32_t rc = encode_t4_dw_f16_to_f32(state, cb, M, D, D, bufX, x_offset, bufDV, dv_offset, bufDWv, dwv_offset, &sk_out, err_buf, err_cap);
            if (rc != 0) return rc;
        }

        // 3. Three FP16->FP32 bias grads
        if (bufDBq) {
            int32_t rc = encode_t4_bias_grad_f16(state, cb, M, D, bufDQ, dq_offset, bufDBq, dbq_offset, err_buf, err_cap);
            if (rc != 0) return rc;
        }
        if (bufDBk) {
            int32_t rc = encode_t4_bias_grad_f16(state, cb, M, D, bufDK, dk_offset, bufDBk, dbk_offset, err_buf, err_cap);
            if (rc != 0) return rc;
        }
        if (bufDBv) {
            int32_t rc = encode_t4_bias_grad_f16(state, cb, M, D, bufDV, dv_offset, bufDBv, dbv_offset, err_buf, err_cap);
            if (rc != 0) return rc;
        }

        BellowsMetalTracePreCommit tinfo = {
            16, bufDX ? 1 : 0, (bufDWq || bufDWk || bufDWv) ? 1 : 0, M, D, 3 * D, sk_out,
            (bufDBq || bufDBk || bufDBv) ? 1 : 0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "amp_qkv_bwd", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_global_sq_norm_raw(
    void *ctx_ptr,
    const BellowsRawSqNormOp *ops,
    size_t num_ops,
    float inv_scale,
    void *buf_out_ptr,
    uint64_t out_offset,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !ops || num_ops == 0 || !buf_out_ptr) {
        snprintf(err_buf, err_cap, "null context, ops, or output buffer for global sq norm");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }
    if ((out_offset & 3) != 0) {
        snprintf(err_buf, err_cap, "global sq norm output offset misaligned");
        return 4;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLBuffer> bufOut = (__bridge id<MTLBuffer>)buf_out_ptr;
        uint64_t dev_id = state.device.registryID;
        if (bufOut.device.registryID != dev_id) {
            snprintf(err_buf, err_cap, "global sq norm output MTLBuffer device mismatch");
            return 5;
        }
        if (out_offset > (uint64_t)bufOut.length || sizeof(float) > (uint64_t)bufOut.length - out_offset) {
            snprintf(err_buf, err_cap, "global sq norm output MTLBuffer bounds exceeded");
            return 6;
        }

        uint64_t total_partials = 0;
        uint64_t total_elems = 0;
        for (size_t i = 0; i < num_ops; ++i) {
            const BellowsRawSqNormOp *op = &ops[i];
            if (op->count == 0) continue;
            if (!op->buf_g_ptr) {
                snprintf(err_buf, err_cap, "null gradient buffer at op %zu", i);
                return -1;
            }
            if ((op->g_offset & 3) != 0) {
                snprintf(err_buf, err_cap, "misaligned gradient offset at op %zu", i);
                return 4;
            }
            id<MTLBuffer> bufG = (__bridge id<MTLBuffer>)op->buf_g_ptr;
            if (bufG.device.registryID != dev_id) {
                snprintf(err_buf, err_cap, "gradient MTLBuffer device mismatch at op %zu", i);
                return 5;
            }
            uint64_t g_bytes = (uint64_t)op->count * sizeof(float);
            if (op->g_offset > (uint64_t)bufG.length || g_bytes > (uint64_t)bufG.length - op->g_offset) {
                snprintf(err_buf, err_cap, "gradient MTLBuffer bounds exceeded at op %zu", i);
                return 6;
            }
            BOOL use_f4 = (op->count >= 4) && ((op->g_offset & 15) == 0);
            uint32_t work = use_f4 ? (op->count >> 2) : op->count;
            uint32_t groups = (work + 255u) / 256u;
            if (groups < 1u) groups = 1u;
            if (groups > 256u) groups = 256u;
            total_partials += groups;
            total_elems += op->count;
        }
        if (total_partials == 0 || total_partials > UINT32_MAX) {
            snprintf(err_buf, err_cap, "invalid total_partials=%llu for global sq norm",
                     (unsigned long long)total_partials);
            return 1;
        }

        id<MTLBuffer> bufPart = ensure_scratch_optim_partial(
            state, (size_t)(total_partials * sizeof(float))
        );
        if (!bufPart) {
            snprintf(err_buf, err_cap, "failed allocating scratchOptimPartial");
            return -3;
        }
        id<MTLComputePipelineState> pso_part = state.pipelines[@"t6_sq_norm_partial_f32_w64"];
        id<MTLComputePipelineState> pso_fin = state.pipelines[@"t6_sq_norm_finalize_f32_w64"];
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!pso_part || !pso_fin || !cb) {
            snprintf(err_buf, err_cap, "missing global sq norm pipeline or CB");
            return -4;
        }

        {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_part];
            [enc setBuffer:bufPart offset:0 atIndex:2];
            uint32_t part_off = 0;
            for (size_t i = 0; i < num_ops; ++i) {
                const BellowsRawSqNormOp *op = &ops[i];
                if (op->count == 0) continue;
                BOOL use_f4 = (op->count >= 4) && ((op->g_offset & 15) == 0);
                uint32_t work = use_f4 ? (op->count >> 2) : op->count;
                uint32_t groups = (work + 255u) / 256u;
                if (groups < 1u) groups = 1u;
                if (groups > 256u) groups = 256u;
                MetalT6SqNormParams gp = {
                    op->count, part_off, groups, use_f4 ? 1u : 0u, inv_scale
                };
                id<MTLBuffer> bufG = (__bridge id<MTLBuffer>)op->buf_g_ptr;
                [enc setBytes:&gp length:sizeof(gp) atIndex:0];
                [enc setBuffer:bufG offset:(NSUInteger)op->g_offset atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                part_off += groups;
            }
            [enc endEncoding];
        }
        {
            MetalT6SqNormFinParams fp = { (uint32_t)total_partials };
            id<MTLComputeCommandEncoder> fenc = [cb computeCommandEncoder];
            [fenc setComputePipelineState:pso_fin];
            [fenc setBytes:&fp length:sizeof(fp) atIndex:0];
            [fenc setBuffer:bufPart offset:0 atIndex:1];
            [fenc setBuffer:bufOut offset:(NSUInteger)out_offset atIndex:2];
            [fenc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [fenc endEncoding];
        }

        uint32_t elems_clamped = (total_elems > UINT32_MAX) ? UINT32_MAX : (uint32_t)total_elems;
        BellowsMetalTracePreCommit tinfo = {
            17, 0, 0, (uint32_t)num_ops, elems_clamped, (uint32_t)total_partials, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "metal_global_norm", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_adamw_multi_raw(
    void *ctx_ptr,
    const BellowsRawAdamWOp *ops,
    size_t num_ops,
    const BellowsRawAdamWHyper *hyper,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !ops || num_ops == 0 || !hyper) {
        snprintf(err_buf, err_cap, "null context, ops, or hyper for metal adamw");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        uint64_t dev_id = state.device.registryID;
        uint64_t total_elems = 0;

        for (size_t i = 0; i < num_ops; ++i) {
            const BellowsRawAdamWOp *op = &ops[i];
            if (op->count == 0) continue;
            if (!op->buf_w_in_ptr || !op->buf_g_in_ptr ||
                !op->buf_w_out_ptr || !op->buf_m1_out_ptr || !op->buf_m2_out_ptr) {
                snprintf(err_buf, err_cap, "null buffer in metal adamw op %zu", i);
                return -1;
            }
            if (op->first_step == 0 && (!op->buf_m1_in_ptr || !op->buf_m2_in_ptr)) {
                snprintf(err_buf, err_cap, "null m1/m2 input buffer when first_step=0 at op %zu", i);
                return -1;
            }
            if ((op->w_in_offset & 3) != 0 || (op->g_in_offset & 3) != 0 ||
                (op->w_out_offset & 3) != 0 || (op->m1_out_offset & 3) != 0 ||
                (op->m2_out_offset & 3) != 0 ||
                (op->first_step == 0 && ((op->m1_in_offset & 3) != 0 || (op->m2_in_offset & 3) != 0))) {
                snprintf(err_buf, err_cap, "misaligned buffer offset in metal adamw op %zu", i);
                return 4;
            }
            id<MTLBuffer> bWI = (__bridge id<MTLBuffer>)op->buf_w_in_ptr;
            id<MTLBuffer> bGI = (__bridge id<MTLBuffer>)op->buf_g_in_ptr;
            id<MTLBuffer> bWO = (__bridge id<MTLBuffer>)op->buf_w_out_ptr;
            id<MTLBuffer> bM1O = (__bridge id<MTLBuffer>)op->buf_m1_out_ptr;
            id<MTLBuffer> bM2O = (__bridge id<MTLBuffer>)op->buf_m2_out_ptr;
            id<MTLBuffer> bM1I = op->first_step ? bM1O : (__bridge id<MTLBuffer>)op->buf_m1_in_ptr;
            id<MTLBuffer> bM2I = op->first_step ? bM2O : (__bridge id<MTLBuffer>)op->buf_m2_in_ptr;
            uint64_t m1_in_off = op->first_step ? op->m1_out_offset : op->m1_in_offset;
            uint64_t m2_in_off = op->first_step ? op->m2_out_offset : op->m2_in_offset;

            if (bWI.device.registryID != dev_id || bGI.device.registryID != dev_id ||
                bWO.device.registryID != dev_id || bM1O.device.registryID != dev_id ||
                bM2O.device.registryID != dev_id || bM1I.device.registryID != dev_id ||
                bM2I.device.registryID != dev_id) {
                snprintf(err_buf, err_cap, "MTLBuffer device mismatch in metal adamw op %zu", i);
                return 5;
            }
            uint64_t bytes = (uint64_t)op->count * sizeof(float);
            if (op->w_in_offset > (uint64_t)bWI.length || bytes > (uint64_t)bWI.length - op->w_in_offset ||
                op->g_in_offset > (uint64_t)bGI.length || bytes > (uint64_t)bGI.length - op->g_in_offset ||
                op->w_out_offset > (uint64_t)bWO.length || bytes > (uint64_t)bWO.length - op->w_out_offset ||
                op->m1_out_offset > (uint64_t)bM1O.length || bytes > (uint64_t)bM1O.length - op->m1_out_offset ||
                op->m2_out_offset > (uint64_t)bM2O.length || bytes > (uint64_t)bM2O.length - op->m2_out_offset ||
                m1_in_off > (uint64_t)bM1I.length || bytes > (uint64_t)bM1I.length - m1_in_off ||
                m2_in_off > (uint64_t)bM2I.length || bytes > (uint64_t)bM2I.length - m2_in_off) {
                snprintf(err_buf, err_cap, "MTLBuffer bounds exceeded in metal adamw op %zu", i);
                return 6;
            }
            total_elems += op->count;
        }

        id<MTLComputePipelineState> pso = state.pipelines[@"t6_adamw_step_f32_w64"];
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!pso || !cb) {
            snprintf(err_buf, err_cap, "missing metal adamw pipeline or CB");
            return -4;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (size_t i = 0; i < num_ops; ++i) {
            const BellowsRawAdamWOp *op = &ops[i];
            if (op->count == 0) continue;
            id<MTLBuffer> bWI = (__bridge id<MTLBuffer>)op->buf_w_in_ptr;
            id<MTLBuffer> bGI = (__bridge id<MTLBuffer>)op->buf_g_in_ptr;
            id<MTLBuffer> bWO = (__bridge id<MTLBuffer>)op->buf_w_out_ptr;
            id<MTLBuffer> bM1O = (__bridge id<MTLBuffer>)op->buf_m1_out_ptr;
            id<MTLBuffer> bM2O = (__bridge id<MTLBuffer>)op->buf_m2_out_ptr;
            id<MTLBuffer> bM1I = op->first_step ? bM1O : (__bridge id<MTLBuffer>)op->buf_m1_in_ptr;
            id<MTLBuffer> bM2I = op->first_step ? bM2O : (__bridge id<MTLBuffer>)op->buf_m2_in_ptr;
            uint64_t m1_in_off = op->first_step ? op->m1_out_offset : op->m1_in_offset;
            uint64_t m2_in_off = op->first_step ? op->m2_out_offset : op->m2_in_offset;

            BOOL use_f4 = (op->count >= 4) &&
                          ((op->w_in_offset & 15) == 0) && ((op->g_in_offset & 15) == 0) &&
                          ((op->w_out_offset & 15) == 0) && ((op->m1_out_offset & 15) == 0) &&
                          ((op->m2_out_offset & 15) == 0) &&
                          ((m1_in_off & 15) == 0) && ((m2_in_off & 15) == 0);
            uint32_t work = use_f4 ? (op->count >> 2) : op->count;
            uint32_t groups = (work + 255u) / 256u;
            if (groups < 1u) groups = 1u;
            if (groups > 65535u) groups = 65535u;

            MetalT6AdamWParams ap = {
                op->count,
                op->first_step ? 1u : 0u,
                use_f4 ? 1u : 0u,
                hyper->lr,
                hyper->beta1,
                hyper->beta2,
                hyper->one_minus_beta1,
                hyper->one_minus_beta2,
                hyper->inv_bias_corr1,
                hyper->inv_bias_corr2,
                hyper->eps,
                op->wd_factor,
                hyper->grad_scale
            };
            [enc setBytes:&ap length:sizeof(ap) atIndex:0];
            [enc setBuffer:bWI offset:(NSUInteger)op->w_in_offset atIndex:1];
            [enc setBuffer:bGI offset:(NSUInteger)op->g_in_offset atIndex:2];
            [enc setBuffer:bM1I offset:(NSUInteger)m1_in_off atIndex:3];
            [enc setBuffer:bM2I offset:(NSUInteger)m2_in_off atIndex:4];
            [enc setBuffer:bWO offset:(NSUInteger)op->w_out_offset atIndex:5];
            [enc setBuffer:bM1O offset:(NSUInteger)op->m1_out_offset atIndex:6];
            [enc setBuffer:bM2O offset:(NSUInteger)op->m2_out_offset atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];

        uint32_t elems_clamped = (total_elems > UINT32_MAX) ? UINT32_MAX : (uint32_t)total_elems;
        BellowsMetalTracePreCommit tinfo = {
            18, 0, 0, (uint32_t)num_ops, elems_clamped, 0, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "metal_adamw", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_exec_grad_accum_multi_raw(
    void *ctx_ptr,
    const BellowsRawGradAccumOp *ops,
    size_t num_ops,
    int32_t wait_until_completed,
    BellowsCompletionFn on_complete,
    void *on_complete_ctx,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr || !ops || num_ops == 0) {
        snprintf(err_buf, err_cap, "null context or ops for metal grad accum");
        return -1;
    }
    if (wait_until_completed != 0 && on_complete != NULL) {
        snprintf(err_buf, err_cap, "on_complete cannot combine with wait_until_completed");
        return 1;
    }

    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        uint64_t dev_id = state.device.registryID;
        uint64_t total_elems = 0;

        for (size_t i = 0; i < num_ops; ++i) {
            const BellowsRawGradAccumOp *op = &ops[i];
            if (op->count == 0) continue;
            if (!op->buf_a_ptr || !op->buf_b_ptr || !op->buf_out_ptr) {
                snprintf(err_buf, err_cap, "null buffer in metal grad accum op %zu", i);
                return -1;
            }
            if ((op->a_offset & 3) != 0 || (op->b_offset & 3) != 0 || (op->out_offset & 3) != 0) {
                snprintf(err_buf, err_cap, "misaligned offset in metal grad accum op %zu", i);
                return 4;
            }
            id<MTLBuffer> bA = (__bridge id<MTLBuffer>)op->buf_a_ptr;
            id<MTLBuffer> bB = (__bridge id<MTLBuffer>)op->buf_b_ptr;
            id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)op->buf_out_ptr;
            if (bA.device.registryID != dev_id || bB.device.registryID != dev_id ||
                bOut.device.registryID != dev_id) {
                snprintf(err_buf, err_cap, "MTLBuffer device mismatch in metal grad accum op %zu", i);
                return 5;
            }
            uint64_t bytes = (uint64_t)op->count * sizeof(float);
            if (op->a_offset > (uint64_t)bA.length || bytes > (uint64_t)bA.length - op->a_offset ||
                op->b_offset > (uint64_t)bB.length || bytes > (uint64_t)bB.length - op->b_offset ||
                op->out_offset > (uint64_t)bOut.length || bytes > (uint64_t)bOut.length - op->out_offset) {
                snprintf(err_buf, err_cap, "MTLBuffer bounds exceeded in metal grad accum op %zu", i);
                return 6;
            }
            total_elems += op->count;
        }

        id<MTLComputePipelineState> pso = state.pipelines[@"t6_grad_accum_add_f32_w64"];
        id<MTLCommandBuffer> cb = [state.queue commandBuffer];
        if (!pso || !cb) {
            snprintf(err_buf, err_cap, "missing metal grad accum pipeline or CB");
            return -4;
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        for (size_t i = 0; i < num_ops; ++i) {
            const BellowsRawGradAccumOp *op = &ops[i];
            if (op->count == 0) continue;
            BOOL use_f4 = (op->count >= 4) &&
                          ((op->a_offset & 15) == 0) &&
                          ((op->b_offset & 15) == 0) &&
                          ((op->out_offset & 15) == 0);
            uint32_t work = use_f4 ? (op->count >> 2) : op->count;
            uint32_t groups = (work + 255u) / 256u;
            if (groups < 1u) groups = 1u;
            if (groups > 65535u) groups = 65535u;
            MetalT6GradAccumParams gp = { op->count, use_f4 ? 1u : 0u };
            id<MTLBuffer> bA = (__bridge id<MTLBuffer>)op->buf_a_ptr;
            id<MTLBuffer> bB = (__bridge id<MTLBuffer>)op->buf_b_ptr;
            id<MTLBuffer> bOut = (__bridge id<MTLBuffer>)op->buf_out_ptr;
            [enc setBytes:&gp length:sizeof(gp) atIndex:0];
            [enc setBuffer:bA offset:(NSUInteger)op->a_offset atIndex:1];
            [enc setBuffer:bB offset:(NSUInteger)op->b_offset atIndex:2];
            [enc setBuffer:bOut offset:(NSUInteger)op->out_offset atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];

        uint32_t elems_clamped = (total_elems > UINT32_MAX) ? UINT32_MAX : (uint32_t)total_elems;
        BellowsMetalTracePreCommit tinfo = {
            19, 0, 0, (uint32_t)num_ops, elems_clamped, 0, 0,
            0, 0, 0, 0, 0, 0,
            0.0
        };
        return commit_and_track_cb(
            state, cb, &tinfo, wait_until_completed, on_complete, on_complete_ctx,
            "metal_grad_accum", err_buf, err_cap
        );
    }
}

int32_t bellows_metal_wait_last_cb(
    void *ctx_ptr,
    char *err_buf,
    size_t err_cap
) {
    if (!ctx_ptr) {
        return 0;
    }
    @autoreleasepool {
        BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
        id<MTLCommandBuffer> cb = nil;
        @synchronized(state) {
            cb = state.lastSubmittedCb;
            state.lastSubmittedCb = nil;
        }
        if (!cb) {
            return 0;
        }
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            snprintf(err_buf, err_cap, "Metal command buffer error: %s",
                     cb.error ? [[cb.error localizedDescription] UTF8String] : "unknown");
            return -1;
        }
        return 0;
    }
}

uint64_t bellows_metal_async_error_count(void *ctx_ptr) {
    if (!ctx_ptr) {
        return 0;
    }
    BellowsMetalState *state = (__bridge BellowsMetalState *)ctx_ptr;
    @synchronized(state) {
        return state.asyncErrorCount;
    }
}

typedef struct {
    uint64_t start;
    uint64_t end;
} BellowsByteRange;

@interface BellowsInitRangeTracker : NSObject {
@public
    BellowsByteRange *ranges;
    size_t count;
    size_t capacity;
}
@end

@implementation BellowsInitRangeTracker
- (void)dealloc {
    if (ranges) {
        free(ranges);
        ranges = NULL;
    }
}
@end

static char kBellowsInitRangesKey = 0;

int32_t bellows_metal_buffer_range_is_init(
    void *buf_ptr,
    uint64_t offset,
    uint64_t len
) {
    if (!buf_ptr || len == 0) {
        return 1;
    }
    if (len > UINT64_MAX - offset) {
        return 0;
    }
    uint64_t end = offset + len;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
        BellowsInitRangeTracker *tracker =
            objc_getAssociatedObject(buf, &kBellowsInitRangesKey);
        if (!tracker || tracker->count == 0) {
            return 0;
        }
        for (size_t i = 0; i < tracker->count; ++i) {
            BellowsByteRange r = tracker->ranges[i];
            if (r.start <= offset && r.end >= end) {
                return 1;
            }
            if (r.start > offset) {
                break;
            }
        }
        return 0;
    }
}

void bellows_metal_buffer_mark_range_init(
    void *buf_ptr,
    uint64_t offset,
    uint64_t len
) {
    if (!buf_ptr || len == 0 || len > UINT64_MAX - offset) {
        return;
    }
    uint64_t new_start = offset;
    uint64_t new_end = offset + len;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
        BellowsInitRangeTracker *tracker =
            objc_getAssociatedObject(buf, &kBellowsInitRangesKey);
        if (!tracker) {
            tracker = [[BellowsInitRangeTracker alloc] init];
            tracker->capacity = 8;
            tracker->ranges = (BellowsByteRange *)malloc(tracker->capacity * sizeof(BellowsByteRange));
            tracker->count = 0;
            objc_setAssociatedObject(
                buf,
                &kBellowsInitRangesKey,
                tracker,
                OBJC_ASSOCIATION_RETAIN_NONATOMIC
            );
        }
        if (!tracker->ranges) {
            return;
        }
        // Insert [new_start, new_end) keeping sorted non-overlapping coalesced intervals.
        size_t i = 0;
        while (i < tracker->count && tracker->ranges[i].end < new_start) {
            ++i;
        }
        size_t merge_start = i;
        while (i < tracker->count && tracker->ranges[i].start <= new_end) {
            if (tracker->ranges[i].start < new_start) new_start = tracker->ranges[i].start;
            if (tracker->ranges[i].end > new_end) new_end = tracker->ranges[i].end;
            ++i;
        }
        size_t merge_end = i;
        size_t removed = merge_end - merge_start;
        if (removed == 0) {
            if (tracker->count == tracker->capacity) {
                size_t new_cap = tracker->capacity * 2;
                BellowsByteRange *nr = (BellowsByteRange *)realloc(
                    tracker->ranges, new_cap * sizeof(BellowsByteRange));
                if (!nr) return;
                tracker->ranges = nr;
                tracker->capacity = new_cap;
            }
            memmove(
                &tracker->ranges[merge_start + 1],
                &tracker->ranges[merge_start],
                (tracker->count - merge_start) * sizeof(BellowsByteRange)
            );
            tracker->ranges[merge_start].start = new_start;
            tracker->ranges[merge_start].end = new_end;
            tracker->count += 1;
        } else {
            tracker->ranges[merge_start].start = new_start;
            tracker->ranges[merge_start].end = new_end;
            size_t tail = tracker->count - merge_end;
            if (tail > 0 && removed > 1) {
                memmove(
                    &tracker->ranges[merge_start + 1],
                    &tracker->ranges[merge_end],
                    tail * sizeof(BellowsByteRange)
                );
            }
            tracker->count -= (removed - 1);
        }
    }
}
