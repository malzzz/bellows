#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

@interface BellowsMetalState : NSObject
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLCommandQueue> queue;
@property (nonatomic, strong) NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines;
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
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    id<MTLComputePipelineState> pso = state.pipelines[@"transpose_f32_2d"];
    MetalTransposeParams tp = { rows, cols, ld_in, ld_out };
    [enc setComputePipelineState:pso];
    [enc setBytes:&tp length:sizeof(tp) atIndex:0];
    [enc setBuffer:src offset:0 atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    MTLSize tg = MTLSizeMake(32, 8, 1);
    MTLSize grid = MTLSizeMake((cols + 31) / 32, (rows + 31) / 32, 1);
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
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
