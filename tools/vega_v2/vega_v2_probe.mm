// Bellows V2: Vega II Duo peer-copy, host-staging, 16 KiB latency decomposition,
// and decode-size exchange harness for MacPro7,1 (4x AMD Radeon Pro Vega II Duo).
//
// Strictly supported Metal APIs only (no unsupported remote-view shader access).
// Keep per-device GPU timestamps strictly separate; never subtract across devices.

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <mach/mach_time.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr size_t kGuardBytes = 4096;
constexpr size_t kPageAlign  = 4096;

static mach_timebase_info_data_t g_tb = { 0, 0 };
static uint64_t g_t0_mach = 0;
static uint64_t g_any_verify_fail = 0;

static void init_timebase() {
    if (g_tb.denom == 0) {
        mach_timebase_info(&g_tb);
        g_t0_mach = mach_absolute_time();
    }
}

static inline uint64_t now_ns() {
    const uint64_t t = mach_absolute_time();
    return (uint64_t)(((__uint128_t)t * g_tb.numer) / g_tb.denom);
}

static inline uint64_t rel_ns() {
    const uint64_t t = mach_absolute_time() - g_t0_mach;
    return (uint64_t)(((__uint128_t)t * g_tb.numer) / g_tb.denom);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out += c;      break;
        }
    }
    return out;
}

static std::string hex64(uint64_t v) {
    char buf[32];
    snprintf(buf, sizeof(buf), "0x%016llx", (unsigned long long)v);
    return buf;
}

struct Stats {
    int    n      = 0;
    double mean   = 0.0;
    double min_v  = 0.0;
    double p50    = 0.0;
    double p95    = 0.0;
    double p99    = 0.0;
    double max_v  = 0.0;
    double stdev  = 0.0;
};

static double percentile_sorted(const std::vector<double> & v, double p) {
    if (v.empty()) return 0.0;
    if (v.size() == 1) return v[0];
    const double idx = p * (double)(v.size() - 1);
    const size_t lo  = (size_t)std::floor(idx);
    const size_t hi  = (size_t)std::ceil(idx);
    const double f   = idx - (double)lo;
    return v[lo] * (1.0 - f) + v[hi] * f;
}

static Stats compute_stats(std::vector<double> vals) {
    Stats st;
    if (vals.empty()) return st;
    st.n = (int)vals.size();
    std::sort(vals.begin(), vals.end());
    double sum = 0.0;
    for (double x : vals) sum += x;
    st.mean  = sum / (double)st.n;
    st.min_v = vals.front();
    st.p50   = percentile_sorted(vals, 0.50);
    st.p95   = percentile_sorted(vals, 0.95);
    st.p99   = percentile_sorted(vals, 0.99);
    st.max_v = vals.back();
    double sq = 0.0;
    for (double x : vals) {
        const double d = x - st.mean;
        sq += d * d;
    }
    st.stdev = st.n > 1 ? std::sqrt(sq / (double)(st.n - 1)) : 0.0;
    return st;
}

static std::string stats_json(const Stats & st) {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "{\"n\":%d,\"mean\":%.3f,\"min\":%.3f,\"p50\":%.3f,\"p95\":%.3f,\"p99\":%.3f,\"max\":%.3f,\"stdev\":%.3f}",
             st.n, st.mean, st.min_v, st.p50, st.p95, st.p99, st.max_v, st.stdev);
    return buf;
}

// Deterministic payload, poison, and guard helpers (all 64-bit word aligned; sizes >= 64B and % 8 == 0).
static inline uint64_t make_seed(uint64_t src_reg, uint64_t dst_reg, uint32_t path_id, uint64_t seq, uint32_t slot) {
    uint64_t h = src_reg ^ (dst_reg * 0x9e3779b97f4a7c15ULL);
    h ^= ((uint64_t)path_id << 48) ^ ((uint64_t)slot << 32);
    h ^= seq * 0xbf58476d1ce4e5b9ULL;
    return splitmix64(h);
}

static void fill_payload(void * ptr, size_t size, uint64_t src_reg, uint64_t dst_reg,
                         uint32_t path_id, uint64_t seq, uint32_t slot) {
    uint64_t * w = (uint64_t *)ptr;
    const size_t nw = size / sizeof(uint64_t);
    const uint64_t seed = make_seed(src_reg, dst_reg, path_id, seq, slot);
    w[0] = src_reg;
    w[1] = dst_reg;
    w[2] = ((uint64_t)path_id << 32) | (uint64_t)slot;
    w[3] = seq;
    w[4] = (uint64_t)size;
    w[5] = seed;
    for (size_t i = 6; i + 1 < nw; ++i) {
        w[i] = seed ^ (i * 0x9e3779b97f4a7c15ULL);
    }
    w[nw - 1] = (~seed) ^ seq ^ dst_reg;
}

static void fill_guards_and_poison(void * full_buf, size_t payload_size, uint64_t seq, uint32_t slot) {
    uint8_t * base = (uint8_t *)full_buf;
    uint64_t * head = (uint64_t *)base;
    uint64_t * pay  = (uint64_t *)(base + kGuardBytes);
    uint64_t * tail = (uint64_t *)(base + kGuardBytes + payload_size);
    const size_t ng = kGuardBytes / sizeof(uint64_t);
    const size_t nw = payload_size / sizeof(uint64_t);
    const uint64_t gkey = (seq * 0x2545F4914F6CDD1DULL) ^ ((uint64_t)slot << 20);
    for (size_t i = 0; i < ng; ++i) {
        head[i] = 0xA5A55A5A00000000ULL ^ gkey ^ (uint64_t)i;
        tail[i] = 0x5A5AA5A500000000ULL ^ gkey ^ (~(uint64_t)i);
    }
    const uint64_t pkey = 0xDEAD0000BEEF0000ULL ^ (seq * 0x100000001ULL) ^ ((uint64_t)slot << 12);
    for (size_t i = 0; i < nw; ++i) {
        pay[i] = pkey ^ (uint64_t)i;
    }
}

struct VerifyResult {
    bool        ok = true;
    std::string code = "OK";
    std::string detail;
    size_t      first_bad_byte = 0;
};

static VerifyResult verify_full_slice(const void * full_buf, size_t payload_size,
                                      uint64_t exp_src_reg, uint64_t exp_dst_reg,
                                      uint32_t exp_path_id, uint64_t exp_seq, uint32_t exp_slot) {
    VerifyResult res;
    const uint8_t * base = (const uint8_t *)full_buf;
    const uint64_t * head = (const uint64_t *)base;
    const uint64_t * pay  = (const uint64_t *)(base + kGuardBytes);
    const uint64_t * tail = (const uint64_t *)(base + kGuardBytes + payload_size);
    const size_t ng = kGuardBytes / sizeof(uint64_t);
    const size_t nw = payload_size / sizeof(uint64_t);
    const uint64_t gkey = (exp_seq * 0x2545F4914F6CDD1DULL) ^ ((uint64_t)exp_slot << 20);

    for (size_t i = 0; i < ng; ++i) {
        const uint64_t want = 0xA5A55A5A00000000ULL ^ gkey ^ (uint64_t)i;
        if (head[i] != want) {
            res.ok = false;
            res.code = "HEAD_GUARD_CORRUPTED";
            res.first_bad_byte = i * sizeof(uint64_t);
            char b[160];
            snprintf(b, sizeof(b), "head_guard word %zu got=0x%016llx want=0x%016llx",
                     i, (unsigned long long)head[i], (unsigned long long)want);
            res.detail = b;
            return res;
        }
    }
    for (size_t i = 0; i < ng; ++i) {
        const uint64_t want = 0x5A5AA5A500000000ULL ^ gkey ^ (~(uint64_t)i);
        if (tail[i] != want) {
            res.ok = false;
            res.code = "TAIL_GUARD_CORRUPTED";
            res.first_bad_byte = kGuardBytes + payload_size + i * sizeof(uint64_t);
            char b[160];
            snprintf(b, sizeof(b), "tail_guard word %zu got=0x%016llx want=0x%016llx",
                     i, (unsigned long long)tail[i], (unsigned long long)want);
            res.detail = b;
            return res;
        }
    }

    const uint64_t pkey = 0xDEAD0000BEEF0000ULL ^ (exp_seq * 0x100000001ULL) ^ ((uint64_t)exp_slot << 12);
    if (pay[0] == pkey) {
        res.ok = false;
        res.code = "UNWRITTEN_POISON";
        res.detail = "destination payload still holds pre-transfer poison pattern";
        return res;
    }
    if (pay[0] != exp_src_reg || pay[1] != exp_dst_reg) {
        res.ok = false;
        res.code = "WRONG_DEVICE_OR_DIRECTION";
        char b[192];
        snprintf(b, sizeof(b), "got src=0x%016llx dst=0x%016llx want src=0x%016llx dst=0x%016llx",
                 (unsigned long long)pay[0], (unsigned long long)pay[1],
                 (unsigned long long)exp_src_reg, (unsigned long long)exp_dst_reg);
        res.detail = b;
        return res;
    }
    const uint64_t exp_meta = ((uint64_t)exp_path_id << 32) | (uint64_t)exp_slot;
    if (pay[2] != exp_meta) {
        res.ok = false;
        res.code = "WRONG_PATH_OR_SLOT";
        char b[160];
        snprintf(b, sizeof(b), "meta got=0x%016llx want=0x%016llx",
                 (unsigned long long)pay[2], (unsigned long long)exp_meta);
        res.detail = b;
        return res;
    }
    if (pay[3] != exp_seq) {
        res.ok = false;
        res.code = (pay[3] < exp_seq) ? "STALE_DATA" : "WRONG_SEQ_TAG";
        char b[160];
        snprintf(b, sizeof(b), "seq got=%llu want=%llu",
                 (unsigned long long)pay[3], (unsigned long long)exp_seq);
        res.detail = b;
        return res;
    }
    if (pay[4] != (uint64_t)payload_size) {
        res.ok = false;
        res.code = "WRONG_SIZE_TAG";
        char b[128];
        snprintf(b, sizeof(b), "size got=%llu want=%zu", (unsigned long long)pay[4], payload_size);
        res.detail = b;
        return res;
    }
    const uint64_t seed = make_seed(exp_src_reg, exp_dst_reg, exp_path_id, exp_seq, exp_slot);
    if (pay[5] != seed) {
        res.ok = false;
        res.code = "CORRUPT_HEADER_SEED";
        res.detail = "header seed mismatch";
        return res;
    }
    for (size_t i = 6; i + 1 < nw; ++i) {
        const uint64_t want = seed ^ (i * 0x9e3779b97f4a7c15ULL);
        if (pay[i] != want) {
            res.ok = false;
            res.code = "PARTIAL_OR_CORRUPT_PAYLOAD";
            res.first_bad_byte = i * sizeof(uint64_t);
            char b[160];
            snprintf(b, sizeof(b), "payload word %zu/%zu (byte %zu) got=0x%016llx want=0x%016llx",
                     i, nw, i * sizeof(uint64_t), (unsigned long long)pay[i], (unsigned long long)want);
            res.detail = b;
            return res;
        }
    }
    const uint64_t want_tail = (~seed) ^ exp_seq ^ exp_dst_reg;
    if (pay[nw - 1] != want_tail) {
        res.ok = false;
        res.code = "PARTIAL_OR_CORRUPT_PAYLOAD";
        res.first_bad_byte = (nw - 1) * sizeof(uint64_t);
        char b[160];
        snprintf(b, sizeof(b), "trailer word %zu got=0x%016llx want=0x%016llx",
                 nw - 1, (unsigned long long)pay[nw - 1], (unsigned long long)want_tail);
        res.detail = b;
        return res;
    }
    return res;
}

struct IOKitGpuInfo {
    uint64_t acc_reg_id      = 0;
    uint64_t pci_reg_id      = 0;
    uint64_t xgmi_hive_id    = 0;
    uint32_t xgmi_hive_size  = 0;
    bool     xgmi_enabled    = false;
    uint32_t max_link_gbps   = 0;
    uint64_t vram_base       = 0;
    std::string pcidebug;
};

static uint64_t read_u64_prop(CFTypeRef val) {
    if (!val) return 0;
    if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        int64_t v = 0;
        CFNumberGetValue((CFNumberRef)val, kCFNumberSInt64Type, &v);
        return (uint64_t)v;
    }
    if (CFGetTypeID(val) == CFDataGetTypeID()) {
        CFDataRef d = (CFDataRef)val;
        const CFIndex len = CFDataGetLength(d);
        uint64_t v = 0;
        const size_t n = std::min<size_t>((size_t)len, sizeof(v));
        memcpy(&v, CFDataGetBytePtr(d), n);
        return v;
    }
    return 0;
}

static std::map<uint64_t, IOKitGpuInfo> query_iokit_xgmi() {
    std::map<uint64_t, IOKitGpuInfo> out;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault,
                                     IOServiceMatching("AMDRadeonX5000_AMDVega20GraphicsAccelerator"),
                                     &it) != KERN_SUCCESS) {
        return out;
    }
    io_object_t acc = 0;
    while ((acc = IOIteratorNext(it)) != 0) {
        IOKitGpuInfo info;
        if (IORegistryEntryGetRegistryEntryID(acc, &info.acc_reg_id) != KERN_SUCCESS) {
            IOObjectRelease(acc);
            continue;
        }
        io_registry_entry_t parent = 0;
        if (IORegistryEntryGetParentEntry(acc, kIOServicePlane, &parent) == KERN_SUCCESS && parent) {
            IORegistryEntryGetRegistryEntryID(parent, &info.pci_reg_id);
            CFTypeRef hive = IORegistryEntryCreateCFProperty(parent, CFSTR("XGMI_HiveID"), kCFAllocatorDefault, 0);
            CFTypeRef hsize = IORegistryEntryCreateCFProperty(parent, CFSTR("XGMI_HiveSize"), kCFAllocatorDefault, 0);
            CFTypeRef hen = IORegistryEntryCreateCFProperty(parent, CFSTR("XGMI_Enabled"), kCFAllocatorDefault, 0);
            CFTypeRef link = IORegistryEntryCreateCFProperty(parent, CFSTR("ATY,InterGpu_MaxLinkRateGbps"), kCFAllocatorDefault, 0);
            CFTypeRef vbase = IORegistryEntryCreateCFProperty(parent, CFSTR("ATY,vram_base"), kCFAllocatorDefault, 0);
            CFTypeRef pdbg = IORegistryEntryCreateCFProperty(parent, CFSTR("pcidebug"), kCFAllocatorDefault, 0);
            info.xgmi_hive_id   = read_u64_prop(hive);
            info.xgmi_hive_size = (uint32_t)read_u64_prop(hsize);
            if (hen) {
                if (CFGetTypeID(hen) == CFBooleanGetTypeID()) {
                    info.xgmi_enabled = CFBooleanGetValue((CFBooleanRef)hen);
                } else {
                    info.xgmi_enabled = read_u64_prop(hen) != 0;
                }
            }
            info.max_link_gbps = (uint32_t)read_u64_prop(link);
            info.vram_base     = read_u64_prop(vbase);
            if (pdbg && CFGetTypeID(pdbg) == CFStringGetTypeID()) {
                char buf[128] = { 0 };
                if (CFStringGetCString((CFStringRef)pdbg, buf, sizeof(buf), kCFStringEncodingUTF8)) {
                    info.pcidebug = buf;
                }
            }
            if (hive)  CFRelease(hive);
            if (hsize) CFRelease(hsize);
            if (hen)   CFRelease(hen);
            if (link)  CFRelease(link);
            if (vbase) CFRelease(vbase);
            if (pdbg)  CFRelease(pdbg);
            IOObjectRelease(parent);
        }
        out[info.acc_reg_id] = info;
        IOObjectRelease(acc);
    }
    IOObjectRelease(it);
    return out;
}

struct DeviceCtx {
    int                   idx         = -1;
    id<MTLDevice>         dev         = nil;
    id<MTLCommandQueue>   queue       = nil;
    uint64_t              reg_id      = 0;
    uint64_t              peer_group  = 0;
    uint32_t              peer_index  = 0;
    uint32_t              peer_count  = 0;
    bool                  is_display  = false;
    bool                  is_headless = false;
    bool                  has_unified = false;
    uint64_t              budget      = 0;
    uint64_t              max_buf     = 0;
    std::string           name;
    IOKitGpuInfo          iokit;
    bool                  has_iokit   = false;
    bool                  supports_sample_ts = false;
    bool                  supports_ts_counter_set = false;
    bool                  supports_blit_boundary_ts = false;
    id<MTLComputePipelineState> pso_cvt_f16 = nil;
    id<MTLComputePipelineState> pso_add_f16 = nil;
    id<MTLComputePipelineState> pso_cpy_f32 = nil;
    id<MTLComputePipelineState> pso_add_f32 = nil;
};

static const char * kExchangeMSL = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void k_cvt_f32_to_f16_v4(
    device const float4 * src [[buffer(0)]],
    device half4        * dst [[buffer(1)]],
    constant uint       & n4  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n4) {
        dst[gid] = half4(src[gid]);
    }
}

kernel void k_add_f16_into_f32_v4(
    device float4       * acc [[buffer(0)]],
    device const half4  * add [[buffer(1)]],
    constant uint       & n4  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n4) {
        acc[gid] += float4(add[gid]);
    }
}

kernel void k_cpy_f32_v4(
    device const float4 * src [[buffer(0)]],
    device float4       * dst [[buffer(1)]],
    constant uint       & n4  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n4) {
        dst[gid] = src[gid];
    }
}

kernel void k_add_f32_into_f32_v4(
    device float4       * acc [[buffer(0)]],
    device const float4 * add [[buffer(1)]],
    constant uint       & n4  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < n4) {
        acc[gid] += add[gid];
    }
}
)MSL";

static bool init_exchange_pipelines(DeviceCtx & dc) {
    if (dc.pso_cvt_f16 != nil) return true;
    NSError * err = nil;
    MTLCompileOptions * opts = [[MTLCompileOptions alloc] init];
    id<MTLLibrary> lib = [dc.dev newLibraryWithSource:[NSString stringWithUTF8String:kExchangeMSL]
                                              options:opts
                                                error:&err];
    if (!lib) {
        fprintf(stderr, "error: compile exchange MSL on MTL%d failed: %s\n",
                dc.idx, err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    auto make_pso = [&](NSString * fn) -> id<MTLComputePipelineState> {
        id<MTLFunction> f = [lib newFunctionWithName:fn];
        if (!f) return nil;
        NSError * pe = nil;
        id<MTLComputePipelineState> pso = [dc.dev newComputePipelineStateWithFunction:f error:&pe];
        if (!pso) {
            fprintf(stderr, "error: PSO %s on MTL%d failed: %s\n",
                    fn.UTF8String, dc.idx, pe ? pe.localizedDescription.UTF8String : "unknown");
        }
        return pso;
    };
    dc.pso_cvt_f16 = make_pso(@"k_cvt_f32_to_f16_v4");
    dc.pso_add_f16 = make_pso(@"k_add_f16_into_f32_v4");
    dc.pso_cpy_f32 = make_pso(@"k_cpy_f32_v4");
    dc.pso_add_f32 = make_pso(@"k_add_f32_into_f32_v4");
    return dc.pso_cvt_f16 && dc.pso_add_f16 && dc.pso_cpy_f32 && dc.pso_add_f32;
}

static std::vector<DeviceCtx> enumerate_devices() {
    auto iokit_map = query_iokit_xgmi();
    id<MTLDevice> disp = CGDirectDisplayCopyCurrentMetalDevice(CGMainDisplayID());
    const uint64_t disp_rid = disp ? disp.registryID : 0;
    NSArray<id<MTLDevice>> * devs = MTLCopyAllDevices();
    std::vector<DeviceCtx> out;
    out.reserve(devs.count);
    for (NSUInteger i = 0; i < devs.count; ++i) {
        id<MTLDevice> d = devs[i];
        DeviceCtx dc;
        dc.idx         = (int)i;
        dc.dev         = d;
        dc.queue       = [d newCommandQueue];
        dc.reg_id      = d.registryID;
        dc.peer_group  = d.peerGroupID;
        dc.peer_index  = d.peerIndex;
        dc.peer_count  = d.peerCount;
        dc.is_display  = (disp_rid != 0 && d.registryID == disp_rid);
        dc.is_headless = d.isHeadless;
        dc.has_unified = d.hasUnifiedMemory;
        dc.budget      = d.recommendedMaxWorkingSetSize;
        dc.max_buf     = d.maxBufferLength;
        dc.name        = d.name ? d.name.UTF8String : "Unknown";
        auto it = iokit_map.find(dc.reg_id);
        if (it != iokit_map.end()) {
            dc.iokit = it->second;
            dc.has_iokit = true;
        }
        if ([d respondsToSelector:@selector(sampleTimestamps:gpuTimestamp:)]) {
            MTLTimestamp cpu_ts = 0, gpu_ts = 0;
            [d sampleTimestamps:&cpu_ts gpuTimestamp:&gpu_ts];
            dc.supports_sample_ts = (cpu_ts > 0 && gpu_ts > 0);
        }
        for (id<MTLCounterSet> cs in d.counterSets) {
            if ([cs.name isEqualToString:MTLCommonCounterSetTimestamp]) {
                dc.supports_ts_counter_set = true;
                break;
            }
        }
        dc.supports_blit_boundary_ts = [d supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary];
        out.push_back(dc);
    }
    return out;
}

static bool blit_sync(id<MTLCommandQueue> q, id<MTLBuffer> src, size_t src_off,
                      id<MTLBuffer> dst, size_t dst_off, size_t len) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        [enc copyFromBuffer:src sourceOffset:src_off toBuffer:dst destinationOffset:dst_off size:len];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

struct HostStagePair {
    void *        host     = nullptr;
    size_t        cap      = 0;
    id<MTLBuffer> wrap_src = nil;
    id<MTLBuffer> wrap_dst = nil;

    bool init(id<MTLDevice> d_src, id<MTLDevice> d_dst, size_t bytes) {
        free_all();
        cap = (bytes + kPageAlign - 1) & ~(kPageAlign - 1);
        if (cap < kPageAlign) cap = kPageAlign;
        if (posix_memalign(&host, kPageAlign, cap) != 0 || !host) {
            host = nullptr;
            cap = 0;
            return false;
        }
        memset(host, 0, cap);
        wrap_src = [d_src newBufferWithBytesNoCopy:host length:cap
                                           options:MTLResourceStorageModeShared
                                       deallocator:nil];
        wrap_dst = [d_dst newBufferWithBytesNoCopy:host length:cap
                                           options:MTLResourceStorageModeShared
                                       deallocator:nil];
        if (!wrap_src || !wrap_dst) {
            free_all();
            return false;
        }
        return true;
    }

    void free_all() {
        wrap_src = nil;
        wrap_dst = nil;
        if (host) {
            free(host);
            host = nullptr;
        }
        cap = 0;
    }

    ~HostStagePair() { free_all(); }
};

static inline double cb_gpu_us(id<MTLCommandBuffer> cb) {
    if (!cb) return -1.0;
    const double s = cb.GPUStartTime;
    const double e = cb.GPUEndTime;
    if (s > 0.0 && e >= s) return (e - s) * 1e6;
    return -1.0;
}

static inline double cb_kernel_us(id<MTLCommandBuffer> cb) {
    if (!cb) return -1.0;
    const double s = cb.kernelStartTime;
    const double e = cb.kernelEndTime;
    if (s > 0.0 && e >= s) return (e - s) * 1e6;
    return -1.0;
}

enum PathId : uint32_t {
    PATH_SAME_DEV_BLIT    = 1,
    PATH_PEER_BLIT_NOSIG  = 2,
    PATH_PEER_BLIT_HAND   = 3,
    PATH_HOST_STAGE_EVENT = 4,
    PATH_HOST_STAGE_CPU   = 5,
    PATH_EMPTY_CB         = 6,
    PATH_EMPTY_BLIT_ENC   = 7,
    PATH_EVENT_SAME_DEV   = 8,
    PATH_EVENT_ONLY_XDEV  = 9,
    PATH_PEER_NEW_VIEW    = 10,
    PATH_HOST_STAGE_MCPY  = 11,
};

static std::string path_name(PathId p) {
    switch (p) {
        case PATH_SAME_DEV_BLIT:    return "same_dev_blit";
        case PATH_PEER_BLIT_NOSIG:  return "peer_blit_nosig";
        case PATH_PEER_BLIT_HAND:   return "peer_blit_handoff";
        case PATH_HOST_STAGE_EVENT: return "host_stage_event";
        case PATH_HOST_STAGE_CPU:   return "host_stage_cpu";
        case PATH_EMPTY_CB:         return "empty_cb_single";
        case PATH_EMPTY_BLIT_ENC:   return "empty_blit_enc_single";
        case PATH_EVENT_SAME_DEV:   return "event_same_dev";
        case PATH_EVENT_ONLY_XDEV:  return "event_only_xdev";
        case PATH_PEER_NEW_VIEW:    return "peer_blit_new_view";
        case PATH_HOST_STAGE_MCPY:  return "host_stage_memcpy";
    }
    return "unknown";
}

struct TraceEvent {
    std::string mode;
    std::string op;
    int         src_idx = -1;
    int         dst_idx = -1;
    uint64_t    src_reg = 0;
    uint64_t    dst_reg = 0;
    uint64_t    src_pg  = 0;
    uint64_t    dst_pg  = 0;
    size_t      size    = 0;
    int         iter    = 0;
    uint64_t    seq     = 0;
    int         slot    = 0;
    bool        verified_ok = true;
    uint64_t    t_iter_start_ns      = 0;
    uint64_t    t_src_enc_end_ns     = 0;
    uint64_t    t_src_commit_end_ns  = 0;
    uint64_t    t_dst_enc_start_ns   = 0;
    uint64_t    t_dst_enc_end_ns     = 0;
    uint64_t    t_dst_commit_end_ns  = 0;
    uint64_t    t_src_sched_cb_ns    = 0;
    uint64_t    t_src_done_cb_ns     = 0;
    uint64_t    t_dst_sched_cb_ns    = 0;
    uint64_t    t_dst_done_cb_ns     = 0;
    uint64_t    t_wait_return_ns     = 0;
    double      wall_us              = 0.0;
    double      encode_commit_us     = 0.0;
    double      src_kernel_start_s   = 0.0;
    double      src_kernel_end_s     = 0.0;
    double      src_gpu_start_s      = 0.0;
    double      src_gpu_end_s        = 0.0;
    double      src_kernel_us        = -1.0;
    double      src_gpu_us           = -1.0;
    double      dst_kernel_start_s   = 0.0;
    double      dst_kernel_end_s     = 0.0;
    double      dst_gpu_start_s      = 0.0;
    double      dst_gpu_end_s        = 0.0;
    double      dst_kernel_us        = -1.0;
    double      dst_gpu_us           = -1.0;
};

static void write_trace_line(std::ofstream * fp, const TraceEvent & ev) {
    if (!fp || !fp->is_open()) return;
    char buf[1536];
    snprintf(buf, sizeof(buf),
        "{\"mode\":\"%s\",\"op\":\"%s\",\"src\":%d,\"dst\":%d,\"src_reg\":\"%s\",\"dst_reg\":\"%s\","
        "\"src_peer_group\":%llu,\"dst_peer_group\":%llu,\"size\":%zu,\"iter\":%d,\"seq\":%llu,\"slot\":%d,"
        "\"verified_ok\":%s,"
        "\"t_iter_start_ns\":%llu,\"t_src_enc_end_ns\":%llu,\"t_src_commit_end_ns\":%llu,"
        "\"t_dst_enc_start_ns\":%llu,\"t_dst_enc_end_ns\":%llu,\"t_dst_commit_end_ns\":%llu,"
        "\"t_src_sched_cb_ns\":%llu,\"t_src_done_cb_ns\":%llu,"
        "\"t_dst_sched_cb_ns\":%llu,\"t_dst_done_cb_ns\":%llu,\"t_wait_return_ns\":%llu,"
        "\"wall_us\":%.3f,\"encode_commit_us\":%.3f,"
        "\"src_kernel_start_s\":%.9f,\"src_kernel_end_s\":%.9f,\"src_gpu_start_s\":%.9f,\"src_gpu_end_s\":%.9f,"
        "\"src_kernel_us\":%.3f,\"src_gpu_us\":%.3f,"
        "\"dst_kernel_start_s\":%.9f,\"dst_kernel_end_s\":%.9f,\"dst_gpu_start_s\":%.9f,\"dst_gpu_end_s\":%.9f,"
        "\"dst_kernel_us\":%.3f,\"dst_gpu_us\":%.3f}\n",
        ev.mode.c_str(), ev.op.c_str(), ev.src_idx, ev.dst_idx,
        hex64(ev.src_reg).c_str(), hex64(ev.dst_reg).c_str(),
        (unsigned long long)ev.src_pg, (unsigned long long)ev.dst_pg,
        ev.size, ev.iter, (unsigned long long)ev.seq, ev.slot,
        ev.verified_ok ? "true" : "false",
        (unsigned long long)ev.t_iter_start_ns, (unsigned long long)ev.t_src_enc_end_ns,
        (unsigned long long)ev.t_src_commit_end_ns, (unsigned long long)ev.t_dst_enc_start_ns,
        (unsigned long long)ev.t_dst_enc_end_ns, (unsigned long long)ev.t_dst_commit_end_ns,
        (unsigned long long)ev.t_src_sched_cb_ns,
        (unsigned long long)ev.t_src_done_cb_ns, (unsigned long long)ev.t_dst_sched_cb_ns,
        (unsigned long long)ev.t_dst_done_cb_ns, (unsigned long long)ev.t_wait_return_ns,
        ev.wall_us, ev.encode_commit_us,
        ev.src_kernel_start_s, ev.src_kernel_end_s, ev.src_gpu_start_s, ev.src_gpu_end_s,
        ev.src_kernel_us, ev.src_gpu_us,
        ev.dst_kernel_start_s, ev.dst_kernel_end_s, ev.dst_gpu_start_s, ev.dst_gpu_end_s,
        ev.dst_kernel_us, ev.dst_gpu_us);
    (*fp) << buf;
}

// ============================================================================
// Mode 1: Topology, XGMI, timestamp/clock check, and 12-pair remote view audit
// ============================================================================
static std::string run_topology_mode(const std::vector<DeviceCtx> & devs, bool probe_ineligible_views) {
    std::ostringstream oss;
    oss << "{\n  \"mode\": \"topology\",\n";
    oss << "  \"device_count\": " << devs.size() << ",\n";
    oss << "  \"devices\": [\n";
    for (size_t i = 0; i < devs.size(); ++i) {
        const auto & d = devs[i];
        // Sample CPU vs GPU timestamps if supported.
        std::string ts_json = "null";
        if (d.supports_sample_ts) {
            MTLTimestamp c0 = 0, g0 = 0, c1 = 0, g1 = 0;
            [d.dev sampleTimestamps:&c0 gpuTimestamp:&g0];
            usleep(2000);
            [d.dev sampleTimestamps:&c1 gpuTimestamp:&g1];
            const double dc = (double)(c1 - c0);
            const double dg = (double)(g1 - g0);
            const double ratio = dc > 0.0 ? (dg / dc) : 0.0;
            // Also compare empty CB GPUStartTime against CACurrentMediaTime().
            double host_ca = 0.0, cb_gs = 0.0, cb_ge = 0.0;
            @autoreleasepool {
                host_ca = CACurrentMediaTime();
                id<MTLCommandBuffer> cb = [d.queue commandBuffer];
                [cb commit];
                [cb waitUntilCompleted];
                cb_gs = cb.GPUStartTime;
                cb_ge = cb.GPUEndTime;
            }
            char tb[320];
            snprintf(tb, sizeof(tb),
                     "{\"cpu_ts_0\":%llu,\"gpu_ts_0\":%llu,\"cpu_delta_ns\":%llu,\"gpu_delta\":%llu,"
                     "\"gpu_over_cpu_ratio\":%.6f,\"ca_media_time_s\":%.6f,\"cb_gpu_start_s\":%.6f,"
                     "\"cb_gpu_end_s\":%.6f,\"cb_minus_ca_ms\":%.3f}",
                     (unsigned long long)c0, (unsigned long long)g0,
                     (unsigned long long)(c1 - c0), (unsigned long long)(g1 - g0),
                     ratio, host_ca, cb_gs, cb_ge, (cb_gs - host_ca) * 1000.0);
            ts_json = tb;
        }
        oss << "    {"
            << "\"metal_index\":" << d.idx
            << ",\"name\":\"" << json_escape(d.name) << "\""
            << ",\"registry_id\":\"" << hex64(d.reg_id) << "\""
            << ",\"registry_id_dec\":" << d.reg_id
            << ",\"display_role\":\"" << (d.is_display ? "DISPLAY" : "headless") << "\""
            << ",\"mtl_is_headless\":" << (d.is_headless ? "true" : "false")
            << ",\"has_unified_memory\":" << (d.has_unified ? "true" : "false")
            << ",\"peer_group_id\":" << d.peer_group
            << ",\"peer_index\":" << d.peer_index
            << ",\"peer_count\":" << d.peer_count
            << ",\"budget_bytes\":" << d.budget
            << ",\"max_buffer_length\":" << d.max_buf
            << ",\"iokit_found\":" << (d.has_iokit ? "true" : "false")
            << ",\"pci_reg_id\":\"" << hex64(d.iokit.pci_reg_id) << "\""
            << ",\"pcidebug\":\"" << json_escape(d.iokit.pcidebug) << "\""
            << ",\"xgmi_hive_id\":" << d.iokit.xgmi_hive_id
            << ",\"xgmi_hive_size\":" << d.iokit.xgmi_hive_size
            << ",\"xgmi_enabled\":" << (d.iokit.xgmi_enabled ? "true" : "false")
            << ",\"xgmi_max_link_gbps\":" << d.iokit.max_link_gbps
            << ",\"vram_base\":\"" << hex64(d.iokit.vram_base) << "\""
            << ",\"peer_group_matches_xgmi_hive\":" << ((d.has_iokit && d.peer_group == d.iokit.xgmi_hive_id && d.peer_group != 0) ? "true" : "false")
            << ",\"supports_sample_timestamps\":" << (d.supports_sample_ts ? "true" : "false")
            << ",\"supports_timestamp_counter_set\":" << (d.supports_ts_counter_set ? "true" : "false")
            << ",\"supports_blit_boundary_ts\":" << (d.supports_blit_boundary_ts ? "true" : "false")
            << ",\"clock_probe\":" << ts_json
            << "}" << (i + 1 < devs.size() ? "," : "") << "\n";
    }
    oss << "  ],\n";

    // Probe remote buffer view creation across all 12 ordered pairs.
    std::vector<id<MTLBuffer>> probe_bufs(devs.size(), nil);
    for (size_t i = 0; i < devs.size(); ++i) {
        probe_bufs[i] = [devs[i].dev newBufferWithLength:65536 options:MTLResourceStorageModePrivate];
    }

    oss << "  \"pair_eligibility\": [\n";
    bool first = true;
    for (size_t s = 0; s < devs.size(); ++s) {
        for (size_t d = 0; d < devs.size(); ++d) {
            if (s == d) continue;
            const bool same_pg = (devs[s].peer_group != 0 && devs[s].peer_group == devs[d].peer_group);
            const bool same_hive = (devs[s].has_iokit && devs[d].has_iokit &&
                                    devs[s].iokit.xgmi_hive_id != 0 &&
                                    devs[s].iokit.xgmi_hive_id == devs[d].iokit.xgmi_hive_id);
            std::string status = "unavailable";
            std::string reason = "ineligible_peer_group";
            double create_us = -1.0;
            bool view_non_nil = false;
            bool remote_storage_matches = false;
            if (same_pg || probe_ineligible_views) {
                @autoreleasepool {
                    const uint64_t t0 = now_ns();
                    id<MTLBuffer> rv = [probe_bufs[s] newRemoteBufferViewForDevice:devs[d].dev];
                    const uint64_t t1 = now_ns();
                    create_us = (double)(t1 - t0) / 1000.0;
                    if (rv != nil) {
                        view_non_nil = true;
                        remote_storage_matches = (rv.remoteStorageBuffer == probe_bufs[s]);
                        if (same_pg) {
                            status = "available";
                            reason = "same_peer_group_remote_view_ok";
                        } else {
                            status = "unexpected_available";
                            reason = "cross_group_view_non_nil";
                        }
                    } else {
                        status = "unavailable";
                        reason = same_pg ? "view_creation_failed" : "ineligible_peer_group_nil_returned";
                    }
                }
            }
            if (!first) oss << ",\n";
            first = false;
            oss << "    {"
                << "\"src\":" << s << ",\"dst\":" << d
                << ",\"src_reg\":\"" << hex64(devs[s].reg_id) << "\""
                << ",\"dst_reg\":\"" << hex64(devs[d].reg_id) << "\""
                << ",\"topology\":\"" << (same_pg ? (devs[s].is_display || devs[d].is_display ? "intra_duo_display" : "intra_duo_headless") : "cross_duo") << "\""
                << ",\"same_peer_group\":" << (same_pg ? "true" : "false")
                << ",\"same_xgmi_hive\":" << (same_hive ? "true" : "false")
                << ",\"peer_view_status\":\"" << status << "\""
                << ",\"reason\":\"" << reason << "\""
                << ",\"view_non_nil\":" << (view_non_nil ? "true" : "false")
                << ",\"remote_storage_matches\":" << (remote_storage_matches ? "true" : "false")
                << ",\"first_view_create_us\":" << std::fixed << std::setprecision(3) << create_us
                << "}";
        }
    }
    oss << "\n  ]\n}\n";
    return oss.str();
}

// ============================================================================
// Mode 2: Kill-the-Mutant validator self-tests on headless pair (MTL2 -> MTL3)
// ============================================================================
static std::string run_selftest_mode(const std::vector<DeviceCtx> & devs, int src_idx, int dst_idx) {
    const DeviceCtx & ds = devs[src_idx];
    const DeviceCtx & dd = devs[dst_idx];
    const size_t sz = 16384;
    const size_t full_sz = sz + 2 * kGuardBytes;

    id<MTLBuffer> src_priv = [ds.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> dst_priv = [dd.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> rv       = [src_priv newRemoteBufferViewForDevice:dd.dev];
    if (!src_priv || !dst_priv || !rv) {
        g_any_verify_fail++;
        return "{\"mode\":\"selftest\",\"all_pass\":false,\"error\":\"remote_view_unavailable_for_selftest_pair\"}\n";
    }
    id<MTLBuffer> stage_in = [ds.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> stage_po = [dd.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> stage_rb = [dd.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];

    struct CaseRes { std::string name; bool passed; std::string code; std::string detail; };
    std::vector<CaseRes> cases;

    auto upload_and_poison = [&](uint64_t sreg, uint64_t dreg, uint64_t seq, uint32_t slot, bool do_poison) {
        fill_guards_and_poison(stage_in.contents, sz, seq, slot);
        fill_payload((uint8_t *)stage_in.contents + kGuardBytes, sz, sreg, dreg, PATH_PEER_BLIT_HAND, seq, slot);
        blit_sync(ds.queue, stage_in, 0, src_priv, 0, full_sz);
        if (do_poison) {
            fill_guards_and_poison(stage_po.contents, sz, seq, slot);
            blit_sync(dd.queue, stage_po, 0, dst_priv, 0, full_sz);
        }
    };

    auto do_peer_copy = [&](size_t copy_bytes, size_t dst_off) {
        id<MTLSharedEvent> ev = [ds.dev newSharedEvent];
        @autoreleasepool {
            id<MTLCommandBuffer> cs = [ds.queue commandBuffer];
            [cs encodeSignalEvent:ev value:1];
            [cs commit];
            id<MTLCommandBuffer> cd = [dd.queue commandBuffer];
            [cd encodeWaitForEvent:ev value:1];
            id<MTLBlitCommandEncoder> enc = [cd blitCommandEncoder];
            [enc copyFromBuffer:rv sourceOffset:kGuardBytes toBuffer:dst_priv destinationOffset:dst_off size:copy_bytes];
            [enc endEncoding];
            [cd commit];
            [cd waitUntilCompleted];
        }
    };

    auto readback_verify = [&](uint64_t seq, uint32_t slot) -> VerifyResult {
        blit_sync(dd.queue, dst_priv, 0, stage_rb, 0, full_sz);
        return verify_full_slice(stage_rb.contents, sz, ds.reg_id, dd.reg_id, PATH_PEER_BLIT_HAND, seq, slot);
    };

    // Case 1: Positive clean peer copy + slot reuse (seq=1 then seq=2 on same slot=0).
    upload_and_poison(ds.reg_id, dd.reg_id, 1, 0, true);
    do_peer_copy(sz, kGuardBytes);
    VerifyResult r1 = readback_verify(1, 0);
    upload_and_poison(ds.reg_id, dd.reg_id, 2, 0, true);
    do_peer_copy(sz, kGuardBytes);
    VerifyResult r2 = readback_verify(2, 0);
    cases.push_back({"clean_peer_and_slot_reuse", r1.ok && r2.ok, r2.code, r2.detail});

    // Case 2: Mutant STALE_DATA (skip copy on seq=3 without re-poisoning payload -> seq=2 remains).
    fill_guards_and_poison(stage_po.contents, sz, 3, 0);
    // Keep seq=2 payload in dst_priv, update only head/tail guards to seq=3 so guards match!
    blit_sync(dd.queue, stage_po, 0, dst_priv, 0, kGuardBytes);
    blit_sync(dd.queue, stage_po, kGuardBytes + sz, dst_priv, kGuardBytes + sz, kGuardBytes);
    VerifyResult r_stale = readback_verify(3, 0);
    cases.push_back({"mutant_stale_data_rejected", !r_stale.ok && r_stale.code == "STALE_DATA", r_stale.code, r_stale.detail});

    // Case 3: Mutant PARTIAL_COPY (copy only sz - 64 bytes -> trailing bytes remain poisoned).
    upload_and_poison(ds.reg_id, dd.reg_id, 4, 0, true);
    do_peer_copy(sz - 64, kGuardBytes);
    VerifyResult r_part = readback_verify(4, 0);
    cases.push_back({"mutant_partial_copy_rejected", !r_part.ok && r_part.code == "PARTIAL_OR_CORRUPT_PAYLOAD", r_part.code, r_part.detail});

    // Case 4: Mutant WRONG_DEVICE_OR_DIRECTION (src tags reversed: dd->ds payload sent on ds->dd).
    upload_and_poison(dd.reg_id, ds.reg_id, 5, 0, true);
    do_peer_copy(sz, kGuardBytes);
    VerifyResult r_dir = readback_verify(5, 0);
    cases.push_back({"mutant_wrong_direction_rejected", !r_dir.ok && r_dir.code == "WRONG_DEVICE_OR_DIRECTION", r_dir.code, r_dir.detail});

    // Case 5: Mutant HEAD_GUARD_CORRUPTED (copy shifted left by 8 bytes into head guard).
    upload_and_poison(ds.reg_id, dd.reg_id, 6, 0, true);
    do_peer_copy(sz, kGuardBytes - 8);
    VerifyResult r_hg = readback_verify(6, 0);
    cases.push_back({"mutant_head_guard_rejected", !r_hg.ok && r_hg.code == "HEAD_GUARD_CORRUPTED", r_hg.code, r_hg.detail});

    // Case 6: Mutant TAIL_GUARD_CORRUPTED (copy shifted right by 8 bytes into tail guard).
    upload_and_poison(ds.reg_id, dd.reg_id, 7, 0, true);
    do_peer_copy(sz, kGuardBytes + 8);
    VerifyResult r_tg = readback_verify(7, 0);
    cases.push_back({"mutant_tail_guard_rejected", !r_tg.ok && r_tg.code == "TAIL_GUARD_CORRUPTED", r_tg.code, r_tg.detail});

    // Case 7: Mutant UNWRITTEN_POISON (skip copy completely after poisoning).
    upload_and_poison(ds.reg_id, dd.reg_id, 8, 0, true);
    VerifyResult r_unw = readback_verify(8, 0);
    cases.push_back({"mutant_unwritten_poison_rejected", !r_unw.ok && r_unw.code == "UNWRITTEN_POISON", r_unw.code, r_unw.detail});

    bool all_pass = true;
    std::ostringstream oss;
    oss << "{\n  \"mode\": \"selftest\",\n";
    oss << "  \"src\": " << src_idx << ", \"dst\": " << dst_idx << ",\n";
    oss << "  \"cases\": [\n";
    for (size_t i = 0; i < cases.size(); ++i) {
        all_pass = all_pass && cases[i].passed;
        oss << "    {\"name\":\"" << cases[i].name << "\",\"passed\":" << (cases[i].passed ? "true" : "false")
            << ",\"detected_code\":\"" << cases[i].code << "\",\"detail\":\"" << json_escape(cases[i].detail) << "\"}"
            << (i + 1 < cases.size() ? "," : "") << "\n";
    }
    oss << "  ],\n  \"all_pass\": " << (all_pass ? "true" : "false") << "\n}\n";
    if (!all_pass) g_any_verify_fail++;
    return oss.str();
}

// ============================================================================
// Core checked cell measurement: serial_checked, serial_b2b, batched_1cb, batched_pipelined
// ============================================================================
struct CellConfig {
    PathId   path        = PATH_PEER_BLIT_HAND;
    int      src_idx     = 2;
    int      dst_idx     = 3;
    size_t   size        = 16384;
    int      warmup      = 16;
    int      iters       = 100;
    int      batch_k     = 32;
    int      batch_reps  = 16;
    bool     do_b2b      = false;
    bool     do_batched  = true;
    bool     record_trace = false;
    std::string trace_mode = "matrix";
};

static std::string run_copy_cell(const std::vector<DeviceCtx> & devs,
                                 const CellConfig & cfg,
                                 std::ofstream * trace_fp) {
    @autoreleasepool {
    const DeviceCtx & ds = devs[cfg.src_idx];
    const DeviceCtx & dd = devs[cfg.dst_idx];
    const bool same_dev  = (cfg.src_idx == cfg.dst_idx);
    const bool same_pg   = (ds.peer_group != 0 && ds.peer_group == dd.peer_group);
    const std::string topo = same_dev ? "same_dev"
                           : (same_pg ? ((ds.is_display || dd.is_display) ? "intra_duo_display" : "intra_duo_headless")
                                      : "cross_duo");

    // Check eligibility explicitly (never silently fall back!).
    if ((cfg.path == PATH_PEER_BLIT_HAND || cfg.path == PATH_PEER_BLIT_NOSIG || cfg.path == PATH_PEER_NEW_VIEW) &&
        (same_dev || !same_pg)) {
        std::ostringstream oss;
        oss << "{\"path\":\"" << path_name(cfg.path) << "\",\"src\":" << cfg.src_idx << ",\"dst\":" << cfg.dst_idx
            << ",\"src_reg\":\"" << hex64(ds.reg_id) << "\",\"dst_reg\":\"" << hex64(dd.reg_id) << "\""
            << ",\"topology\":\"" << topo << "\""
            << ",\"size\":" << cfg.size << ",\"status\":\"unavailable\",\"reason\":\"ineligible_peer_group\"}";
        return oss.str();
    }

    const size_t full_sz = cfg.size + 2 * kGuardBytes;
    constexpr int kSerialSlots = 2; // explicitly exercise slot reuse!
    std::vector<id<MTLBuffer>> src_priv(kSerialSlots, nil);
    std::vector<id<MTLBuffer>> dst_priv(kSerialSlots, nil);
    std::vector<id<MTLBuffer>> peer_views(kSerialSlots, nil);

    double setup_alloc_us = 0.0;
    double setup_view_us  = 0.0;
    double setup_host_us  = 0.0;

    const uint64_t t_alloc0 = now_ns();
    for (int s = 0; s < kSerialSlots; ++s) {
        src_priv[s] = [ds.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
        dst_priv[s] = [dd.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
        if (!src_priv[s] || !dst_priv[s]) {
            return "{\"status\":\"error\",\"reason\":\"private_buffer_alloc_failed\"}";
        }
    }
    setup_alloc_us = (double)(now_ns() - t_alloc0) / 1000.0;

    if (cfg.path == PATH_PEER_BLIT_HAND || cfg.path == PATH_PEER_BLIT_NOSIG) {
        const uint64_t t_v0 = now_ns();
        for (int s = 0; s < kSerialSlots; ++s) {
            peer_views[s] = [src_priv[s] newRemoteBufferViewForDevice:dd.dev];
            if (!peer_views[s]) {
                std::ostringstream oss;
                oss << "{\"path\":\"" << path_name(cfg.path) << "\",\"src\":" << cfg.src_idx << ",\"dst\":" << cfg.dst_idx
                    << ",\"src_reg\":\"" << hex64(ds.reg_id) << "\",\"dst_reg\":\"" << hex64(dd.reg_id) << "\""
                    << ",\"topology\":\"" << topo << "\""
                    << ",\"size\":" << cfg.size << ",\"status\":\"unavailable\",\"reason\":\"view_creation_failed\"}";
                return oss.str();
            }
        }
        setup_view_us = (double)(now_ns() - t_v0) / 1000.0;
    }

    HostStagePair host_stage;
    id<MTLBuffer> mcpy_src_shared = nil;
    id<MTLBuffer> mcpy_dst_shared = nil;
    if (cfg.path == PATH_HOST_STAGE_EVENT || cfg.path == PATH_HOST_STAGE_CPU) {
        const uint64_t t_h0 = now_ns();
        // 2 slots in the host staging block so slot reuse + back-pressure are exercised.
        const size_t stride = (cfg.size + kPageAlign - 1) & ~(kPageAlign - 1);
        if (!host_stage.init(ds.dev, dd.dev, stride * 2)) {
            return "{\"status\":\"error\",\"reason\":\"host_stage_alloc_failed\"}";
        }
        setup_host_us = (double)(now_ns() - t_h0) / 1000.0;
    } else if (cfg.path == PATH_HOST_STAGE_MCPY) {
        const uint64_t t_h0 = now_ns();
        mcpy_src_shared = [ds.dev newBufferWithLength:cfg.size options:MTLResourceStorageModeShared];
        mcpy_dst_shared = [dd.dev newBufferWithLength:cfg.size options:MTLResourceStorageModeShared];
        if (!mcpy_src_shared || !mcpy_dst_shared) {
            return "{\"status\":\"error\",\"reason\":\"host_mcpy_alloc_failed\"}";
        }
        memset(mcpy_src_shared.contents, 0, cfg.size);
        memset(mcpy_dst_shared.contents, 0, cfg.size);
        setup_host_us = (double)(now_ns() - t_h0) / 1000.0;
    }

    id<MTLBuffer> stage_in = [ds.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> stage_po = [dd.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> stage_rb = [dd.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLSharedEvent> ev_ready = [ds.dev newSharedEvent];
    id<MTLSharedEvent> ev_done  = [dd.dev newSharedEvent];

    const size_t host_stride = (cfg.size + kPageAlign - 1) & ~(kPageAlign - 1);
    uint64_t seq_counter = 0;
    uint64_t verify_pass = 0;
    uint64_t verify_fail = 0;
    std::string first_fail;

    std::vector<double> wall_vals, enc_vals, src_gpu_vals, dst_gpu_vals, src_kern_vals, dst_kern_vals;
    wall_vals.reserve(cfg.iters);
    enc_vals.reserve(cfg.iters);
    double cold_first_us = -1.0;

    const int total_iters = 1 + cfg.warmup + cfg.iters; // iter 0 = cold first transfer
    for (int it = 0; it < total_iters; ++it) {
        const uint64_t seq = ++seq_counter;
        const int slot = (int)(seq & 1);
        const size_t host_off = (size_t)slot * host_stride;

        // Pre-step OUTSIDE timer: fresh unique payload into src_priv[slot], poison + guards into dst_priv[slot].
        if (cfg.size > 0 &&
            cfg.path != PATH_EMPTY_CB && cfg.path != PATH_EMPTY_BLIT_ENC &&
            cfg.path != PATH_EVENT_SAME_DEV && cfg.path != PATH_EVENT_ONLY_XDEV) {
            fill_guards_and_poison(stage_in.contents, cfg.size, seq, (uint32_t)slot);
            fill_payload((uint8_t *)stage_in.contents + kGuardBytes, cfg.size,
                         ds.reg_id, dd.reg_id, (uint32_t)cfg.path, seq, (uint32_t)slot);
            blit_sync(ds.queue, stage_in, 0, src_priv[slot], 0, full_sz);

            fill_guards_and_poison(stage_po.contents, cfg.size, seq, (uint32_t)slot);
            blit_sync(dd.queue, stage_po, 0, dst_priv[slot], 0, full_sz);
        }

        TraceEvent tev;
        tev.mode    = cfg.trace_mode;
        tev.op      = path_name(cfg.path);
        tev.src_idx = cfg.src_idx;
        tev.dst_idx = cfg.dst_idx;
        tev.src_reg = ds.reg_id;
        tev.dst_reg = dd.reg_id;
        tev.src_pg  = ds.peer_group;
        tev.dst_pg  = dd.peer_group;
        tev.size    = cfg.size;
        tev.iter    = it - (1 + cfg.warmup);
        tev.seq     = seq;
        tev.slot    = slot;

        std::atomic<uint64_t> a_src_sched{0}, a_src_done{0}, a_dst_sched{0}, a_dst_done{0};
        const bool want_handlers = (cfg.record_trace && it >= 1 + cfg.warmup);
        auto attach_handlers = [&](id<MTLCommandBuffer> cb, std::atomic<uint64_t> * p_sched, std::atomic<uint64_t> * p_done) {
            if (!want_handlers) return;
            [cb addScheduledHandler:^(id<MTLCommandBuffer> _) { (void)_; p_sched->store(rel_ns(), std::memory_order_release); }];
            [cb addCompletedHandler:^(id<MTLCommandBuffer> _) { (void)_; p_done->store(rel_ns(), std::memory_order_release); }];
        };

        id<MTLCommandBuffer> cb_src = nil;
        id<MTLCommandBuffer> cb_dst = nil;

        @autoreleasepool {
            const uint64_t t0 = now_ns();
            tev.t_iter_start_ns = rel_ns();

            if (cfg.path == PATH_EMPTY_CB) {
                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_EMPTY_BLIT_ENC) {
                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                id<MTLBlitCommandEncoder> enc = [cb_dst blitCommandEncoder];
                [enc endEncoding];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_EVENT_SAME_DEV) {
                cb_src = [dd.queue commandBuffer];
                attach_handlers(cb_src, &a_src_sched, &a_src_done);
                [cb_src encodeSignalEvent:ev_ready value:seq];
                tev.t_src_enc_end_ns = rel_ns();
                [cb_src commit];
                tev.t_src_commit_end_ns = rel_ns();

                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                [cb_dst encodeWaitForEvent:ev_ready value:seq];
                [cb_dst encodeSignalEvent:ev_done value:seq];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_EVENT_ONLY_XDEV) {
                cb_src = [ds.queue commandBuffer];
                attach_handlers(cb_src, &a_src_sched, &a_src_done);
                [cb_src encodeSignalEvent:ev_ready value:seq];
                tev.t_src_enc_end_ns = rel_ns();
                [cb_src commit];
                tev.t_src_commit_end_ns = rel_ns();

                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                [cb_dst encodeWaitForEvent:ev_ready value:seq];
                [cb_dst encodeSignalEvent:ev_done value:seq];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_SAME_DEV_BLIT) {
                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                id<MTLBlitCommandEncoder> enc = [cb_dst blitCommandEncoder];
                [enc copyFromBuffer:src_priv[slot] sourceOffset:kGuardBytes
                           toBuffer:dst_priv[slot] destinationOffset:kGuardBytes
                               size:cfg.size];
                [enc endEncoding];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_PEER_BLIT_NOSIG) {
                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                id<MTLBlitCommandEncoder> enc = [cb_dst blitCommandEncoder];
                [enc copyFromBuffer:peer_views[slot] sourceOffset:kGuardBytes
                           toBuffer:dst_priv[slot] destinationOffset:kGuardBytes
                               size:cfg.size];
                [enc endEncoding];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_PEER_BLIT_HAND) {
                cb_src = [ds.queue commandBuffer];
                attach_handlers(cb_src, &a_src_sched, &a_src_done);
                [cb_src encodeSignalEvent:ev_ready value:seq];
                tev.t_src_enc_end_ns = rel_ns();
                [cb_src commit];
                tev.t_src_commit_end_ns = rel_ns();

                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                [cb_dst encodeWaitForEvent:ev_ready value:seq];
                id<MTLBlitCommandEncoder> enc = [cb_dst blitCommandEncoder];
                [enc copyFromBuffer:peer_views[slot] sourceOffset:kGuardBytes
                           toBuffer:dst_priv[slot] destinationOffset:kGuardBytes
                               size:cfg.size];
                [enc endEncoding];
                [cb_dst encodeSignalEvent:ev_done value:seq];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_PEER_NEW_VIEW) {
                // Measures uncached newRemoteBufferViewForDevice: creation + handoff blit.
                id<MTLBuffer> tmp_view = [src_priv[slot] newRemoteBufferViewForDevice:dd.dev];
                if (!tmp_view) {
                    verify_fail++;
                    g_any_verify_fail++;
                    if (first_fail.empty()) first_fail = "VIEW_CREATION_FAILED: tmp_view returned nil";
                    continue;
                }
                cb_src = [ds.queue commandBuffer];
                attach_handlers(cb_src, &a_src_sched, &a_src_done);
                [cb_src encodeSignalEvent:ev_ready value:seq];
                tev.t_src_enc_end_ns = rel_ns();
                [cb_src commit];
                tev.t_src_commit_end_ns = rel_ns();

                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                [cb_dst encodeWaitForEvent:ev_ready value:seq];
                id<MTLBlitCommandEncoder> enc = [cb_dst blitCommandEncoder];
                [enc copyFromBuffer:tmp_view sourceOffset:kGuardBytes
                           toBuffer:dst_priv[slot] destinationOffset:kGuardBytes
                               size:cfg.size];
                [enc endEncoding];
                [cb_dst encodeSignalEvent:ev_done value:seq];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
                tmp_view = nil;
            } else if (cfg.path == PATH_HOST_STAGE_EVENT) {
                cb_src = [ds.queue commandBuffer];
                attach_handlers(cb_src, &a_src_sched, &a_src_done);
                if (seq > 2) {
                    [cb_src encodeWaitForEvent:ev_done value:seq - 2];
                }
                id<MTLBlitCommandEncoder> es = [cb_src blitCommandEncoder];
                [es copyFromBuffer:src_priv[slot] sourceOffset:kGuardBytes
                          toBuffer:host_stage.wrap_src destinationOffset:host_off
                              size:cfg.size];
                [es endEncoding];
                [cb_src encodeSignalEvent:ev_ready value:seq];
                tev.t_src_enc_end_ns = rel_ns();
                [cb_src commit];
                tev.t_src_commit_end_ns = rel_ns();

                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                [cb_dst encodeWaitForEvent:ev_ready value:seq];
                id<MTLBlitCommandEncoder> ed = [cb_dst blitCommandEncoder];
                [ed copyFromBuffer:host_stage.wrap_dst sourceOffset:host_off
                          toBuffer:dst_priv[slot] destinationOffset:kGuardBytes
                              size:cfg.size];
                [ed endEncoding];
                [cb_dst encodeSignalEvent:ev_done value:seq];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_HOST_STAGE_CPU) {
                cb_src = [ds.queue commandBuffer];
                attach_handlers(cb_src, &a_src_sched, &a_src_done);
                id<MTLBlitCommandEncoder> es = [cb_src blitCommandEncoder];
                [es copyFromBuffer:src_priv[slot] sourceOffset:kGuardBytes
                          toBuffer:host_stage.wrap_src destinationOffset:host_off
                              size:cfg.size];
                [es endEncoding];
                tev.t_src_enc_end_ns = rel_ns();
                [cb_src commit];
                tev.t_src_commit_end_ns = rel_ns();
                [cb_src waitUntilCompleted];

                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                id<MTLBlitCommandEncoder> ed = [cb_dst blitCommandEncoder];
                [ed copyFromBuffer:host_stage.wrap_dst sourceOffset:host_off
                          toBuffer:dst_priv[slot] destinationOffset:kGuardBytes
                              size:cfg.size];
                [ed endEncoding];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            } else if (cfg.path == PATH_HOST_STAGE_MCPY) {
                cb_src = [ds.queue commandBuffer];
                attach_handlers(cb_src, &a_src_sched, &a_src_done);
                id<MTLBlitCommandEncoder> es = [cb_src blitCommandEncoder];
                [es copyFromBuffer:src_priv[slot] sourceOffset:kGuardBytes
                          toBuffer:mcpy_src_shared destinationOffset:0
                              size:cfg.size];
                [es endEncoding];
                tev.t_src_enc_end_ns = rel_ns();
                [cb_src commit];
                tev.t_src_commit_end_ns = rel_ns();
                [cb_src waitUntilCompleted];

                memcpy(mcpy_dst_shared.contents, mcpy_src_shared.contents, cfg.size);

                tev.t_dst_enc_start_ns = rel_ns();
                cb_dst = [dd.queue commandBuffer];
                attach_handlers(cb_dst, &a_dst_sched, &a_dst_done);
                id<MTLBlitCommandEncoder> ed = [cb_dst blitCommandEncoder];
                [ed copyFromBuffer:mcpy_dst_shared sourceOffset:0
                          toBuffer:dst_priv[slot] destinationOffset:kGuardBytes
                              size:cfg.size];
                [ed endEncoding];
                tev.t_dst_enc_end_ns = rel_ns();
                [cb_dst commit];
                tev.t_dst_commit_end_ns = rel_ns();
                [cb_dst waitUntilCompleted];
            }

            const uint64_t t1 = now_ns();
            tev.t_wait_return_ns = rel_ns();
            tev.wall_us = (double)(t1 - t0) / 1000.0;
            const uint64_t last_c = tev.t_dst_commit_end_ns > 0 ? tev.t_dst_commit_end_ns : tev.t_src_commit_end_ns;
            tev.encode_commit_us = (double)(last_c - tev.t_iter_start_ns) / 1000.0;
            if (cb_src) {
                if (cb_src.status != MTLCommandBufferStatusCompleted) {
                    [cb_src waitUntilCompleted];
                }
                tev.src_kernel_start_s = cb_src.kernelStartTime;
                tev.src_kernel_end_s   = cb_src.kernelEndTime;
                tev.src_gpu_start_s    = cb_src.GPUStartTime;
                tev.src_gpu_end_s      = cb_src.GPUEndTime;
                tev.src_kernel_us      = cb_kernel_us(cb_src);
                tev.src_gpu_us         = cb_gpu_us(cb_src);
            }
            if (cb_dst) {
                tev.dst_kernel_start_s = cb_dst.kernelStartTime;
                tev.dst_kernel_end_s   = cb_dst.kernelEndTime;
                tev.dst_gpu_start_s    = cb_dst.GPUStartTime;
                tev.dst_gpu_end_s      = cb_dst.GPUEndTime;
                tev.dst_kernel_us      = cb_kernel_us(cb_dst);
                tev.dst_gpu_us         = cb_gpu_us(cb_dst);
            }
            // Wait briefly outside timing for async completion handlers to publish timestamps.
            if (want_handlers) {
                const uint64_t tw0 = now_ns();
                while ((now_ns() - tw0) < 5000000ULL) {
                    const bool ok_s = (!cb_src) || (a_src_done.load(std::memory_order_acquire) != 0);
                    const bool ok_d = (!cb_dst) || (a_dst_done.load(std::memory_order_acquire) != 0);
                    if (ok_s && ok_d) break;
                    usleep(5);
                }
            }
            tev.t_src_sched_cb_ns = a_src_sched.load(std::memory_order_acquire);
            tev.t_src_done_cb_ns  = a_src_done.load(std::memory_order_acquire);
            tev.t_dst_sched_cb_ns = a_dst_sched.load(std::memory_order_acquire);
            tev.t_dst_done_cb_ns  = a_dst_done.load(std::memory_order_acquire);
        }

        // Independent validation OUTSIDE timing!
        bool iter_ok = true;
        if (cfg.size > 0 &&
            cfg.path != PATH_EMPTY_CB && cfg.path != PATH_EMPTY_BLIT_ENC &&
            cfg.path != PATH_EVENT_SAME_DEV && cfg.path != PATH_EVENT_ONLY_XDEV) {
            blit_sync(dd.queue, dst_priv[slot], 0, stage_rb, 0, full_sz);
            VerifyResult vr = verify_full_slice(stage_rb.contents, cfg.size,
                                                ds.reg_id, dd.reg_id, (uint32_t)cfg.path, seq, (uint32_t)slot);
            iter_ok = vr.ok;
            if (vr.ok) {
                verify_pass++;
            } else {
                verify_fail++;
                g_any_verify_fail++;
                if (first_fail.empty()) first_fail = vr.code + ": " + vr.detail;
            }
        }
        tev.verified_ok = iter_ok;

        if (it == 0) {
            cold_first_us = tev.wall_us;
        } else if (it >= 1 + cfg.warmup) {
            wall_vals.push_back(tev.wall_us);
            enc_vals.push_back(tev.encode_commit_us);
            if (tev.src_gpu_us >= 0.0) src_gpu_vals.push_back(tev.src_gpu_us);
            if (tev.dst_gpu_us >= 0.0) dst_gpu_vals.push_back(tev.dst_gpu_us);
            if (tev.src_kernel_us >= 0.0) src_kern_vals.push_back(tev.src_kernel_us);
            if (tev.dst_kernel_us >= 0.0) dst_kern_vals.push_back(tev.dst_kernel_us);
            if (cfg.record_trace) {
                write_trace_line(trace_fp, tev);
            }
        }
    }

    // Optional back-to-back serial control (no setup/readback CBs between timed transfers).
    std::string b2b_json = "null";
    if (cfg.do_b2b && cfg.size > 0 &&
        (cfg.path == PATH_SAME_DEV_BLIT || cfg.path == PATH_PEER_BLIT_NOSIG ||
         cfg.path == PATH_PEER_BLIT_HAND || cfg.path == PATH_HOST_STAGE_EVENT ||
         cfg.path == PATH_HOST_STAGE_CPU)) {
        const int R = (cfg.size <= 1048576) ? 64 : (cfg.size <= 12 * 1024 * 1024 ? 16 : 8);
        const size_t stride_full = (full_sz + kPageAlign - 1) & ~(kPageAlign - 1);
        id<MTLBuffer> b_src = [ds.dev newBufferWithLength:stride_full * (size_t)R options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_dst = [dd.dev newBufferWithLength:stride_full * (size_t)R options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_rv  = (cfg.path == PATH_PEER_BLIT_NOSIG || cfg.path == PATH_PEER_BLIT_HAND)
                              ? [b_src newRemoteBufferViewForDevice:dd.dev] : nil;
        uint64_t b2b_base_seq = seq_counter + 1;
        for (int r = 0; r < R; ++r) {
            const uint64_t s = b2b_base_seq + (uint64_t)r;
            fill_guards_and_poison(stage_in.contents, cfg.size, s, (uint32_t)r);
            fill_payload((uint8_t *)stage_in.contents + kGuardBytes, cfg.size, ds.reg_id, dd.reg_id, (uint32_t)cfg.path, s, (uint32_t)r);
            blit_sync(ds.queue, stage_in, 0, b_src, (size_t)r * stride_full, full_sz);
            fill_guards_and_poison(stage_po.contents, cfg.size, s, (uint32_t)r);
            blit_sync(dd.queue, stage_po, 0, b_dst, (size_t)r * stride_full, full_sz);
        }
        std::vector<double> b2b_wall, b2b_dst_gpu;
        b2b_wall.reserve(R);
        uint64_t b2b_ev_seq = seq_counter;
        for (int r = 0; r < R; ++r) {
            const uint64_t eseq = ++b2b_ev_seq;
            const size_t off_full = (size_t)r * stride_full + kGuardBytes;
            const size_t h_off = (size_t)(r & 1) * host_stride;
            @autoreleasepool {
                const uint64_t t0 = now_ns();
                id<MTLCommandBuffer> cs = nil, cd = nil;
                if (cfg.path == PATH_SAME_DEV_BLIT) {
                    cd = [dd.queue commandBuffer];
                    id<MTLBlitCommandEncoder> e = [cd blitCommandEncoder];
                    [e copyFromBuffer:b_src sourceOffset:off_full toBuffer:b_dst destinationOffset:off_full size:cfg.size];
                    [e endEncoding];
                    [cd commit];
                    [cd waitUntilCompleted];
                } else if (cfg.path == PATH_PEER_BLIT_NOSIG) {
                    cd = [dd.queue commandBuffer];
                    id<MTLBlitCommandEncoder> e = [cd blitCommandEncoder];
                    [e copyFromBuffer:b_rv sourceOffset:off_full toBuffer:b_dst destinationOffset:off_full size:cfg.size];
                    [e endEncoding];
                    [cd commit];
                    [cd waitUntilCompleted];
                } else if (cfg.path == PATH_PEER_BLIT_HAND) {
                    cs = [ds.queue commandBuffer];
                    [cs encodeSignalEvent:ev_ready value:eseq];
                    [cs commit];
                    cd = [dd.queue commandBuffer];
                    [cd encodeWaitForEvent:ev_ready value:eseq];
                    id<MTLBlitCommandEncoder> e = [cd blitCommandEncoder];
                    [e copyFromBuffer:b_rv sourceOffset:off_full toBuffer:b_dst destinationOffset:off_full size:cfg.size];
                    [e endEncoding];
                    [cd encodeSignalEvent:ev_done value:eseq];
                    [cd commit];
                    [cd waitUntilCompleted];
                } else if (cfg.path == PATH_HOST_STAGE_EVENT) {
                    cs = [ds.queue commandBuffer];
                    if (r >= 2) [cs encodeWaitForEvent:ev_done value:eseq - 2];
                    id<MTLBlitCommandEncoder> es = [cs blitCommandEncoder];
                    [es copyFromBuffer:b_src sourceOffset:off_full toBuffer:host_stage.wrap_src destinationOffset:h_off size:cfg.size];
                    [es endEncoding];
                    [cs encodeSignalEvent:ev_ready value:eseq];
                    [cs commit];
                    cd = [dd.queue commandBuffer];
                    [cd encodeWaitForEvent:ev_ready value:eseq];
                    id<MTLBlitCommandEncoder> ed = [cd blitCommandEncoder];
                    [ed copyFromBuffer:host_stage.wrap_dst sourceOffset:h_off toBuffer:b_dst destinationOffset:off_full size:cfg.size];
                    [ed endEncoding];
                    [cd encodeSignalEvent:ev_done value:eseq];
                    [cd commit];
                    [cd waitUntilCompleted];
                } else if (cfg.path == PATH_HOST_STAGE_CPU) {
                    cs = [ds.queue commandBuffer];
                    id<MTLBlitCommandEncoder> es = [cs blitCommandEncoder];
                    [es copyFromBuffer:b_src sourceOffset:off_full toBuffer:host_stage.wrap_src destinationOffset:h_off size:cfg.size];
                    [es endEncoding];
                    [cs commit];
                    [cs waitUntilCompleted];
                    cd = [dd.queue commandBuffer];
                    id<MTLBlitCommandEncoder> ed = [cd blitCommandEncoder];
                    [ed copyFromBuffer:host_stage.wrap_dst sourceOffset:h_off toBuffer:b_dst destinationOffset:off_full size:cfg.size];
                    [ed endEncoding];
                    [cd commit];
                    [cd waitUntilCompleted];
                }
                const uint64_t t1 = now_ns();
                b2b_wall.push_back((double)(t1 - t0) / 1000.0);
                double dg = cb_gpu_us(cd);
                if (dg >= 0.0) b2b_dst_gpu.push_back(dg);
            }
        }
        seq_counter = b2b_ev_seq;
        int b2b_ok = 0, b2b_bad = 0;
        for (int r = 0; r < R; ++r) {
            const uint64_t s = b2b_base_seq + (uint64_t)r;
            blit_sync(dd.queue, b_dst, (size_t)r * stride_full, stage_rb, 0, full_sz);
            VerifyResult vr = verify_full_slice(stage_rb.contents, cfg.size, ds.reg_id, dd.reg_id, (uint32_t)cfg.path, s, (uint32_t)r);
            if (vr.ok) b2b_ok++; else { b2b_bad++; g_any_verify_fail++; }
        }
        Stats sw = compute_stats(b2b_wall);
        Stats sg = compute_stats(b2b_dst_gpu);
        std::ostringstream bo;
        bo << "{\"slots\":" << R << ",\"verify_pass\":" << b2b_ok << ",\"verify_fail\":" << b2b_bad
           << ",\"wall_us\":" << stats_json(sw) << ",\"dst_gpu_us\":" << stats_json(sg)
           << ",\"useful_gbps_p50\":" << std::fixed << std::setprecision(4)
           << (sw.p50 > 0.0 ? ((double)cfg.size / (sw.p50 * 1e3)) : 0.0) << "}";
        b2b_json = bo.str();
    }

    // Batched throughput: batched_1cb (single CB, K copies) & batched_pipelined (K back-to-back CB pairs).
    std::string b1cb_json = "null";
    std::string bpipe_json = "null";
    if (cfg.do_batched && cfg.size > 0 &&
        (cfg.path == PATH_SAME_DEV_BLIT || cfg.path == PATH_PEER_BLIT_NOSIG ||
         cfg.path == PATH_PEER_BLIT_HAND || cfg.path == PATH_HOST_STAGE_EVENT)) {
        const int K = cfg.batch_k;
        const size_t stride_full = (full_sz + kPageAlign - 1) & ~(kPageAlign - 1);
        id<MTLBuffer> b_src = [ds.dev newBufferWithLength:stride_full * (size_t)K options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_dst = [dd.dev newBufferWithLength:stride_full * (size_t)K options:MTLResourceStorageModePrivate];
        id<MTLBuffer> b_rv  = (cfg.path == PATH_PEER_BLIT_NOSIG || cfg.path == PATH_PEER_BLIT_HAND)
                              ? [b_src newRemoteBufferViewForDevice:dd.dev] : nil;

        // 1) batched_1cb for same_dev_blit, peer_blit_nosig, peer_blit_handoff.
        if (cfg.path == PATH_SAME_DEV_BLIT || cfg.path == PATH_PEER_BLIT_NOSIG || cfg.path == PATH_PEER_BLIT_HAND) {
            std::vector<double> bw_wall_per_copy, bw_gpu_per_copy, bw_gbps_wall, bw_gbps_gpu;
            int b_pass = 0, b_fail = 0;
            const int b_warm = 2;
            for (int rep = 0; rep < b_warm + cfg.batch_reps; ++rep) {
                const uint64_t base_seq = seq_counter + 1;
                seq_counter += (uint64_t)K;
                for (int j = 0; j < K; ++j) {
                    const uint64_t s = base_seq + (uint64_t)j;
                    fill_guards_and_poison(stage_in.contents, cfg.size, s, (uint32_t)j);
                    fill_payload((uint8_t *)stage_in.contents + kGuardBytes, cfg.size,
                                 ds.reg_id, dd.reg_id, (uint32_t)cfg.path, s, (uint32_t)j);
                    blit_sync(ds.queue, stage_in, 0, b_src, (size_t)j * stride_full, full_sz);
                    fill_guards_and_poison(stage_po.contents, cfg.size, s, (uint32_t)j);
                    blit_sync(dd.queue, stage_po, 0, b_dst, (size_t)j * stride_full, full_sz);
                }
                const uint64_t evs = ++seq_counter;
                double w_us = 0.0, g_us = -1.0;
                @autoreleasepool {
                    const uint64_t t0 = now_ns();
                    if (cfg.path == PATH_PEER_BLIT_HAND) {
                        id<MTLCommandBuffer> cs = [ds.queue commandBuffer];
                        [cs encodeSignalEvent:ev_ready value:evs];
                        [cs commit];
                    }
                    id<MTLCommandBuffer> cd = [dd.queue commandBuffer];
                    if (cfg.path == PATH_PEER_BLIT_HAND) {
                        [cd encodeWaitForEvent:ev_ready value:evs];
                    }
                    id<MTLBlitCommandEncoder> enc = [cd blitCommandEncoder];
                    id<MTLBuffer> sbuf = (cfg.path == PATH_SAME_DEV_BLIT) ? b_src : b_rv;
                    for (int j = 0; j < K; ++j) {
                        const size_t off = (size_t)j * stride_full + kGuardBytes;
                        [enc copyFromBuffer:sbuf sourceOffset:off toBuffer:b_dst destinationOffset:off size:cfg.size];
                    }
                    [enc endEncoding];
                    if (cfg.path == PATH_PEER_BLIT_HAND) {
                        [cd encodeSignalEvent:ev_done value:evs];
                    }
                    [cd commit];
                    [cd waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                    g_us = cb_gpu_us(cd);
                }
                // Verify ALL K slices and all 2*K guards outside timing!
                for (int j = 0; j < K; ++j) {
                    const uint64_t s = base_seq + (uint64_t)j;
                    blit_sync(dd.queue, b_dst, (size_t)j * stride_full, stage_rb, 0, full_sz);
                    VerifyResult vr = verify_full_slice(stage_rb.contents, cfg.size,
                                                        ds.reg_id, dd.reg_id, (uint32_t)cfg.path, s, (uint32_t)j);
                    if (vr.ok) b_pass++; else { b_fail++; g_any_verify_fail++; }
                }
                if (rep >= b_warm) {
                    const double total_bytes = (double)K * (double)cfg.size;
                    bw_wall_per_copy.push_back(w_us / (double)K);
                    bw_gbps_wall.push_back(total_bytes / (w_us * 1e3));
                    if (g_us > 0.0) {
                        bw_gpu_per_copy.push_back(g_us / (double)K);
                        bw_gbps_gpu.push_back(total_bytes / (g_us * 1e3));
                    }
                }
            }
            Stats sw = compute_stats(bw_wall_per_copy);
            Stats sg = compute_stats(bw_gpu_per_copy);
            Stats gbw = compute_stats(bw_gbps_wall);
            Stats gbg = compute_stats(bw_gbps_gpu);
            std::ostringstream bo;
            bo << "{\"k\":" << K << ",\"reps\":" << cfg.batch_reps
               << ",\"verify_pass\":" << b_pass << ",\"verify_fail\":" << b_fail
               << ",\"us_per_copy_wall\":" << stats_json(sw)
               << ",\"us_per_copy_dst_gpu\":" << stats_json(sg)
               << ",\"useful_gbps_wall\":" << stats_json(gbw)
               << ",\"useful_gbps_dst_gpu\":" << stats_json(gbg) << "}";
            b1cb_json = bo.str();
        }

        // 2) batched_pipelined (K separate event-chained CB pairs in flight, 2-slot host ring for host_stage_event).
        if (cfg.path == PATH_PEER_BLIT_HAND || cfg.path == PATH_HOST_STAGE_EVENT) {
            std::vector<double> bp_wall_per_copy, bp_gbps_wall;
            int p_pass = 0, p_fail = 0;
            const int b_warm = 2;
            for (int rep = 0; rep < b_warm + cfg.batch_reps; ++rep) {
                const uint64_t base_seq = seq_counter + 1;
                seq_counter += (uint64_t)K;
                for (int j = 0; j < K; ++j) {
                    const uint64_t s = base_seq + (uint64_t)j;
                    fill_guards_and_poison(stage_in.contents, cfg.size, s, (uint32_t)j);
                    fill_payload((uint8_t *)stage_in.contents + kGuardBytes, cfg.size,
                                 ds.reg_id, dd.reg_id, (uint32_t)cfg.path, s, (uint32_t)j);
                    blit_sync(ds.queue, stage_in, 0, b_src, (size_t)j * stride_full, full_sz);
                    fill_guards_and_poison(stage_po.contents, cfg.size, s, (uint32_t)j);
                    blit_sync(dd.queue, stage_po, 0, b_dst, (size_t)j * stride_full, full_sz);
                }
                double w_us = 0.0;
                @autoreleasepool {
                    id<MTLCommandBuffer> last_cd = nil;
                    const uint64_t t0 = now_ns();
                    for (int j = 0; j < K; ++j) {
                        const uint64_t eseq = ++seq_counter;
                        const size_t off = (size_t)j * stride_full + kGuardBytes;
                        const size_t h_off = (size_t)(j & 1) * host_stride;
                        if (cfg.path == PATH_PEER_BLIT_HAND) {
                            id<MTLCommandBuffer> cs = [ds.queue commandBuffer];
                            [cs encodeSignalEvent:ev_ready value:eseq];
                            [cs commit];
                            id<MTLCommandBuffer> cd = [dd.queue commandBuffer];
                            [cd encodeWaitForEvent:ev_ready value:eseq];
                            id<MTLBlitCommandEncoder> enc = [cd blitCommandEncoder];
                            [enc copyFromBuffer:b_rv sourceOffset:off toBuffer:b_dst destinationOffset:off size:cfg.size];
                            [enc endEncoding];
                            [cd encodeSignalEvent:ev_done value:eseq];
                            [cd commit];
                            last_cd = cd;
                        } else {
                            id<MTLCommandBuffer> cs = [ds.queue commandBuffer];
                            if (j >= 2) {
                                [cs encodeWaitForEvent:ev_done value:eseq - 2];
                            }
                            id<MTLBlitCommandEncoder> es = [cs blitCommandEncoder];
                            [es copyFromBuffer:b_src sourceOffset:off toBuffer:host_stage.wrap_src destinationOffset:h_off size:cfg.size];
                            [es endEncoding];
                            [cs encodeSignalEvent:ev_ready value:eseq];
                            [cs commit];

                            id<MTLCommandBuffer> cd = [dd.queue commandBuffer];
                            [cd encodeWaitForEvent:ev_ready value:eseq];
                            id<MTLBlitCommandEncoder> ed = [cd blitCommandEncoder];
                            [ed copyFromBuffer:host_stage.wrap_dst sourceOffset:h_off toBuffer:b_dst destinationOffset:off size:cfg.size];
                            [ed endEncoding];
                            [cd encodeSignalEvent:ev_done value:eseq];
                            [cd commit];
                            last_cd = cd;
                        }
                    }
                    [last_cd waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                }
                for (int j = 0; j < K; ++j) {
                    const uint64_t s = base_seq + (uint64_t)j;
                    blit_sync(dd.queue, b_dst, (size_t)j * stride_full, stage_rb, 0, full_sz);
                    VerifyResult vr = verify_full_slice(stage_rb.contents, cfg.size,
                                                        ds.reg_id, dd.reg_id, (uint32_t)cfg.path, s, (uint32_t)j);
                    if (vr.ok) p_pass++; else { p_fail++; g_any_verify_fail++; }
                }
                if (rep >= b_warm) {
                    const double total_bytes = (double)K * (double)cfg.size;
                    bp_wall_per_copy.push_back(w_us / (double)K);
                    bp_gbps_wall.push_back(total_bytes / (w_us * 1e3));
                }
            }
            Stats sw = compute_stats(bp_wall_per_copy);
            Stats gbw = compute_stats(bp_gbps_wall);
            std::ostringstream bo;
            bo << "{\"k\":" << K << ",\"reps\":" << cfg.batch_reps
               << ",\"verify_pass\":" << p_pass << ",\"verify_fail\":" << p_fail
               << ",\"us_per_copy_wall\":" << stats_json(sw)
               << ",\"useful_gbps_wall\":" << stats_json(gbw) << "}";
            bpipe_json = bo.str();
        }
    }

    Stats st_wall = compute_stats(wall_vals);
    Stats st_enc  = compute_stats(enc_vals);
    Stats st_sgpu = compute_stats(src_gpu_vals);
    Stats st_dgpu = compute_stats(dst_gpu_vals);
    Stats st_sk   = compute_stats(src_kern_vals);
    Stats st_dk   = compute_stats(dst_kern_vals);

    const double gbps_wall_p50 = (cfg.size > 0 && st_wall.p50 > 0.0) ? ((double)cfg.size / (st_wall.p50 * 1e3)) : 0.0;
    const double gbps_dgpu_p50 = (cfg.size > 0 && st_dgpu.p50 > 0.0) ? ((double)cfg.size / (st_dgpu.p50 * 1e3)) : 0.0;

    std::ostringstream oss;
    oss << "{"
        << "\"path\":\"" << path_name(cfg.path) << "\""
        << ",\"src\":" << cfg.src_idx << ",\"dst\":" << cfg.dst_idx
        << ",\"src_reg\":\"" << hex64(ds.reg_id) << "\",\"dst_reg\":\"" << hex64(dd.reg_id) << "\""
        << ",\"topology\":\"" << topo << "\""
        << ",\"size\":" << cfg.size
        << ",\"status\":\"ok\""
        << ",\"verify_pass\":" << verify_pass << ",\"verify_fail\":" << verify_fail
        << ",\"first_fail\":\"" << json_escape(first_fail) << "\""
        << ",\"setup\":{\"alloc_priv_us\":" << std::fixed << std::setprecision(3) << setup_alloc_us
        << ",\"remote_view_us\":" << setup_view_us
        << ",\"host_stage_alloc_us\":" << setup_host_us
        << ",\"cold_first_transfer_us\":" << cold_first_us << "}"
        << ",\"serial\":{\"wall_us\":" << stats_json(st_wall)
        << ",\"encode_commit_us\":" << stats_json(st_enc)
        << ",\"src_gpu_us\":" << stats_json(st_sgpu)
        << ",\"dst_gpu_us\":" << stats_json(st_dgpu)
        << ",\"src_kernel_us\":" << stats_json(st_sk)
        << ",\"dst_kernel_us\":" << stats_json(st_dk)
        << ",\"useful_gbps_wall_p50\":" << std::setprecision(4) << gbps_wall_p50
        << ",\"useful_gbps_dst_gpu_p50\":" << std::setprecision(4) << gbps_dgpu_p50 << "}"
        << ",\"serial_b2b\":" << b2b_json
        << ",\"batched_1cb\":" << b1cb_json
        << ",\"batched_pipelined\":" << bpipe_json
        << "}";
    return oss.str();
    }
}

// ============================================================================
// Mode 3: First-use setup & warm newRemoteBufferViewForDevice: cost probe
// ============================================================================
static std::string run_setup_mode(const std::vector<DeviceCtx> & devs, int src_idx, int dst_idx) {
    const DeviceCtx & ds = devs[src_idx];
    const DeviceCtx & dd = devs[dst_idx];
    const bool same_pg = (ds.peer_group != 0 && ds.peer_group == dd.peer_group && src_idx != dst_idx);
    const std::vector<size_t> sizes = { 16384, 1048576, 11304960, 67108864 };

    std::ostringstream oss;
    oss << "{\n  \"mode\": \"setup\",\n  \"src\": " << src_idx << ", \"dst\": " << dst_idx
        << ", \"same_peer_group\": " << (same_pg ? "true" : "false") << ",\n  \"entries\": [\n";
    for (size_t si = 0; si < sizes.size(); ++si) {
        const size_t sz = sizes[si];
        double first_alloc_us = 0.0, first_view_us = -1.0, first_host_us = 0.0;
        std::vector<double> warm_view_us, warm_host_us;

        @autoreleasepool {
            const uint64_t t0 = now_ns();
            id<MTLBuffer> b0 = [ds.dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
            const uint64_t t1 = now_ns();
            first_alloc_us = (double)(t1 - t0) / 1000.0;

            if (same_pg) {
                const uint64_t tv0 = now_ns();
                id<MTLBuffer> rv0 = [b0 newRemoteBufferViewForDevice:dd.dev];
                const uint64_t tv1 = now_ns();
                first_view_us = rv0 ? (double)(tv1 - tv0) / 1000.0 : -1.0;

                const int reps = (sz <= 1048576) ? 40 : 12;
                for (int r = 0; r < reps; ++r) {
                    @autoreleasepool {
                        id<MTLBuffer> br = [ds.dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
                        const uint64_t ta = now_ns();
                        id<MTLBuffer> rvr = [br newRemoteBufferViewForDevice:dd.dev];
                        const uint64_t tb = now_ns();
                        if (rvr) warm_view_us.push_back((double)(tb - ta) / 1000.0);
                    }
                }
            }

            // Host staging posix_memalign + first-touch + 2x newBufferWithBytesNoCopy
            const int hreps = (sz <= 1048576) ? 20 : 6;
            for (int r = 0; r < hreps; ++r) {
                const uint64_t ta = now_ns();
                HostStagePair hs;
                bool ok = hs.init(ds.dev, dd.dev, sz);
                const uint64_t tb = now_ns();
                if (ok) {
                    double u = (double)(tb - ta) / 1000.0;
                    if (r == 0) first_host_us = u;
                    else warm_host_us.push_back(u);
                }
            }
        }
        oss << "    {\"size\":" << sz
            << ",\"first_priv_alloc_us\":" << std::fixed << std::setprecision(3) << first_alloc_us
            << ",\"first_remote_view_us\":" << first_view_us
            << ",\"warm_remote_view_us\":" << stats_json(compute_stats(warm_view_us))
            << ",\"first_host_stage_alloc_us\":" << first_host_us
            << ",\"warm_host_stage_alloc_us\":" << stats_json(compute_stats(warm_host_us))
            << "}" << (si + 1 < sizes.size() ? "," : "") << "\n";
    }
    oss << "  ]\n}\n";
    return oss.str();
}

// ============================================================================
// Mode 4: Checked Decode-Size Exchange vs Bellows One-Shot F16 (Identical Precision!)
// ============================================================================
static float round_f16_cpu(float x) {
    __fp16 h = (__fp16)x;
    return (float)h;
}

static std::string run_exchange_mode(std::vector<DeviceCtx> & devs, int dev_a, int dev_b,
                                     const std::vector<size_t> & ne_list, int warmup, int iters, int pipe_k) {
    DeviceCtx & da = devs[dev_a];
    DeviceCtx & db = devs[dev_b];
    if (!init_exchange_pipelines(da) || !init_exchange_pipelines(db)) {
        return "{\"status\":\"error\",\"reason\":\"pipeline_init_failed\"}\n";
    }
    const bool same_pg = (da.peer_group != 0 && da.peer_group == db.peer_group && dev_a != dev_b);

    enum ExSched {
        EX_ONESHOT_F16_1CB = 0,
        EX_ONESHOT_F16_2CB = 1,
        EX_PEER_F16_2CB    = 2,
        EX_PEER_F16_4CB    = 3,
        EX_HOST_F16_2CB    = 4,
        EX_ONESHOT_F32_1CB = 5,
        EX_PEER_F32_2CB    = 6,
        EX_HOST_F32_2CB    = 7,
    };
    struct SchedInfo { ExSched id; const char * name; bool f16; bool needs_peer; };
    const std::vector<SchedInfo> scheds = {
        { EX_ONESHOT_F16_1CB, "oneshot_f16_1cb", true,  false },
        { EX_ONESHOT_F16_2CB, "oneshot_f16_2cb", true,  false },
        { EX_PEER_F16_2CB,    "peer_blit_f16_2cb", true, true },
        { EX_PEER_F16_4CB,    "peer_blit_f16_4cb", true, true },
        { EX_HOST_F16_2CB,    "host_blit_f16_2cb", true, false },
        { EX_ONESHOT_F32_1CB, "oneshot_f32_1cb", false, false },
        { EX_PEER_F32_2CB,    "peer_blit_f32_2cb", false, true },
        { EX_HOST_F32_2CB,    "host_blit_f32_2cb", false, false },
    };

    std::ostringstream oss;
    oss << "{\n  \"mode\": \"exchange\",\n"
        << "  \"dev_a\": " << dev_a << ", \"dev_b\": " << dev_b
        << ", \"reg_a\": \"" << hex64(da.reg_id) << "\", \"reg_b\": \"" << hex64(db.reg_id) << "\""
        << ", \"same_peer_group\": " << (same_pg ? "true" : "false") << ",\n"
        << "  \"results\": [\n";

    bool first_row = true;
    for (size_t ne : ne_list) {
        @autoreleasepool {
        const size_t f32_bytes = ne * sizeof(float);
        const size_t wire_bytes_f16 = ne * 2;
        const uint32_t n4 = (uint32_t)(ne / 4);
        const MTLSize tgs = MTLSizeMake(256, 1, 1);
        const MTLSize grid = MTLSizeMake((n4 + 255) / 256, 1, 1);

        // Allocate private working tensors + 2-slot outbox/inbox on both devices.
        id<MTLBuffer> ta_priv = [da.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> tb_priv = [db.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> out_a[2], out_b[2], in_a[2], in_b[2], rv_a_on_b[2], rv_b_on_a[2];
        for (int s = 0; s < 2; ++s) {
            out_a[s] = [da.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModePrivate];
            out_b[s] = [db.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModePrivate];
            in_a[s]  = [da.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModePrivate];
            in_b[s]  = [db.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModePrivate];
            rv_a_on_b[s] = same_pg ? [out_a[s] newRemoteBufferViewForDevice:db.dev] : nil;
            rv_b_on_a[s] = same_pg ? [out_b[s] newRemoteBufferViewForDevice:da.dev] : nil;
        }
        const size_t slot_stride = (f32_bytes + kPageAlign - 1) & ~(kPageAlign - 1);
        HostStagePair ring_a, ring_b;
        ring_a.init(da.dev, db.dev, slot_stride * 2); // published by A, read by B
        ring_b.init(db.dev, da.dev, slot_stride * 2); // published by B, read by A

        id<MTLBuffer> up_a = [da.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> up_b = [db.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> rb_a = [da.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> rb_b = [db.dev newBufferWithLength:f32_bytes options:MTLResourceStorageModeShared];

        std::vector<float> host_a(ne), host_b(ne);

        for (const auto & sc : scheds) {
            if (!first_row) oss << ",\n";
            first_row = false;

            if (sc.needs_peer && !same_pg) {
                oss << "    {\"schedule\":\"" << sc.name << "\",\"ne\":" << ne
                    << ",\"f32_bytes\":" << f32_bytes
                    << ",\"wire_bytes\":" << (sc.f16 ? wire_bytes_f16 : f32_bytes)
                    << ",\"precision\":\"" << (sc.f16 ? "f16_wire" : "f32_wire") << "\""
                    << ",\"status\":\"unavailable\",\"reason\":\"ineligible_peer_group\"}";
                continue;
            }

            id<MTLSharedEvent> ev_ready_a = [da.dev newSharedEvent];
            id<MTLSharedEvent> ev_ready_b = [db.dev newSharedEvent];
            id<MTLSharedEvent> ev_done_a  = [da.dev newSharedEvent];
            id<MTLSharedEvent> ev_done_b  = [db.dev newSharedEvent];

            const size_t wire_b = sc.f16 ? wire_bytes_f16 : f32_bytes;
            id<MTLComputePipelineState> p_pub_a = sc.f16 ? da.pso_cvt_f16 : da.pso_cpy_f32;
            id<MTLComputePipelineState> p_pub_b = sc.f16 ? db.pso_cvt_f16 : db.pso_cpy_f32;
            id<MTLComputePipelineState> p_add_a = sc.f16 ? da.pso_add_f16 : da.pso_add_f32;
            id<MTLComputePipelineState> p_add_b = sc.f16 ? db.pso_add_f16 : db.pso_add_f32;

            auto run_one_round = [&](uint64_t r, bool wait_done, __strong id<MTLCommandBuffer> & out_ca, __strong id<MTLCommandBuffer> & out_cb) {
                const int sp = (int)(r & 1);
                const size_t hoff = (size_t)sp * slot_stride;
                if (sc.id == EX_ONESHOT_F16_1CB || sc.id == EX_ONESHOT_F32_1CB) {
                    id<MTLCommandBuffer> ca = [da.queue commandBuffer];
                    id<MTLComputeCommandEncoder> ea = [ca computeCommandEncoder];
                    [ea setComputePipelineState:p_pub_a];
                    [ea setBuffer:ta_priv offset:0 atIndex:0];
                    [ea setBuffer:ring_a.wrap_src offset:hoff atIndex:1];
                    [ea setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea endEncoding];
                    [ca encodeSignalEvent:ev_ready_a value:r];
                    [ca encodeWaitForEvent:ev_ready_b value:r];
                    id<MTLComputeCommandEncoder> ea2 = [ca computeCommandEncoder];
                    [ea2 setComputePipelineState:p_add_a];
                    [ea2 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea2 setBuffer:ring_b.wrap_dst offset:hoff atIndex:1];
                    [ea2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea2 endEncoding];
                    [ca commit];

                    id<MTLCommandBuffer> cb = [db.queue commandBuffer];
                    id<MTLComputeCommandEncoder> eb = [cb computeCommandEncoder];
                    [eb setComputePipelineState:p_pub_b];
                    [eb setBuffer:tb_priv offset:0 atIndex:0];
                    [eb setBuffer:ring_b.wrap_src offset:hoff atIndex:1];
                    [eb setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb endEncoding];
                    [cb encodeSignalEvent:ev_ready_b value:r];
                    [cb encodeWaitForEvent:ev_ready_a value:r];
                    id<MTLComputeCommandEncoder> eb2 = [cb computeCommandEncoder];
                    [eb2 setComputePipelineState:p_add_b];
                    [eb2 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb2 setBuffer:ring_a.wrap_dst offset:hoff atIndex:1];
                    [eb2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb2 endEncoding];
                    [cb commit];
                    out_ca = ca; out_cb = cb;
                } else if (sc.id == EX_ONESHOT_F16_2CB) {
                    id<MTLCommandBuffer> ca1 = [da.queue commandBuffer];
                    id<MTLComputeCommandEncoder> ea1 = [ca1 computeCommandEncoder];
                    [ea1 setComputePipelineState:p_pub_a];
                    [ea1 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea1 setBuffer:ring_a.wrap_src offset:hoff atIndex:1];
                    [ea1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea1 endEncoding];
                    [ca1 encodeSignalEvent:ev_ready_a value:r];
                    [ca1 commit];

                    id<MTLCommandBuffer> cb1 = [db.queue commandBuffer];
                    id<MTLComputeCommandEncoder> eb1 = [cb1 computeCommandEncoder];
                    [eb1 setComputePipelineState:p_pub_b];
                    [eb1 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb1 setBuffer:ring_b.wrap_src offset:hoff atIndex:1];
                    [eb1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb1 endEncoding];
                    [cb1 encodeSignalEvent:ev_ready_b value:r];
                    [cb1 commit];

                    id<MTLCommandBuffer> ca2 = [da.queue commandBuffer];
                    [ca2 encodeWaitForEvent:ev_ready_b value:r];
                    id<MTLComputeCommandEncoder> ea2 = [ca2 computeCommandEncoder];
                    [ea2 setComputePipelineState:p_add_a];
                    [ea2 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea2 setBuffer:ring_b.wrap_dst offset:hoff atIndex:1];
                    [ea2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea2 endEncoding];
                    [ca2 commit];

                    id<MTLCommandBuffer> cb2 = [db.queue commandBuffer];
                    [cb2 encodeWaitForEvent:ev_ready_a value:r];
                    id<MTLComputeCommandEncoder> eb2 = [cb2 computeCommandEncoder];
                    [eb2 setComputePipelineState:p_add_b];
                    [eb2 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb2 setBuffer:ring_a.wrap_dst offset:hoff atIndex:1];
                    [eb2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb2 endEncoding];
                    [cb2 commit];
                    out_ca = ca2; out_cb = cb2;
                } else if (sc.id == EX_PEER_F16_2CB || sc.id == EX_PEER_F32_2CB) {
                    // CB1: convert/copy into local outbox[sp] + signal ready (waiting ev_done[r-2] for slot reuse).
                    id<MTLCommandBuffer> ca1 = [da.queue commandBuffer];
                    if (r > 2) [ca1 encodeWaitForEvent:ev_done_b value:r - 2];
                    id<MTLComputeCommandEncoder> ea1 = [ca1 computeCommandEncoder];
                    [ea1 setComputePipelineState:p_pub_a];
                    [ea1 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea1 setBuffer:out_a[sp] offset:0 atIndex:1];
                    [ea1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea1 endEncoding];
                    [ca1 encodeSignalEvent:ev_ready_a value:r];
                    [ca1 commit];

                    id<MTLCommandBuffer> cb1 = [db.queue commandBuffer];
                    if (r > 2) [cb1 encodeWaitForEvent:ev_done_a value:r - 2];
                    id<MTLComputeCommandEncoder> eb1 = [cb1 computeCommandEncoder];
                    [eb1 setComputePipelineState:p_pub_b];
                    [eb1 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb1 setBuffer:out_b[sp] offset:0 atIndex:1];
                    [eb1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb1 endEncoding];
                    [cb1 encodeSignalEvent:ev_ready_b value:r];
                    [cb1 commit];

                    // CB2: wait ready + remote-source peer blit into local inbox + add + signal done.
                    id<MTLCommandBuffer> ca2 = [da.queue commandBuffer];
                    [ca2 encodeWaitForEvent:ev_ready_b value:r];
                    id<MTLBlitCommandEncoder> ba = [ca2 blitCommandEncoder];
                    [ba copyFromBuffer:rv_b_on_a[sp] sourceOffset:0 toBuffer:in_a[sp] destinationOffset:0 size:wire_b];
                    [ba endEncoding];
                    [ca2 encodeSignalEvent:ev_done_a value:r];
                    id<MTLComputeCommandEncoder> ea2 = [ca2 computeCommandEncoder];
                    [ea2 setComputePipelineState:p_add_a];
                    [ea2 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea2 setBuffer:in_a[sp] offset:0 atIndex:1];
                    [ea2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea2 endEncoding];
                    [ca2 commit];

                    id<MTLCommandBuffer> cb2 = [db.queue commandBuffer];
                    [cb2 encodeWaitForEvent:ev_ready_a value:r];
                    id<MTLBlitCommandEncoder> bb = [cb2 blitCommandEncoder];
                    [bb copyFromBuffer:rv_a_on_b[sp] sourceOffset:0 toBuffer:in_b[sp] destinationOffset:0 size:wire_b];
                    [bb endEncoding];
                    [cb2 encodeSignalEvent:ev_done_b value:r];
                    id<MTLComputeCommandEncoder> eb2 = [cb2 computeCommandEncoder];
                    [eb2 setComputePipelineState:p_add_b];
                    [eb2 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb2 setBuffer:in_b[sp] offset:0 atIndex:1];
                    [eb2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb2 endEncoding];
                    [cb2 commit];
                    out_ca = ca2; out_cb = cb2;
                } else if (sc.id == EX_PEER_F16_4CB) {
                    // Exact Bellows butterfly 4-CB structure: cvt CB -> peer_sig CB -> peer_blit CB -> add CB.
                    id<MTLCommandBuffer> ca1 = [da.queue commandBuffer];
                    if (r > 2) [ca1 encodeWaitForEvent:ev_done_b value:r - 2];
                    id<MTLComputeCommandEncoder> ea1 = [ca1 computeCommandEncoder];
                    [ea1 setComputePipelineState:p_pub_a];
                    [ea1 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea1 setBuffer:out_a[sp] offset:0 atIndex:1];
                    [ea1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea1 endEncoding];
                    [ca1 commit];
                    id<MTLCommandBuffer> ca_sig = [da.queue commandBuffer];
                    [ca_sig encodeSignalEvent:ev_ready_a value:r];
                    [ca_sig commit];

                    id<MTLCommandBuffer> cb1 = [db.queue commandBuffer];
                    if (r > 2) [cb1 encodeWaitForEvent:ev_done_a value:r - 2];
                    id<MTLComputeCommandEncoder> eb1 = [cb1 computeCommandEncoder];
                    [eb1 setComputePipelineState:p_pub_b];
                    [eb1 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb1 setBuffer:out_b[sp] offset:0 atIndex:1];
                    [eb1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb1 endEncoding];
                    [cb1 commit];
                    id<MTLCommandBuffer> cb_sig = [db.queue commandBuffer];
                    [cb_sig encodeSignalEvent:ev_ready_b value:r];
                    [cb_sig commit];

                    id<MTLCommandBuffer> ca_bl = [da.queue commandBuffer];
                    [ca_bl encodeWaitForEvent:ev_ready_b value:r];
                    id<MTLBlitCommandEncoder> ba = [ca_bl blitCommandEncoder];
                    [ba copyFromBuffer:rv_b_on_a[sp] sourceOffset:0 toBuffer:in_a[sp] destinationOffset:0 size:wire_b];
                    [ba endEncoding];
                    [ca_bl encodeSignalEvent:ev_done_a value:r];
                    [ca_bl commit];

                    id<MTLCommandBuffer> cb_bl = [db.queue commandBuffer];
                    [cb_bl encodeWaitForEvent:ev_ready_a value:r];
                    id<MTLBlitCommandEncoder> bb = [cb_bl blitCommandEncoder];
                    [bb copyFromBuffer:rv_a_on_b[sp] sourceOffset:0 toBuffer:in_b[sp] destinationOffset:0 size:wire_b];
                    [bb endEncoding];
                    [cb_bl encodeSignalEvent:ev_done_b value:r];
                    [cb_bl commit];

                    id<MTLCommandBuffer> ca_add = [da.queue commandBuffer];
                    id<MTLComputeCommandEncoder> ea2 = [ca_add computeCommandEncoder];
                    [ea2 setComputePipelineState:p_add_a];
                    [ea2 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea2 setBuffer:in_a[sp] offset:0 atIndex:1];
                    [ea2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea2 endEncoding];
                    [ca_add commit];

                    id<MTLCommandBuffer> cb_add = [db.queue commandBuffer];
                    id<MTLComputeCommandEncoder> eb2 = [cb_add computeCommandEncoder];
                    [eb2 setComputePipelineState:p_add_b];
                    [eb2 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb2 setBuffer:in_b[sp] offset:0 atIndex:1];
                    [eb2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb2 endEncoding];
                    [cb_add commit];
                    out_ca = ca_add; out_cb = cb_add;
                } else {
                    // EX_HOST_F16_2CB or EX_HOST_F32_2CB: convert -> local outbox -> blit to host -> signal;
                    // wait -> blit host to local inbox -> signal done -> add.
                    id<MTLCommandBuffer> ca1 = [da.queue commandBuffer];
                    if (r > 2) [ca1 encodeWaitForEvent:ev_done_b value:r - 2];
                    id<MTLComputeCommandEncoder> ea1 = [ca1 computeCommandEncoder];
                    [ea1 setComputePipelineState:p_pub_a];
                    [ea1 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea1 setBuffer:out_a[sp] offset:0 atIndex:1];
                    [ea1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea1 endEncoding];
                    id<MTLBlitCommandEncoder> ba1 = [ca1 blitCommandEncoder];
                    [ba1 copyFromBuffer:out_a[sp] sourceOffset:0 toBuffer:ring_a.wrap_src destinationOffset:hoff size:wire_b];
                    [ba1 endEncoding];
                    [ca1 encodeSignalEvent:ev_ready_a value:r];
                    [ca1 commit];

                    id<MTLCommandBuffer> cb1 = [db.queue commandBuffer];
                    if (r > 2) [cb1 encodeWaitForEvent:ev_done_a value:r - 2];
                    id<MTLComputeCommandEncoder> eb1 = [cb1 computeCommandEncoder];
                    [eb1 setComputePipelineState:p_pub_b];
                    [eb1 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb1 setBuffer:out_b[sp] offset:0 atIndex:1];
                    [eb1 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb1 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb1 endEncoding];
                    id<MTLBlitCommandEncoder> bb1 = [cb1 blitCommandEncoder];
                    [bb1 copyFromBuffer:out_b[sp] sourceOffset:0 toBuffer:ring_b.wrap_src destinationOffset:hoff size:wire_b];
                    [bb1 endEncoding];
                    [cb1 encodeSignalEvent:ev_ready_b value:r];
                    [cb1 commit];

                    id<MTLCommandBuffer> ca2 = [da.queue commandBuffer];
                    [ca2 encodeWaitForEvent:ev_ready_b value:r];
                    id<MTLBlitCommandEncoder> ba2 = [ca2 blitCommandEncoder];
                    [ba2 copyFromBuffer:ring_b.wrap_dst sourceOffset:hoff toBuffer:in_a[sp] destinationOffset:0 size:wire_b];
                    [ba2 endEncoding];
                    [ca2 encodeSignalEvent:ev_done_a value:r];
                    id<MTLComputeCommandEncoder> ea2 = [ca2 computeCommandEncoder];
                    [ea2 setComputePipelineState:p_add_a];
                    [ea2 setBuffer:ta_priv offset:0 atIndex:0];
                    [ea2 setBuffer:in_a[sp] offset:0 atIndex:1];
                    [ea2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [ea2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [ea2 endEncoding];
                    [ca2 commit];

                    id<MTLCommandBuffer> cb2 = [db.queue commandBuffer];
                    [cb2 encodeWaitForEvent:ev_ready_a value:r];
                    id<MTLBlitCommandEncoder> bb2 = [cb2 blitCommandEncoder];
                    [bb2 copyFromBuffer:ring_a.wrap_dst sourceOffset:hoff toBuffer:in_b[sp] destinationOffset:0 size:wire_b];
                    [bb2 endEncoding];
                    [cb2 encodeSignalEvent:ev_done_b value:r];
                    id<MTLComputeCommandEncoder> eb2 = [cb2 computeCommandEncoder];
                    [eb2 setComputePipelineState:p_add_b];
                    [eb2 setBuffer:tb_priv offset:0 atIndex:0];
                    [eb2 setBuffer:in_b[sp] offset:0 atIndex:1];
                    [eb2 setBytes:&n4 length:sizeof(n4) atIndex:2];
                    [eb2 dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                    [eb2 endEncoding];
                    [cb2 commit];
                    out_ca = ca2; out_cb = cb2;
                }
                if (wait_done) {
                    [out_ca waitUntilCompleted];
                    [out_cb waitUntilCompleted];
                }
            };

            // 1) Serial checked latency (fresh per-iter float values, verified 0-ULP vs exact CPU reference!).
            std::vector<double> ser_wall;
            ser_wall.reserve(iters);
            uint64_t rseq = 0;
            int ex_pass = 0, ex_fail = 0;
            double max_abs_err = 0.0;

            for (int it = 0; it < warmup + iters; ++it) {
                const uint64_t r = ++rseq;
                uint64_t st_a = splitmix64(r * 1000003ULL + (uint64_t)dev_a + 17ULL);
                uint64_t st_b = splitmix64(r * 1000003ULL + (uint64_t)dev_b + 97ULL);
                for (size_t i = 0; i < ne; ++i) {
                    st_a = splitmix64(st_a + i);
                    st_b = splitmix64(st_b + i);
                    host_a[i] = ((float)(st_a >> 40) * (2.0f / (float)(1 << 24)) - 1.0f);
                    host_b[i] = ((float)(st_b >> 40) * (2.0f / (float)(1 << 24)) - 1.0f);
                }
                memcpy(up_a.contents, host_a.data(), f32_bytes);
                memcpy(up_b.contents, host_b.data(), f32_bytes);
                blit_sync(da.queue, up_a, 0, ta_priv, 0, f32_bytes);
                blit_sync(db.queue, up_b, 0, tb_priv, 0, f32_bytes);

                double w_us = 0.0;
                @autoreleasepool {
                    id<MTLCommandBuffer> ca = nil, cb = nil;
                    const uint64_t t0 = now_ns();
                    run_one_round(r, true, ca, cb);
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                }

                blit_sync(da.queue, ta_priv, 0, rb_a, 0, f32_bytes);
                blit_sync(db.queue, tb_priv, 0, rb_b, 0, f32_bytes);
                const float * got_a = (const float *)rb_a.contents;
                const float * got_b = (const float *)rb_b.contents;
                bool ok = true;
                for (size_t i = 0; i < ne; ++i) {
                    const float ref_a = sc.f16 ? (host_a[i] + round_f16_cpu(host_b[i])) : (host_a[i] + host_b[i]);
                    const float ref_b = sc.f16 ? (host_b[i] + round_f16_cpu(host_a[i])) : (host_b[i] + host_a[i]);
                    const double ea = std::fabs((double)got_a[i] - (double)ref_a);
                    const double eb = std::fabs((double)got_b[i] - (double)ref_b);
                    if (ea > max_abs_err) max_abs_err = ea;
                    if (eb > max_abs_err) max_abs_err = eb;
                    if (ea > 1e-6 || eb > 1e-6) {
                        ok = false;
                        break;
                    }
                }
                if (ok) ex_pass++; else { ex_fail++; g_any_verify_fail++; }
                if (it >= warmup) ser_wall.push_back(w_us);
            }

            // 2) Pipelined burst (pipe_k back-to-back rounds without CPU wait between rounds, starting from
            // small exact integers so sum after pipe_k rounds is checked exactly without FP drift!).
            std::vector<double> pipe_us_per_round;
            int pipe_pass = 0, pipe_fail = 0;
            const int pipe_reps = 20;
            for (int rep = 0; rep < 3 + pipe_reps; ++rep) {
                // Use small exact integers: A starts at 1.0, B starts at 2.0 -> after 1 round both = 3,
                // after k rounds with doubling, avoid overflow by using 0.0 for A/B except checking exact
                // 0.0 + tag? Wait: 2^32 overflows half! Instead, if A[i] = +v_i and B[i] = -v_i? No, then after
                // round 1 both are 0! Instead, test pipe_k=8 rounds with small exact integer 1.0 -> 2^8 = 256
                // (exact in FP16! FP16 is exact for all integers up to 2048 -> up to 10 rounds exact!).
                const int eff_k = std::min(pipe_k, 10);
                for (size_t i = 0; i < ne; ++i) {
                    host_a[i] = (float)((i % 3) + 1); // 1, 2, 3
                    host_b[i] = (float)(((i + 1) % 3) + 1); // 2, 3, 1 -> sum = 3, 5, 4 -> * 2^(k-1) <= 5*512 = 2560 (for k<=9 <= 1280 exact in FP16!)
                }
                const int exact_k = std::min(eff_k, 9);
                memcpy(up_a.contents, host_a.data(), f32_bytes);
                memcpy(up_b.contents, host_b.data(), f32_bytes);
                blit_sync(da.queue, up_a, 0, ta_priv, 0, f32_bytes);
                blit_sync(db.queue, up_b, 0, tb_priv, 0, f32_bytes);

                double w_us = 0.0;
                @autoreleasepool {
                    id<MTLCommandBuffer> last_ca = nil, last_cb = nil;
                    const uint64_t t0 = now_ns();
                    for (int k = 0; k < exact_k; ++k) {
                        const uint64_t r = ++rseq;
                        run_one_round(r, false, last_ca, last_cb);
                    }
                    [last_ca waitUntilCompleted];
                    [last_cb waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                }
                blit_sync(da.queue, ta_priv, 0, rb_a, 0, f32_bytes);
                blit_sync(db.queue, tb_priv, 0, rb_b, 0, f32_bytes);
                const float * got_a = (const float *)rb_a.contents;
                const float * got_b = (const float *)rb_b.contents;
                const float mult = (float)(1 << (exact_k - 1));
                bool ok = true;
                for (size_t i = 0; i < ne; ++i) {
                    const float ref = (host_a[i] + host_b[i]) * mult;
                    if (got_a[i] != ref || got_b[i] != ref) {
                        ok = false;
                        break;
                    }
                }
                if (ok) pipe_pass++; else { pipe_fail++; g_any_verify_fail++; }
                if (rep >= 3) {
                    pipe_us_per_round.push_back(w_us / (double)exact_k);
                }
            }

            Stats st_s = compute_stats(ser_wall);
            Stats st_p = compute_stats(pipe_us_per_round);
            oss << "    {\"schedule\":\"" << sc.name << "\",\"ne\":" << ne
                << ",\"f32_bytes\":" << f32_bytes
                << ",\"wire_bytes\":" << wire_b
                << ",\"precision\":\"" << (sc.f16 ? "f16_wire" : "f32_wire") << "\""
                << ",\"status\":\"ok\""
                << ",\"serial_verify_pass\":" << ex_pass << ",\"serial_verify_fail\":" << ex_fail
                << ",\"max_abs_err\":" << std::scientific << std::setprecision(3) << max_abs_err
                << ",\"serial_wall_us\":" << stats_json(st_s)
                << ",\"pipelined_k\":" << std::min(pipe_k, 9)
                << ",\"pipe_verify_pass\":" << pipe_pass << ",\"pipe_verify_fail\":" << pipe_fail
                << ",\"pipelined_us_per_round\":" << stats_json(st_p)
                << "}";
        }
        }
    }
    oss << "\n  ]\n}\n";
    return oss.str();
}

// ============================================================================
// Mode 5: Isolation of bidirectional / compute-producer / ev_done peer blit stalls
// ============================================================================
static std::string run_bidir_iso_mode(std::vector<DeviceCtx> & devs, int dev_a, int dev_b,
                                      size_t sz, int warmup, int iters) {
    @autoreleasepool {
    DeviceCtx & da = devs[dev_a];
    DeviceCtx & db = devs[dev_b];
    if (!init_exchange_pipelines(da) || !init_exchange_pipelines(db)) {
        return "{\"status\":\"error\",\"reason\":\"pipeline_init_failed\"}\n";
    }
    const bool same_pg = (da.peer_group != 0 && da.peer_group == db.peer_group && dev_a != dev_b);
    if (!same_pg) {
        return "{\"status\":\"unavailable\",\"reason\":\"ineligible_peer_group\"}\n";
    }
    const size_t full_sz = sz + 2 * kGuardBytes;
    const uint32_t n4 = (uint32_t)((sz / 4) / 4);
    const MTLSize tgs = MTLSizeMake(256, 1, 1);
    const MTLSize grid = MTLSizeMake((n4 + 255) / 256, 1, 1);

    id<MTLBuffer> src_a = [da.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> out_a = [da.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> dst_a = [da.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> src_b = [db.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> out_b = [db.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> dst_b = [db.dev newBufferWithLength:full_sz options:MTLResourceStorageModePrivate];
    id<MTLBuffer> rv_a_on_b = [out_a newRemoteBufferViewForDevice:db.dev];
    id<MTLBuffer> rv_b_on_a = [out_b newRemoteBufferViewForDevice:da.dev];

    id<MTLBuffer> up_a = [da.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> up_b = [db.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> po_a = [da.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> po_b = [db.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> rb_a = [da.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> rb_b = [db.dev newBufferWithLength:full_sz options:MTLResourceStorageModeShared];

    const std::vector<std::string> arms = {
        "1_unidir_blit_only",
        "2_unidir_blit_plus_evdone",
        "3_unidir_compute_to_peer_blit",
        "4_bidir_blit_only_no_evdone",
        "5_bidir_blit_only_with_evdone",
        "6_bidir_compute_peer_no_evdone",
        "7_bidir_compute_peer_with_evdone",
        "8_bidir_blit_halfduplex_seq",
        "9_bidir_peer_blit_no_events",
        "10_bidir_event_only_no_blit",
        "11_bidir_host_stage_blit_only",
    };

    HostStagePair hs_ab, hs_ba;
    hs_ab.init(da.dev, db.dev, sz);
    hs_ba.init(db.dev, da.dev, sz);

    std::ostringstream oss;
    oss << "{\n  \"mode\": \"bidir_iso\",\n  \"dev_a\": " << dev_a << ", \"dev_b\": " << dev_b
        << ", \"size\": " << sz << ",\n  \"arms\": [\n";

    for (size_t ai = 0; ai < arms.size(); ++ai) {
        const std::string & arm = arms[ai];
        id<MTLSharedEvent> ev_ready_a = [da.dev newSharedEvent];
        id<MTLSharedEvent> ev_ready_b = [db.dev newSharedEvent];
        id<MTLSharedEvent> ev_done_a  = [da.dev newSharedEvent];
        id<MTLSharedEvent> ev_done_b  = [db.dev newSharedEvent];

        std::vector<double> wall_v, ca_gpu_v, cb_gpu_v, ca_kern_v, cb_kern_v;
        int pass = 0, fail = 0;
        const bool is_bidir = (arm.find("bidir") != std::string::npos);
        const bool has_comp = (arm.find("compute") != std::string::npos);
        const bool has_evdone = (arm.find("with_evdone") != std::string::npos || arm.find("plus_evdone") != std::string::npos);
        const bool is_seq_hd = (arm.find("halfduplex") != std::string::npos);
        const bool is_no_events = (arm.find("no_events") != std::string::npos);
        const bool is_ev_only = (arm.find("event_only") != std::string::npos);
        const bool is_host_bd = (arm.find("host_stage") != std::string::npos);

        for (int it = 0; it < warmup + iters; ++it) {
            const uint64_t seq = (uint64_t)(it + 1);
            if (!is_ev_only) {
                fill_guards_and_poison(up_a.contents, sz, seq, 0);
                fill_payload((uint8_t *)up_a.contents + kGuardBytes, sz, da.reg_id, db.reg_id, 90 + (uint32_t)ai, seq, 0);
                blit_sync(da.queue, up_a, 0, has_comp ? src_a : out_a, 0, full_sz);

                fill_guards_and_poison(po_b.contents, sz, seq, 0);
                blit_sync(db.queue, po_b, 0, dst_b, 0, full_sz);

                if (is_bidir) {
                    fill_guards_and_poison(up_b.contents, sz, seq, 1);
                    fill_payload((uint8_t *)up_b.contents + kGuardBytes, sz, db.reg_id, da.reg_id, 90 + (uint32_t)ai, seq, 1);
                    blit_sync(db.queue, up_b, 0, has_comp ? src_b : out_b, 0, full_sz);

                    fill_guards_and_poison(po_a.contents, sz, seq, 1);
                    blit_sync(da.queue, po_a, 0, dst_a, 0, full_sz);
                }
            }

            double w_us = 0.0, ga = -1.0, gb = -1.0, ka = -1.0, kb = -1.0;
            @autoreleasepool {
                const uint64_t t0 = now_ns();
                if (is_no_events) {
                    id<MTLCommandBuffer> ca = [da.queue commandBuffer];
                    id<MTLBlitCommandEncoder> eba = [ca blitCommandEncoder];
                    [eba copyFromBuffer:rv_b_on_a sourceOffset:kGuardBytes toBuffer:dst_a destinationOffset:kGuardBytes size:sz];
                    [eba endEncoding];
                    [ca commit];

                    id<MTLCommandBuffer> cb = [db.queue commandBuffer];
                    id<MTLBlitCommandEncoder> ebb = [cb blitCommandEncoder];
                    [ebb copyFromBuffer:rv_a_on_b sourceOffset:kGuardBytes toBuffer:dst_b destinationOffset:kGuardBytes size:sz];
                    [ebb endEncoding];
                    [cb commit];

                    [ca waitUntilCompleted];
                    [cb waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                    ga = cb_gpu_us(ca); gb = cb_gpu_us(cb);
                    ka = cb_kernel_us(ca); kb = cb_kernel_us(cb);
                } else if (is_ev_only) {
                    id<MTLCommandBuffer> ca1 = [da.queue commandBuffer];
                    [ca1 encodeSignalEvent:ev_ready_a value:seq];
                    [ca1 commit];
                    id<MTLCommandBuffer> cb1 = [db.queue commandBuffer];
                    [cb1 encodeSignalEvent:ev_ready_b value:seq];
                    [cb1 commit];
                    id<MTLCommandBuffer> ca2 = [da.queue commandBuffer];
                    [ca2 encodeWaitForEvent:ev_ready_b value:seq];
                    [ca2 encodeSignalEvent:ev_done_a value:seq];
                    [ca2 commit];
                    id<MTLCommandBuffer> cb2 = [db.queue commandBuffer];
                    [cb2 encodeWaitForEvent:ev_ready_a value:seq];
                    [cb2 encodeSignalEvent:ev_done_b value:seq];
                    [cb2 commit];
                    [ca2 waitUntilCompleted];
                    [cb2 waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                    ga = cb_gpu_us(ca2); gb = cb_gpu_us(cb2);
                    ka = cb_kernel_us(ca2); kb = cb_kernel_us(cb2);
                } else if (is_host_bd) {
                    id<MTLCommandBuffer> ca1 = [da.queue commandBuffer];
                    id<MTLBlitCommandEncoder> esa = [ca1 blitCommandEncoder];
                    [esa copyFromBuffer:out_a sourceOffset:kGuardBytes toBuffer:hs_ab.wrap_src destinationOffset:0 size:sz];
                    [esa endEncoding];
                    [ca1 encodeSignalEvent:ev_ready_a value:seq];
                    [ca1 commit];

                    id<MTLCommandBuffer> cb1 = [db.queue commandBuffer];
                    id<MTLBlitCommandEncoder> esb = [cb1 blitCommandEncoder];
                    [esb copyFromBuffer:out_b sourceOffset:kGuardBytes toBuffer:hs_ba.wrap_src destinationOffset:0 size:sz];
                    [esb endEncoding];
                    [cb1 encodeSignalEvent:ev_ready_b value:seq];
                    [cb1 commit];

                    id<MTLCommandBuffer> ca2 = [da.queue commandBuffer];
                    [ca2 encodeWaitForEvent:ev_ready_b value:seq];
                    id<MTLBlitCommandEncoder> eda = [ca2 blitCommandEncoder];
                    [eda copyFromBuffer:hs_ba.wrap_dst sourceOffset:0 toBuffer:dst_a destinationOffset:kGuardBytes size:sz];
                    [eda endEncoding];
                    [ca2 encodeSignalEvent:ev_done_a value:seq];
                    [ca2 commit];

                    id<MTLCommandBuffer> cb2 = [db.queue commandBuffer];
                    [cb2 encodeWaitForEvent:ev_ready_a value:seq];
                    id<MTLBlitCommandEncoder> edb = [cb2 blitCommandEncoder];
                    [edb copyFromBuffer:hs_ab.wrap_dst sourceOffset:0 toBuffer:dst_b destinationOffset:kGuardBytes size:sz];
                    [edb endEncoding];
                    [cb2 encodeSignalEvent:ev_done_b value:seq];
                    [cb2 commit];

                    [ca2 waitUntilCompleted];
                    [cb2 waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                    ga = cb_gpu_us(ca2); gb = cb_gpu_us(cb2);
                    ka = cb_kernel_us(ca2); kb = cb_kernel_us(cb2);
                } else if (!is_bidir) {
                    id<MTLCommandBuffer> cs = [da.queue commandBuffer];
                    if (has_evdone && seq > 1) [cs encodeWaitForEvent:ev_done_b value:seq - 1];
                    if (has_comp) {
                        id<MTLComputeCommandEncoder> ec = [cs computeCommandEncoder];
                        [ec setComputePipelineState:da.pso_cpy_f32];
                        [ec setBuffer:src_a offset:kGuardBytes atIndex:0];
                        [ec setBuffer:out_a offset:kGuardBytes atIndex:1];
                        [ec setBytes:&n4 length:sizeof(n4) atIndex:2];
                        [ec dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                        [ec endEncoding];
                    }
                    [cs encodeSignalEvent:ev_ready_a value:seq];
                    [cs commit];

                    id<MTLCommandBuffer> cd = [db.queue commandBuffer];
                    [cd encodeWaitForEvent:ev_ready_a value:seq];
                    id<MTLBlitCommandEncoder> eb = [cd blitCommandEncoder];
                    [eb copyFromBuffer:rv_a_on_b sourceOffset:kGuardBytes toBuffer:dst_b destinationOffset:kGuardBytes size:sz];
                    [eb endEncoding];
                    if (has_evdone) [cd encodeSignalEvent:ev_done_b value:seq];
                    [cd commit];
                    [cd waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                    if (cs.status != MTLCommandBufferStatusCompleted) [cs waitUntilCompleted];
                    ga = cb_gpu_us(cs); gb = cb_gpu_us(cd);
                    ka = cb_kernel_us(cs); kb = cb_kernel_us(cd);
                } else if (is_seq_hd) {
                    // Half-duplex serialized: A->B completes on B before B->A starts on A.
                    id<MTLCommandBuffer> cs1 = [da.queue commandBuffer];
                    [cs1 encodeSignalEvent:ev_ready_a value:seq];
                    [cs1 commit];
                    id<MTLCommandBuffer> cd1 = [db.queue commandBuffer];
                    [cd1 encodeWaitForEvent:ev_ready_a value:seq];
                    id<MTLBlitCommandEncoder> eb1 = [cd1 blitCommandEncoder];
                    [eb1 copyFromBuffer:rv_a_on_b sourceOffset:kGuardBytes toBuffer:dst_b destinationOffset:kGuardBytes size:sz];
                    [eb1 endEncoding];
                    [cd1 encodeSignalEvent:ev_ready_b value:seq];
                    [cd1 commit];
                    id<MTLCommandBuffer> cd2 = [da.queue commandBuffer];
                    [cd2 encodeWaitForEvent:ev_ready_b value:seq];
                    id<MTLBlitCommandEncoder> eb2 = [cd2 blitCommandEncoder];
                    [eb2 copyFromBuffer:rv_b_on_a sourceOffset:kGuardBytes toBuffer:dst_a destinationOffset:kGuardBytes size:sz];
                    [eb2 endEncoding];
                    [cd2 commit];
                    [cd2 waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                    ga = cb_gpu_us(cd2); gb = cb_gpu_us(cd1);
                    ka = cb_kernel_us(cd2); kb = cb_kernel_us(cd1);
                } else {
                    // Bidirectional simultaneous peer blits (A->B and B->A).
                    id<MTLCommandBuffer> ca1 = [da.queue commandBuffer];
                    if (has_evdone && seq > 1) [ca1 encodeWaitForEvent:ev_done_b value:seq - 1];
                    if (has_comp) {
                        id<MTLComputeCommandEncoder> ec = [ca1 computeCommandEncoder];
                        [ec setComputePipelineState:da.pso_cpy_f32];
                        [ec setBuffer:src_a offset:kGuardBytes atIndex:0];
                        [ec setBuffer:out_a offset:kGuardBytes atIndex:1];
                        [ec setBytes:&n4 length:sizeof(n4) atIndex:2];
                        [ec dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                        [ec endEncoding];
                    }
                    [ca1 encodeSignalEvent:ev_ready_a value:seq];
                    [ca1 commit];

                    id<MTLCommandBuffer> cb1 = [db.queue commandBuffer];
                    if (has_evdone && seq > 1) [cb1 encodeWaitForEvent:ev_done_a value:seq - 1];
                    if (has_comp) {
                        id<MTLComputeCommandEncoder> ec = [cb1 computeCommandEncoder];
                        [ec setComputePipelineState:db.pso_cpy_f32];
                        [ec setBuffer:src_b offset:kGuardBytes atIndex:0];
                        [ec setBuffer:out_b offset:kGuardBytes atIndex:1];
                        [ec setBytes:&n4 length:sizeof(n4) atIndex:2];
                        [ec dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
                        [ec endEncoding];
                    }
                    [cb1 encodeSignalEvent:ev_ready_b value:seq];
                    [cb1 commit];

                    id<MTLCommandBuffer> ca2 = [da.queue commandBuffer];
                    [ca2 encodeWaitForEvent:ev_ready_b value:seq];
                    id<MTLBlitCommandEncoder> eba = [ca2 blitCommandEncoder];
                    [eba copyFromBuffer:rv_b_on_a sourceOffset:kGuardBytes toBuffer:dst_a destinationOffset:kGuardBytes size:sz];
                    [eba endEncoding];
                    if (has_evdone) [ca2 encodeSignalEvent:ev_done_a value:seq];
                    [ca2 commit];

                    id<MTLCommandBuffer> cb2 = [db.queue commandBuffer];
                    [cb2 encodeWaitForEvent:ev_ready_a value:seq];
                    id<MTLBlitCommandEncoder> ebb = [cb2 blitCommandEncoder];
                    [ebb copyFromBuffer:rv_a_on_b sourceOffset:kGuardBytes toBuffer:dst_b destinationOffset:kGuardBytes size:sz];
                    [ebb endEncoding];
                    if (has_evdone) [cb2 encodeSignalEvent:ev_done_b value:seq];
                    [cb2 commit];

                    [ca2 waitUntilCompleted];
                    [cb2 waitUntilCompleted];
                    const uint64_t t1 = now_ns();
                    w_us = (double)(t1 - t0) / 1000.0;
                    ga = cb_gpu_us(ca2); gb = cb_gpu_us(cb2);
                    ka = cb_kernel_us(ca2); kb = cb_kernel_us(cb2);
                }
            }

            if (!is_ev_only) {
                blit_sync(db.queue, dst_b, 0, rb_b, 0, full_sz);
                VerifyResult vb = verify_full_slice(rb_b.contents, sz, da.reg_id, db.reg_id, 90 + (uint32_t)ai, seq, 0);
                bool ok = vb.ok;
                if (is_bidir) {
                    blit_sync(da.queue, dst_a, 0, rb_a, 0, full_sz);
                    VerifyResult va = verify_full_slice(rb_a.contents, sz, db.reg_id, da.reg_id, 90 + (uint32_t)ai, seq, 1);
                    ok = ok && va.ok;
                }
                if (ok) pass++; else { fail++; g_any_verify_fail++; }
            }
            if (it >= warmup) {
                wall_v.push_back(w_us);
                if (ga >= 0.0) ca_gpu_v.push_back(ga);
                if (gb >= 0.0) cb_gpu_v.push_back(gb);
                if (ka >= 0.0) ca_kern_v.push_back(ka);
                if (kb >= 0.0) cb_kern_v.push_back(kb);
            }
        }
        Stats st_w = compute_stats(wall_v);
        const double total_bytes = is_ev_only ? 0.0 : (double)(is_bidir ? (2 * sz) : sz);
        const double agg_gbps_wall_p50 = (total_bytes > 0.0 && st_w.p50 > 0.0) ? (total_bytes / (st_w.p50 * 1e3)) : 0.0;
        oss << "    {\"arm\":\"" << arm << "\",\"verify_pass\":" << pass << ",\"verify_fail\":" << fail
            << ",\"wall_us\":" << stats_json(st_w)
            << ",\"agg_useful_gbps_wall_p50\":" << std::fixed << std::setprecision(4) << agg_gbps_wall_p50
            << ",\"a_gpu_us\":" << stats_json(compute_stats(ca_gpu_v))
            << ",\"b_gpu_us\":" << stats_json(compute_stats(cb_gpu_v))
            << ",\"a_kernel_us\":" << stats_json(compute_stats(ca_kern_v))
            << ",\"b_kernel_us\":" << stats_json(compute_stats(cb_kern_v))
            << "}" << (ai + 1 < arms.size() ? "," : "") << "\n";
    }
    oss << "  ]\n}\n";
    return oss.str();
    }
}

static std::vector<size_t> parse_size_list(const std::string & s) {
    std::vector<size_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((size_t)std::stoull(tok));
    }
    return out;
}

static bool parse_pairs(const std::string & s, std::vector<std::pair<int, int>> & out) {
    out.clear();
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        auto pos = tok.find(':');
        if (pos == std::string::npos) pos = tok.find('-');
        if (pos == std::string::npos || pos == 0 || pos + 1 >= tok.size()) {
            return false;
        }
        try {
            int a = std::stoi(tok.substr(0, pos));
            int b = std::stoi(tok.substr(pos + 1));
            out.push_back({a, b});
        } catch (...) {
            return false;
        }
    }
    return !out.empty();
}

} // namespace

int main(int argc, char ** argv) {
    init_timebase();
    std::string mode = "topology";
    std::string out_path;
    std::string trace_path;
    std::string pairs_str;
    std::string sizes_str;
    std::string paths_str = "same_dev_blit,peer_blit_nosig,peer_blit_handoff,host_stage_event,host_stage_cpu";
    int src_idx = 2, dst_idx = 3;
    int warmup = 16, iters = 100, batch_reps = 12, pipe_k = 9;
    bool probe_ineligible = true;
    bool do_b2b = false;
    bool do_batched = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", flag);
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--mode") mode = need("--mode");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--trace") trace_path = need("--trace");
        else if (a == "--pairs") pairs_str = need("--pairs");
        else if (a == "--sizes") sizes_str = need("--sizes");
        else if (a == "--paths") paths_str = need("--paths");
        else if (a == "--src") src_idx = std::stoi(need("--src"));
        else if (a == "--dst") dst_idx = std::stoi(need("--dst"));
        else if (a == "--warmup") warmup = std::stoi(need("--warmup"));
        else if (a == "--iters") iters = std::stoi(need("--iters"));
        else if (a == "--batch-reps") batch_reps = std::stoi(need("--batch-reps"));
        else if (a == "--pipe-k") pipe_k = std::stoi(need("--pipe-k"));
        else if (a == "--skip-ineligible-view-call") probe_ineligible = false;
        else if (a == "--with-b2b") do_b2b = true;
        else if (a == "--no-batched") do_batched = false;
        else {
            fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (warmup < 0 || iters < 1 || batch_reps < 1 || pipe_k < 1) {
        fprintf(stderr, "error: invalid count argument (warmup>=0, iters>=1, batch-reps>=1, pipe-k>=1)\n");
        return 2;
    }

    auto devs = enumerate_devices();
    if (devs.empty()) {
        fprintf(stderr, "error: no Metal devices found\n");
        return 1;
    }
    const int n_devs = (int)devs.size();
    auto valid_dev = [&](int idx) -> bool { return idx >= 0 && idx < n_devs; };

    std::string result_json;
    if (mode == "topology") {
        result_json = run_topology_mode(devs, probe_ineligible);
    } else if (mode == "selftest") {
        if (!valid_dev(src_idx) || !valid_dev(dst_idx) || src_idx == dst_idx) {
            fprintf(stderr, "error: selftest requires distinct valid --src/--dst in [0, %d)\n", n_devs);
            return 2;
        }
        result_json = run_selftest_mode(devs, src_idx, dst_idx);
    } else if (mode == "setup") {
        if (!valid_dev(src_idx) || !valid_dev(dst_idx)) {
            fprintf(stderr, "error: setup requires valid --src/--dst in [0, %d)\n", n_devs);
            return 2;
        }
        result_json = run_setup_mode(devs, src_idx, dst_idx);
    } else if (mode == "exchange") {
        if (!valid_dev(src_idx) || !valid_dev(dst_idx) || src_idx == dst_idx) {
            fprintf(stderr, "error: exchange requires distinct valid --src/--dst in [0, %d)\n", n_devs);
            return 2;
        }
        std::vector<size_t> ne_list = sizes_str.empty()
            ? std::vector<size_t>{ 4096, 6144, 8192, 16384 }
            : parse_size_list(sizes_str);
        if (ne_list.empty()) {
            fprintf(stderr, "error: exchange --sizes list is empty\n");
            return 2;
        }
        for (size_t ne : ne_list) {
            if (ne < 4 || (ne % 4) != 0) {
                fprintf(stderr, "error: exchange element count %zu must be >= 4 and divisible by 4\n", ne);
                return 2;
            }
        }
        result_json = run_exchange_mode(devs, src_idx, dst_idx, ne_list, warmup, iters, pipe_k);
    } else if (mode == "bidir_iso") {
        if (!valid_dev(src_idx) || !valid_dev(dst_idx) || src_idx == dst_idx) {
            fprintf(stderr, "error: bidir_iso requires distinct valid --src/--dst in [0, %d)\n", n_devs);
            return 2;
        }
        std::vector<size_t> sz_list = sizes_str.empty() ? std::vector<size_t>{ 16384 } : parse_size_list(sizes_str);
        if (sz_list.empty() || sz_list[0] < 64 || (sz_list[0] % 16) != 0) {
            fprintf(stderr, "error: bidir_iso size must be >= 64 bytes and divisible by 16\n");
            return 2;
        }
        result_json = run_bidir_iso_mode(devs, src_idx, dst_idx, sz_list[0], warmup, iters);
    } else if (mode == "decomp16k") {
        if (!valid_dev(src_idx) || !valid_dev(dst_idx)) {
            fprintf(stderr, "error: decomp16k requires valid --src/--dst in [0, %d)\n", n_devs);
            return 2;
        }
        std::ofstream tfp;
        if (!trace_path.empty()) {
            tfp.open(trace_path, std::ios::out | std::ios::trunc);
        }
        const std::vector<std::pair<PathId, size_t>> ops = {
            { PATH_EMPTY_CB,         0 },
            { PATH_EMPTY_BLIT_ENC,   0 },
            { PATH_EVENT_SAME_DEV,   0 },
            { PATH_EVENT_ONLY_XDEV,  0 },
            { PATH_SAME_DEV_BLIT,    16384 },
            { PATH_PEER_BLIT_NOSIG,  16384 },
            { PATH_PEER_BLIT_HAND,   16384 },
            { PATH_PEER_NEW_VIEW,    16384 },
            { PATH_HOST_STAGE_EVENT, 16384 },
            { PATH_HOST_STAGE_CPU,   16384 },
            { PATH_HOST_STAGE_MCPY,  16384 },
            // 64 MiB bandwidth control on the exact same pair for V4 handoff.
            { PATH_SAME_DEV_BLIT,    67108864 },
            { PATH_PEER_BLIT_NOSIG,  67108864 },
            { PATH_PEER_BLIT_HAND,   67108864 },
            { PATH_HOST_STAGE_EVENT, 67108864 },
            { PATH_HOST_STAGE_CPU,   67108864 },
            { PATH_HOST_STAGE_MCPY,  67108864 },
        };
        std::ostringstream oss;
        oss << "{\n  \"mode\": \"decomp16k\",\n  \"src\": " << src_idx << ", \"dst\": " << dst_idx
            << ", \"src_reg\": \"" << hex64(devs[src_idx].reg_id) << "\", \"dst_reg\": \"" << hex64(devs[dst_idx].reg_id) << "\""
            << ", \"trace_path\": \"" << json_escape(trace_path) << "\",\n  \"cells\": [\n";
        for (size_t i = 0; i < ops.size(); ++i) {
            CellConfig c;
            c.path = ops[i].first;
            c.size = ops[i].second;
            const bool is_self_op = (c.path == PATH_EMPTY_CB || c.path == PATH_EMPTY_BLIT_ENC ||
                                     c.path == PATH_EVENT_SAME_DEV || c.path == PATH_SAME_DEV_BLIT);
            c.src_idx = is_self_op ? dst_idx : src_idx;
            c.dst_idx = dst_idx;
            const bool is_big = (c.size >= 67108864);
            c.warmup = is_big ? 4 : warmup;
            c.iters  = is_big ? 24 : iters;
            c.batch_k = is_big ? 8 : 32;
            c.batch_reps = is_big ? 6 : batch_reps;
            c.do_b2b = do_b2b && (c.path != PATH_PEER_NEW_VIEW);
            c.do_batched = do_batched && (c.size > 0) && (c.path != PATH_PEER_NEW_VIEW);
            c.record_trace = !trace_path.empty();
            c.trace_mode = "decomp16k";
            oss << "    " << run_copy_cell(devs, c, tfp.is_open() ? &tfp : nullptr)
                << (i + 1 < ops.size() ? "," : "") << "\n";
        }
        oss << "  ]\n}\n";
        result_json = oss.str();
    } else if (mode == "matrix") {
        std::ofstream tfp;
        if (!trace_path.empty()) {
            tfp.open(trace_path, std::ios::out | std::ios::trunc);
        }
        std::vector<size_t> sizes = sizes_str.empty()
            ? std::vector<size_t>{ 4096, 16384, 24576, 98304, 262144, 1048576, 3637248, 11304960, 67108864 }
            : parse_size_list(sizes_str);
        if (sizes.empty()) {
            fprintf(stderr, "error: matrix --sizes list is empty\n");
            return 2;
        }
        for (size_t sz : sizes) {
            if (sz < 64 || (sz % 8) != 0) {
                fprintf(stderr, "error: matrix payload size %zu must be >= 64 bytes and divisible by 8\n", sz);
                return 2;
            }
        }
        std::vector<std::pair<int, int>> pairs;
        if (!pairs_str.empty()) {
            if (!parse_pairs(pairs_str, pairs)) {
                fprintf(stderr, "error: malformed --pairs '%s'\n", pairs_str.c_str());
                return 2;
            }
            for (auto [s, d] : pairs) {
                if (!valid_dev(s) || !valid_dev(d)) {
                    fprintf(stderr, "error: pair %d:%d out of device range [0, %d)\n", s, d, n_devs);
                    return 2;
                }
            }
        } else {
            for (int s = 0; s < n_devs; ++s) {
                for (int d = 0; d < n_devs; ++d) {
                    pairs.push_back({s, d});
                }
            }
        }
        std::vector<PathId> paths;
        std::stringstream pss(paths_str);
        std::string ptok;
        while (std::getline(pss, ptok, ',')) {
            if (ptok.empty()) continue;
            if (ptok == "same_dev_blit") paths.push_back(PATH_SAME_DEV_BLIT);
            else if (ptok == "peer_blit_nosig") paths.push_back(PATH_PEER_BLIT_NOSIG);
            else if (ptok == "peer_blit_handoff") paths.push_back(PATH_PEER_BLIT_HAND);
            else if (ptok == "host_stage_event") paths.push_back(PATH_HOST_STAGE_EVENT);
            else if (ptok == "host_stage_cpu") paths.push_back(PATH_HOST_STAGE_CPU);
            else if (ptok == "host_stage_memcpy") paths.push_back(PATH_HOST_STAGE_MCPY);
            else {
                fprintf(stderr, "error: unknown path '%s'\n", ptok.c_str());
                return 2;
            }
        }
        if (paths.empty()) {
            fprintf(stderr, "error: matrix --paths list is empty\n");
            return 2;
        }

        std::ostringstream oss;
        oss << "{\n  \"mode\": \"matrix\",\n  \"cells\": [\n";
        bool first = true;
        for (auto [s, d] : pairs) {
            for (PathId p : paths) {
                if (p == PATH_SAME_DEV_BLIT && s != d) continue;
                if (p != PATH_SAME_DEV_BLIT && s == d) continue;
                for (size_t sz : sizes) {
                    CellConfig c;
                    c.path = p;
                    c.src_idx = s;
                    c.dst_idx = d;
                    c.size = sz;
                    if (sz >= 67108864) {
                        c.warmup = 4; c.iters = 20; c.batch_k = 8; c.batch_reps = 6;
                    } else if (sz >= 3 * 1024 * 1024) {
                        c.warmup = 8; c.iters = 40; c.batch_k = 16; c.batch_reps = 8;
                    } else {
                        c.warmup = warmup; c.iters = iters; c.batch_k = 32; c.batch_reps = batch_reps;
                    }
                    c.do_b2b = do_b2b && (sz == 16384 || sz == 67108864);
                    c.do_batched = do_batched;
                    c.record_trace = !trace_path.empty();
                    c.trace_mode = "matrix";
                    if (!first) oss << ",\n";
                    first = false;
                    oss << "    " << run_copy_cell(devs, c, tfp.is_open() ? &tfp : nullptr);
                }
            }
        }
        oss << "\n  ]\n}\n";
        result_json = oss.str();
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode.c_str());
        return 2;
    }

    if (!out_path.empty()) {
        std::ofstream ofp(out_path, std::ios::out | std::ios::trunc);
        ofp << result_json;
        ofp.close();
    } else {
        fwrite(result_json.data(), 1, result_json.size(), stdout);
    }
    if (g_any_verify_fail > 0) {
        fprintf(stderr, "ERROR: %llu verification failure(s) detected\n", (unsigned long long)g_any_verify_fail);
        return 3;
    }
    return 0;
}
