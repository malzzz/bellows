// Read-only MacPro7,1 sampler extracted from crates/bellows-lab/live/monitor.m.
// Metal enumeration runs ONLY when invoked with "map" (never during active GPU workloads).
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint32_t key;
    uint8_t version[6];
    uint16_t pad;
    uint32_t limits[4];
    struct {
        uint32_t size, type;
        uint8_t flags;
    } info;
    uint8_t result, status, command;
    uint32_t data;
    uint8_t bytes[32];
} SMC;
_Static_assert(sizeof(SMC) == 80, "SMC ABI");

static double read_key(io_connect_t conn, const char *key) {
    SMC in = {0}, out = {0};
    for (int i = 0; i < 4; i++) {
        in.key = (in.key << 8) | (uint8_t)key[i];
    }
    for (int i = 0; i < 2; i++) {
        size_t len = sizeof(out);
        in.command = (i == 0) ? 9 : 5; // get info, read bytes
        if (IOConnectCallStructMethod(conn, 2, &in, sizeof(in), &out, &len) ||
            len != sizeof(out) || out.result) {
            return -1.0;
        }
        if (i == 0) {
            in.info = out.info;
        }
    }
    if (in.info.type == 'flt ' && in.info.size == 4) {
        float n = 0.0f;
        memcpy(&n, out.bytes, sizeof(n));
        return (double)n;
    }
    if (in.info.type == 'sp78' && in.info.size >= 2) {
        return (double)(int8_t)out.bytes[0] + (double)out.bytes[1] / 256.0;
    }
    if (in.info.type == 'fpe2' && in.info.size >= 2) {
        return (double)((uint32_t)out.bytes[0] * 256u + (uint32_t)out.bytes[1]) / 4.0;
    }
    fprintf(stderr, "%s: unknown %08x\n", key, in.info.type);
    return -1.0;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc == 2 && !strcmp(argv[1], "map")) {
            id<MTLDevice> display = CGDirectDisplayCopyCurrentMetalDevice(CGMainDisplayID());
            uint64_t display_rid = display ? display.registryID : 0;
            for (id<MTLDevice> d in MTLCopyAllDevices()) {
                const char *name = d.name ? d.name.UTF8String : "Unknown";
                printf("%llu %llu %d %llu %s\n",
                       (unsigned long long)d.registryID,
                       (unsigned long long)d.peerGroupID,
                       display_rid != 0 && display_rid == d.registryID ? 1 : 0,
                       (unsigned long long)d.recommendedMaxWorkingSetSize,
                       name);
            }
            return 0;
        }

        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
        io_connect_t conn = 0;
        if (!svc || IOServiceOpen(svc, mach_task_self(), 0, &conn)) {
            if (svc) IOObjectRelease(svc);
            return 1;
        }
        IOObjectRelease(svc);

        const char *keys[] = {
            "PDTR", "PSTR", "PG0R", "PG2R",
            "TG0D", "TG1D", "TG2D", "TG3D", "TG4D",
            "TG2P", "TG3P", "TG4P", "TG6P",
            "F0Ac", "F1Ac", "F2Ac"
        };
        printf("{");
        for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); ++i) {
            printf("\"%s\":%.3f,", keys[i], read_key(conn, keys[i]));
        }
        IOServiceClose(conn);

        printf("\"dies\":{");
        io_iterator_t it = 0;
        if (IOServiceGetMatchingServices(
                kIOMainPortDefault,
                IOServiceMatching("AMDRadeonX5000_AMDVega20GraphicsAccelerator"),
                &it)) {
            return 1;
        }
        io_object_t o = 0;
        int count = 0;
        while ((o = IOIteratorNext(it))) {
            uint64_t rid = 0;
            if (IORegistryEntryGetRegistryEntryID(o, &rid)) {
                IOObjectRelease(o);
                IOObjectRelease(it);
                return 1;
            }
            NSDictionary *s = CFBridgingRelease(
                IORegistryEntryCreateCFProperty(o, CFSTR("PerformanceStatistics"), NULL, 0)
            );
            printf("%s\"%llu\":{", count++ ? "," : "", (unsigned long long)rid);
            for (NSString *key in @[
                     @"vramFreeBytes",
                     @"inUseVidMemoryBytes",
                     @"Device Utilization %",
                     @"Core Clock(MHz)",
                     @"GPU Activity(%)"
                 ]) {
                printf("\"%s\":%lld,", key.UTF8String, s[key] ? [s[key] longLongValue] : -1LL);
            }
            long long orphan = s[@"orphanedReusableVidMemoryBytes"]
                                   ? [s[@"orphanedReusableVidMemoryBytes"] longLongValue]
                                   : -1LL;
            printf("\"orphan\":%lld}", orphan);
            IOObjectRelease(o);
        }
        IOObjectRelease(it);
        puts("}}");
        return count == 0 ? 1 : 0;
    }
}
