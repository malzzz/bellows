// Read-only MacPro7,1 sampler. Metal enumeration runs only with "map".
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>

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
    for (int i = 0; i < 4; i++) in.key = in.key << 8 | key[i];
    for (int i = 0; i < 2; i++) {
        size_t len = sizeof(out);
        in.command = i == 0 ? 9 : 5; // get info, read bytes
        if (IOConnectCallStructMethod(conn, 2, &in, sizeof(in), &out, &len) || len != sizeof(out) || out.result) return -1;
        if (!i) in.info = out.info;
    }
    if (in.info.type == 'flt ' && in.info.size == 4) {
        float n;
        memcpy(&n, out.bytes, sizeof(n));
        return n;
    }
    if (in.info.type == 'sp78') return (int8_t)out.bytes[0] + out.bytes[1]/256.;
    if (in.info.type == 'fpe2') return (out.bytes[0]*256 + out.bytes[1])/4.;
    fprintf(stderr, "%s: unknown %08x\n", key, in.info.type);
    return -1;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc == 2 && !strcmp(argv[1], "map")) {
            id<MTLDevice> display = CGDirectDisplayCopyCurrentMetalDevice(CGMainDisplayID());
            for (id<MTLDevice> d in MTLCopyAllDevices()) {
                printf("%llu %llu %d %llu %s\n", d.registryID, d.peerGroupID, display.registryID == d.registryID,
                       (unsigned long long)d.recommendedMaxWorkingSetSize, d.name.UTF8String);
            }
            return 0;
        }
        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AppleSMC"));
        io_connect_t conn;
        if (!svc || IOServiceOpen(svc, mach_task_self(), 0, &conn)) return 1;
        IOObjectRelease(svc);
        const char *keys[] = {"PDTR","PSTR","PG0R","PG2R","TG0D","TG1D","TG2D","TG3D","TG4D","TG2P","TG3P","TG4P","TG6P","F0Ac","F1Ac","F2Ac"};
        printf("{");
        for (size_t i = 0; i < sizeof(keys)/sizeof(keys[0]); ++i)
            printf("\"%s\":%.3f,", keys[i], read_key(conn, keys[i]));
        IOServiceClose(conn);
        printf("\"dies\":{");
        io_iterator_t it;
        if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AMDRadeonX5000_AMDVega20GraphicsAccelerator"), &it)) return 1;
        io_object_t o;
        int count = 0;
        while ((o = IOIteratorNext(it))) {
            uint64_t rid;
            if (IORegistryEntryGetRegistryEntryID(o, &rid)) return 1;
            NSDictionary *s = CFBridgingRelease(IORegistryEntryCreateCFProperty(o, CFSTR("PerformanceStatistics"), NULL, 0));
            printf("%s\"%llu\":{", count++ ? "," : "", rid);
            for (NSString *key in @[@"vramFreeBytes", @"inUseVidMemoryBytes", @"Device Utilization %", @"Core Clock(MHz)", @"GPU Activity(%)"]) {
                printf("\"%s\":%lld,", key.UTF8String, s[key] ? [s[key] longLongValue] : -1);
            }
            printf("\"orphan\":%lld}", [s[@"orphanedReusableVidMemoryBytes"] longLongValue]);
            IOObjectRelease(o);
        }
        IOObjectRelease(it);
        puts("}}");
        return count != 4;
    }
}
