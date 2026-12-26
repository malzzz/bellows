/* Passwordless read-only AppleSMC IOKit reader for MacPro7,1 (no Metal/GPU SDK deps). */
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint32_t key;
    uint8_t version[6];
    uint16_t pad;
    uint32_t limits[4];
    struct {
        uint32_t size;
        uint32_t type;
        uint8_t flags;
    } info;
    uint8_t result;
    uint8_t status;
    uint8_t command;
    uint32_t data;
    uint8_t bytes[32];
} BellowsSmcStruct;

_Static_assert(sizeof(BellowsSmcStruct) == 80, "AppleSMC struct ABI must be 80 bytes");

typedef struct {
    double pdtr;
    double pstr;
    double pg0r;
    double pg2r;
    double tg0d;
    double tg1d;
    double tg2d;
    double tg3d;
    double tg4d;
    double tg2p;
    double tg3p;
    double tg4p;
    double tg6p;
    double f0ac;
    double f1ac;
    double f2ac;
} BellowsSmcRaw;

static uint32_t smc_fourcc(const char key[4]) {
    return ((uint32_t)(uint8_t)key[0] << 24) |
           ((uint32_t)(uint8_t)key[1] << 16) |
           ((uint32_t)(uint8_t)key[2] << 8) |
           (uint32_t)(uint8_t)key[3];
}

static double smc_read_key(io_connect_t conn, const char key[4]) {
    BellowsSmcStruct in_s;
    BellowsSmcStruct out_s;
    memset(&in_s, 0, sizeof(in_s));
    in_s.key = smc_fourcc(key);

    for (int step = 0; step < 2; ++step) {
        memset(&out_s, 0, sizeof(out_s));
        size_t out_len = sizeof(out_s);
        in_s.command = (step == 0) ? 9 : 5; /* 9 = get key info, 5 = read key bytes */
        kern_return_t kr = IOConnectCallStructMethod(
            conn, 2, &in_s, sizeof(in_s), &out_s, &out_len
        );
        if (kr != KERN_SUCCESS || out_len != sizeof(out_s) || out_s.result != 0) {
            return -1.0;
        }
        if (step == 0) {
            in_s.info = out_s.info;
        }
    }

    if (in_s.info.type == smc_fourcc("flt ") && in_s.info.size == 4) {
        float val = 0.0f;
        memcpy(&val, out_s.bytes, sizeof(val));
        return (double)val;
    }
    if (in_s.info.type == smc_fourcc("sp78") && in_s.info.size >= 2) {
        return (double)(int8_t)out_s.bytes[0] + (double)out_s.bytes[1] / 256.0;
    }
    if (in_s.info.type == smc_fourcc("fpe2") && in_s.info.size >= 2) {
        return (double)((uint32_t)out_s.bytes[0] * 256u + (uint32_t)out_s.bytes[1]) / 4.0;
    }
    return -1.0;
}

int bellows_hw_read_applesmc(BellowsSmcRaw *out_raw) {
    if (!out_raw) {
        return -1;
    }
    io_service_t svc = IOServiceGetMatchingService(
        kIOMainPortDefault, IOServiceMatching("AppleSMC")
    );
    if (!svc) {
        return -2;
    }
    io_connect_t conn = 0;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS || !conn) {
        return -3;
    }

    out_raw->pdtr = smc_read_key(conn, "PDTR");
    out_raw->pstr = smc_read_key(conn, "PSTR");
    out_raw->pg0r = smc_read_key(conn, "PG0R");
    out_raw->pg2r = smc_read_key(conn, "PG2R");
    out_raw->tg0d = smc_read_key(conn, "TG0D");
    out_raw->tg1d = smc_read_key(conn, "TG1D");
    out_raw->tg2d = smc_read_key(conn, "TG2D");
    out_raw->tg3d = smc_read_key(conn, "TG3D");
    out_raw->tg4d = smc_read_key(conn, "TG4D");
    out_raw->tg2p = smc_read_key(conn, "TG2P");
    out_raw->tg3p = smc_read_key(conn, "TG3P");
    out_raw->tg4p = smc_read_key(conn, "TG4P");
    out_raw->tg6p = smc_read_key(conn, "TG6P");
    out_raw->f0ac = smc_read_key(conn, "F0Ac");
    out_raw->f1ac = smc_read_key(conn, "F1Ac");
    out_raw->f2ac = smc_read_key(conn, "F2Ac");

    IOServiceClose(conn);
    return 0;
}
