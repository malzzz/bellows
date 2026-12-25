#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace server_lab {
inline FILE * trace() {
    static FILE * file = []() -> FILE * {
        const char * path = std::getenv("TOSH_LAB_TRACE");
        if (!path || !*path) {
            return nullptr;
        }
        FILE * f = std::fopen(path, "wx");
        if (!f) {
            std::perror("TOSH_LAB_TRACE");
            std::abort();
        }
        return f;
    }();
    return file;
}

inline long long now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// One buffered record per event. Only sampled output IDs are logged.
inline void emit(const char * event, int task = -1, int slot = -1, int a = 0, int b = 0) {
    if (FILE * f = trace()) {
        std::fprintf(f, "%lld,%s,%d,%d,%d,%d\n", now(), event, task, slot, a, b);
    }
}

inline bool priority() {
    static const char * value = std::getenv("TOSH_LAB_PRIORITY");
    return value && std::strcmp(value, "1") == 0;
}

// After one promotion the oldest pending prompt gets the next ordinary turn.
// Never retain slot pointers across boundaries (including cancellation).
struct turns {
    bool owed = false;

    template<class List, class Eligible, class Pending, class FreshShort>
    void order(List & slots, Eligible eligible, Pending pending, FreshShort fresh_short) {
        if (owed || !std::all_of(slots.begin(), slots.end(), eligible)) {
            owed = false;
            return;
        }
        auto first = std::find_if(slots.begin(), slots.end(), pending);
        auto take = std::find_if(first, slots.end(), fresh_short);
        if (take != slots.end() && take != first) {
            std::rotate(first, take, take + 1);
            owed = true;
        }
    }
};
} // namespace server_lab
