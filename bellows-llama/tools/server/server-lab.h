#pragma once

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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

// Opt-in L3+L4 scheduler configuration. Production serving defaults remain unchanged when unset.
struct config {
    double  budget_ms        = 0.0;
    int32_t priority_mode    = 0;     // 0 = off, 1 = L2 fresh-short, 2 = L3 bounded continuation
    bool    isolate_short    = false; // L4: avoid mixing short prompts with deep/long prompts
    bool    shape_snap       = false; // L4: C7/collective dead-zone pruning and ubatch alignment
    int32_t short_max_tokens = 128;
    int32_t deep_ctx_tokens  = 1024;
    bool    l34_disabled     = false;

    bool l34_active() const {
        return !l34_disabled && (budget_ms > 0.0 || priority_mode >= 2 || isolate_short);
    }

    static bool ieq(const char * a, const char * b) {
        while (*a && *b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? (char) (*a - 'A' + 'a') : *a;
            const char cb = (*b >= 'A' && *b <= 'Z') ? (char) (*b - 'A' + 'a') : *b;
            if (ca != cb) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    }

    static bool env_truthy(const char * name) {
        const char * v = std::getenv(name);
        if (!v || v[0] == '\0') {
            return false;
        }
        return !ieq(v, "0") && !ieq(v, "false") && !ieq(v, "off") && !ieq(v, "no");
    }

    static bool env_present(const char * name) {
        const char * v = std::getenv(name);
        return v && v[0] != '\0';
    }

    static bool parse_i32(const char * name, int32_t & out) {
        const char * v = std::getenv(name);
        if (!v || v[0] == '\0') {
            return false;
        }
        char * end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        while (end && (*end == ' ' || *end == '\t')) {
            ++end;
        }
        if (end == v || *end != '\0' || parsed < INT32_MIN || parsed > INT32_MAX) {
            return false;
        }
        out = (int32_t) parsed;
        return true;
    }

    static config from_env() {
        config cfg;
        cfg.l34_disabled = env_truthy("TOSH_LAB_L34_DISABLE");

        int32_t parsed_prio = 0;
        if (parse_i32("TOSH_LAB_PRIORITY", parsed_prio) && parsed_prio > 0) {
            cfg.priority_mode = parsed_prio;
        }

        if (cfg.l34_disabled) {
            if (cfg.priority_mode >= 2) {
                cfg.priority_mode = 0;
            }
            return cfg;
        }

        if (const char * v = std::getenv("TOSH_LAB_BUDGET_MS"); v && v[0] != '\0') {
            char * end = nullptr;
            const double parsed = std::strtod(v, &end);
            while (end && (*end == ' ' || *end == '\t')) {
                ++end;
            }
            if (end != v && *end == '\0' && std::isfinite(parsed) && parsed > 0.0) {
                cfg.budget_ms = parsed;
            }
        }

        if (cfg.budget_ms > 0.0 && !env_present("TOSH_LAB_PRIORITY")) {
            cfg.priority_mode = 2;
        }

        if (env_present("TOSH_LAB_ISOLATE_SHORT")) {
            cfg.isolate_short = env_truthy("TOSH_LAB_ISOLATE_SHORT");
        } else {
            cfg.isolate_short = (cfg.budget_ms > 0.0 || cfg.priority_mode >= 2);
        }

        if (env_present("TOSH_LAB_SHAPE_SNAP")) {
            cfg.shape_snap = env_truthy("TOSH_LAB_SHAPE_SNAP");
        } else {
            cfg.shape_snap = (cfg.budget_ms > 0.0);
        }

        int32_t parsed_short = 0;
        if (parse_i32("TOSH_LAB_SHORT_MAX", parsed_short) && parsed_short > 0) {
            cfg.short_max_tokens = parsed_short;
        }

        int32_t parsed_deep = 0;
        if (parse_i32("TOSH_LAB_DEEP_CTX", parsed_deep) && parsed_deep >= 0) {
            cfg.deep_ctx_tokens = parsed_deep;
        }

        return cfg;
    }
};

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

    // L3 bounded continuation: prefer partially serviced short prompts before fresh shorts,
    // while strictly alternating 1-for-1 with the oldest pending prompt.
    template<class List, class Eligible, class Pending, class ContinuingShort, class FreshShort>
    bool order_bounded(List & slots, Eligible eligible, Pending pending,
                       ContinuingShort continuing_short, FreshShort fresh_short) {
        if (owed || !std::all_of(slots.begin(), slots.end(), eligible)) {
            owed = false;
            return false;
        }
        auto first = std::find_if(slots.begin(), slots.end(), pending);
        if (first == slots.end()) {
            return false;
        }
        auto take = std::find_if(first, slots.end(), continuing_short);
        if (take == slots.end()) {
            take = std::find_if(first, slots.end(), fresh_short);
        }
        if (take != slots.end() && take != first) {
            std::rotate(first, take, take + 1);
            owed = true;
            return true;
        }
        return false;
    }

    void cancel_promotion() {
        owed = false;
    }
};

// For split_equal(sequential=true), returns true iff the first eligible pending prompt
// slot in fill_order immediately follows some generating slot's seq_id (g_id + 1 == p_id).
template<class FillList, class GenList, class EligiblePrompt, class SlotId>
inline bool has_sequential_peel(const FillList & fill_order, const GenList & generating,
                                EligiblePrompt eligible_prompt, SlotId slot_id) {
    for (auto & s : fill_order) {
        if (!eligible_prompt(s)) {
            continue;
        }
        const int32_t pid = slot_id(s);
        for (const auto & g : generating) {
            if (slot_id(g) + 1 == pid) {
                return true;
            }
        }
        return false;
    }
    return false;
}

// Hardware tile and TP collective geometry for discrete chunk ladder construction (L4).
struct hardware_profile {
    enum class split_kind {
        simple,           // pure attention with unified KV: split_simple(n_ubatch)
        equal_unified,    // hybrid with unified KV: split_equal(n_ubatch, sequential=false)
        equal_sequential, // recurrent or non-unified multi-slot: split_equal(n_ubatch, sequential=true)
    };

    struct budget_plan {
        int32_t prompt_tokens = 0;
        size_t  rung_idx      = 0;
        int32_t target_rung   = 0;
    };

    int32_t n_batch        = 1024;
    int32_t n_ubatch       = 512;
    int32_t n_embd         = 0;
    int32_t tp_width       = 1;
    int64_t peer_min_elems = -1; // 327680 default on TP4; negative disables element gating
    int32_t peer_min_batch = 32; // 32 on TP2, 128 on TP4 row-override fallback
    bool    f32_oneshot    = false;
    bool    hybrid_or_rec  = false;
    bool    is_recurrent   = false;
    bool    kv_unified     = true;
    int32_t n_rs_seq       = 0;
    int32_t max_chunk      = 512;
    int32_t min_chunk      = 32;
    bool    shape_snap     = true;

    split_kind effective_split_kind() const {
        if (is_recurrent || !kv_unified) {
            return split_kind::equal_sequential;
        }
        return hybrid_or_rec ? split_kind::equal_unified : split_kind::simple;
    }

    bool uses_split_equal() const {
        return effective_split_kind() != split_kind::simple;
    }

    int32_t peer_min_rows() const {
        if (tp_width <= 1) {
            return 0;
        }
        if (tp_width > 2 && peer_min_elems > 0 && n_embd > 0) {
            return (int32_t) ((peer_min_elems + n_embd - 1) / n_embd);
        }
        return peer_min_batch > 0 ? peer_min_batch : 0;
    }

    bool in_f32_oneshot_dead_zone(int32_t ubatch_rows) const {
        if (tp_width <= 2 || !f32_oneshot) {
            return false;
        }
        const int32_t pmr = peer_min_rows();
        return pmr > 32 && ubatch_rows > 32 && ubatch_rows < pmr;
    }

    // Mirror ggml-metal-context.m collective gate and P0-3 precision precedence verbatim.
    static void apply_collective_env(hardware_profile & hw, const char * arch_name) {
        const bool f32_hint = arch_name && std::strcmp(arch_name, "nemochonk") == 0;
        const char * s32 = std::getenv("TOSH_MGPU_ONESHOT_F32");
        const char * s16 = std::getenv("TOSH_MGPU_ONESHOT_F16");
        const bool has_s32 = s32 && s32[0] != '\0';
        const bool has_s16 = s16 && s16[0] != '\0';
        int f16_mode = f32_hint ? 0 : -1;
        if (has_s32 && s32[0] == '1') {
            f16_mode = 0;
        } else if (has_s16) {
            f16_mode = s16[0] == '0' ? 0 : 1;
        } else if (has_s32 && s32[0] == '0') {
            f16_mode = -1;
        }
        hw.f32_oneshot = (f16_mode == 0);

        const char * sb = std::getenv("TOSH_MGPU_PEER_MIN_BATCH");
        const char * se = std::getenv("TOSH_MGPU_PEER_MIN_ELEMS");
        if (sb && sb[0] != '\0') {
            const int64_t v = std::atoll(sb);
            hw.peer_min_batch = v < 0 ? 0 : (int32_t) v;
        } else {
            hw.peer_min_batch = hw.tp_width > 2 ? 128 : 32;
        }

        if (se && se[0] != '\0') {
            const int64_t v = std::atoll(se);
            hw.peer_min_elems = v < 0 ? 0 : v;
        } else if (sb && sb[0] != '\0') {
            hw.peer_min_elems = -1;
        } else if (hw.tp_width > 2) {
            hw.peer_min_elems = 327680;
        } else {
            hw.peer_min_elems = -1;
        }
    }

    std::vector<int32_t> build_ladder() const {
        static constexpr int32_t k_rungs[] = { 32, 64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 };
        const int32_t hard_cap = std::max<int32_t>(1, std::min(n_batch, n_ubatch));
        const int32_t cap = std::max<int32_t>(1, max_chunk > 0 ? std::min(max_chunk, hard_cap) : hard_cap);
        const int32_t floor_chunk = min_chunk > 0 ? std::min(min_chunk, cap) : std::min<int32_t>(32, cap);

        std::vector<int32_t> ladder;
        for (int32_t r : k_rungs) {
            if (r >= floor_chunk && r <= cap) {
                ladder.push_back(r);
            }
        }
        if (ladder.empty()) {
            ladder.push_back(cap);
        }
        if (shape_snap && tp_width > 2 && f32_oneshot) {
            const int32_t pmr = peer_min_rows();
            if (pmr > 32) {
                std::vector<int32_t> pruned;
                for (int32_t r : ladder) {
                    if (!(r > 32 && r < pmr)) {
                        pruned.push_back(r);
                    }
                }
                if (!pruned.empty()) {
                    ladder.swap(pruned);
                }
            }
        }
        return ladder;
    }

    // Align prompt token budget and effective ladder rung given active decode tokens and split mode.
    budget_plan plan_prompt_budget(const std::vector<int32_t> & ladder, size_t rung_idx,
                                   int32_t n_decode, bool decode_unit_rows, bool seq_peel = false) const {
        if (ladder.empty()) {
            const int32_t fallback = std::max<int32_t>(1, n_ubatch);
            const int32_t room = n_batch > n_decode ? (n_batch - n_decode) : 0;
            return { std::min(fallback, room), 0, fallback };
        }
        const size_t  k    = std::min(rung_idx, ladder.size() - 1);
        const int32_t rung = ladder[k];
        if (n_batch <= n_decode) {
            return { 0, k, rung };
        }
        const int32_t room = n_batch - n_decode;
        if (!shape_snap) {
            return { std::min(rung, room), k, rung };
        }
        const split_kind sk = effective_split_kind();
        if (sk != split_kind::simple) {
            // split_equal peels 1 prompt token into a decode ubatch iff decode slots are unit rows
            // and either unified (non-sequential) or a decode slot has seq_id == prompt_seq_id - 1.
            const bool can_peel = n_decode > 0 && decode_unit_rows && n_decode < n_ubatch &&
                (sk == split_kind::equal_unified || seq_peel);
            const int32_t need_tail = n_rs_seq > 0 ? n_rs_seq : 0;
            if (can_peel && rung > need_tail) {
                if (rung <= n_ubatch && rung + 1 <= room) {
                    return { rung + 1, k, rung };
                }
                for (size_t j = k; j > 0; --j) {
                    const size_t idx = j - 1;
                    if (ladder[idx] > need_tail && ladder[idx] <= n_ubatch && ladder[idx] + 1 <= room) {
                        return { ladder[idx] + 1, idx, ladder[idx] };
                    }
                }
                return { std::min(rung, room), k, rung };
            }
            if (rung <= room) {
                return { rung, k, rung };
            }
            for (size_t j = k; j > 0; --j) {
                const size_t idx = j - 1;
                if (ladder[idx] <= room) {
                    return { ladder[idx], idx, ladder[idx] };
                }
            }
            return { room, k, rung };
        }
        if (n_decode == 0) {
            if (rung <= room) {
                return { rung, k, rung };
            }
            for (size_t j = k; j > 0; --j) {
                const size_t idx = j - 1;
                if (ladder[idx] <= room) {
                    return { ladder[idx], idx, ladder[idx] };
                }
            }
            return { room, k, rung };
        }
        if (rung > n_decode && rung <= n_ubatch && rung <= n_batch) {
            return { rung - n_decode, k, rung };
        }
        for (size_t j = 0; j < ladder.size(); ++j) {
            if (ladder[j] > n_decode && ladder[j] <= n_ubatch && ladder[j] <= n_batch) {
                return { ladder[j] - n_decode, j, ladder[j] };
            }
        }
        return { std::min(std::max<int32_t>(1, rung), room), k, rung };
    }

    int32_t prompt_budget(const std::vector<int32_t> & ladder, int32_t rung,
                          int32_t n_decode, bool decode_unit_rows, bool seq_peel = false) const {
        size_t idx = ladder.empty() ? 0 : ladder.size() - 1;
        for (size_t i = 0; i < ladder.size(); ++i) {
            if (ladder[i] == rung) {
                idx = i;
                break;
            }
        }
        if (!ladder.empty() && ladder[idx] == rung) {
            return plan_prompt_budget(ladder, idx, n_decode, decode_unit_rows, seq_peel).prompt_tokens;
        }
        std::vector<int32_t> single = { rung };
        return plan_prompt_budget(single, 0, n_decode, decode_unit_rows, seq_peel).prompt_tokens;
    }
};

// Closed-loop per-rung EWMA step-time controller over the discrete ladder (L3+L4).
struct step_controller {
    static constexpr double  k_ema_alpha        = 0.35;
    static constexpr double  k_headroom_up      = 0.85;
    static constexpr int32_t k_probe_interval   = 3;
    static constexpr int32_t k_initial_backoff  = 4;
    static constexpr int32_t k_max_backoff      = 32;
    static constexpr int32_t k_pos_stale_delta  = 8192;
    static constexpr int32_t k_secant_pos_delta = 16384;

    struct pending_step {
        bool    active          = false;
        size_t  rung_idx        = 0;
        int32_t target_rung     = 0;
        int32_t expected_prompt = 0;
        int32_t n_decode        = 0;
        int32_t n_prompt        = 0;
        int32_t prompt_pos      = -1;
        bool    isolated        = false;
    };

    hardware_profile     hw;
    std::vector<int32_t> ladder;
    std::vector<double>  rung_ms;
    std::vector<int32_t> rung_pos;
    double  budget_ms         = 0.0;
    size_t  rung_idx          = 0;
    int32_t under_streak      = 0;
    int32_t up_cooldown       = 0;
    int32_t up_backoff        = k_initial_backoff;
    bool    probing_up        = false;
    double  last_fail_base_ms = 0.0;
    int32_t last_prompt_pos   = -1;
    bool    had_unsynced_prev = false;

    void init(const hardware_profile & profile, double target_budget_ms) {
        hw                = profile;
        budget_ms         = (std::isfinite(target_budget_ms) && target_budget_ms > 0.0) ? target_budget_ms : 0.0;
        ladder            = hw.build_ladder();
        rung_ms.assign(ladder.size(), 0.0);
        rung_pos.assign(ladder.size(), -1);
        rung_idx          = ladder.empty() ? 0 : ladder.size() - 1;
        for (size_t i = 0; i < ladder.size(); ++i) {
            if (ladder[i] >= 128) {
                rung_idx = i;
                break;
            }
        }
        under_streak      = 0;
        up_cooldown       = 0;
        up_backoff        = k_initial_backoff;
        probing_up        = false;
        last_fail_base_ms = 0.0;
        last_prompt_pos   = -1;
        had_unsynced_prev = false;
    }

    bool enabled() const {
        return budget_ms > 0.0 && !ladder.empty();
    }

    int32_t current_rung() const {
        if (ladder.empty()) {
            return std::max<int32_t>(1, hw.n_ubatch);
        }
        return ladder[std::min(rung_idx, ladder.size() - 1)];
    }

    hardware_profile::budget_plan plan_prompt_budget(int32_t n_decode, bool decode_unit_rows,
                                                     bool seq_peel = false) const {
        return hw.plan_prompt_budget(ladder, rung_idx, n_decode, decode_unit_rows, seq_peel);
    }

    int32_t prompt_budget(int32_t n_decode, bool decode_unit_rows, bool seq_peel = false) const {
        return plan_prompt_budget(n_decode, decode_unit_rows, seq_peel).prompt_tokens;
    }

    void on_sync() {
        had_unsynced_prev = false;
    }

    void on_reset() {
        had_unsynced_prev = false;
        under_streak      = 0;
        probing_up        = false;
    }

    double predict_next_rung_ms(size_t k, int32_t cur_pos) const {
        const double next_r = (double) ladder[k + 1];
        const double cur_r  = (double) ladder[k];
        const double cur_ms = rung_ms[k];
        for (size_t j = k; j > 0; --j) {
            const size_t idx = j - 1;
            if (rung_ms[idx] > 0.0) {
                if (cur_pos >= 0 && rung_pos[idx] >= 0 && std::abs(cur_pos - rung_pos[idx]) >= k_secant_pos_delta) {
                    continue;
                }
                const double prev_r  = (double) ladder[idx];
                const double prev_ms = rung_ms[idx];
                const double slope   = std::max(0.0, (cur_ms - prev_ms) / (cur_r - prev_r));
                return cur_ms + slope * (next_r - cur_r);
            }
        }
        const double ratio = next_r / cur_r;
        return cur_ms * (0.30 + 0.70 * ratio);
    }

    bool observe_step(const pending_step & step, bool has_output, double dt_ms) {
        if (!enabled()) {
            return false;
        }
        if (!has_output) {
            had_unsynced_prev = true;
            return false;
        }
        const bool clean_sync = !had_unsynced_prev;
        had_unsynced_prev = false;
        if (!clean_sync || !step.active || step.n_prompt <= 0 || !std::isfinite(dt_ms) || dt_ms <= 0.0) {
            return false;
        }
        if (step.isolated) {
            if (dt_ms > budget_ms * 1.25 && step.n_prompt <= current_rung()) {
                under_streak = 0;
            }
            return true;
        }

        const size_t k = std::min(step.rung_idx, ladder.size() - 1);
        const int32_t ref_prompt = step.expected_prompt > 0 ? step.expected_prompt : ladder[k];
        const int32_t min_meaningful = std::max<int32_t>(1, ref_prompt / 2);
        if (step.n_prompt < min_meaningful) {
            if (dt_ms > budget_ms * 1.15 && k == rung_idx) {
                under_streak = 0;
                probing_up   = false;
                if (rung_idx > 0) {
                    --rung_idx;
                    up_cooldown = k_initial_backoff;
                    up_backoff  = k_initial_backoff;
                }
            }
            return true;
        }

        if (last_prompt_pos >= 2048 && step.prompt_pos >= 0 && step.prompt_pos + 1024 < last_prompt_pos) {
            std::fill(rung_ms.begin(), rung_ms.end(), 0.0);
            std::fill(rung_pos.begin(), rung_pos.end(), -1);
            up_cooldown       = 0;
            up_backoff        = k_initial_backoff;
            last_fail_base_ms = 0.0;
            under_streak      = 0;
        }
        if (step.prompt_pos >= 0) {
            last_prompt_pos = step.prompt_pos;
        }

        const bool pos_stale = rung_pos[k] >= 0 && step.prompt_pos >= 0 &&
            std::abs(step.prompt_pos - rung_pos[k]) >= k_pos_stale_delta;
        if (rung_ms[k] <= 0.0 || pos_stale) {
            rung_ms[k] = dt_ms;
        } else {
            rung_ms[k] = k_ema_alpha * dt_ms + (1.0 - k_ema_alpha) * rung_ms[k];
        }
        if (step.prompt_pos >= 0) {
            rung_pos[k] = step.prompt_pos;
        }

        const bool overshot = dt_ms > budget_ms * 1.15 || rung_ms[k] > budget_ms;
        if (k != rung_idx) {
            if (k < rung_idx && overshot) {
                under_streak = 0;
                probing_up   = false;
                rung_idx     = k > 0 ? k - 1 : 0;
                up_cooldown  = k_initial_backoff;
                up_backoff   = k_initial_backoff;
            }
            return true;
        }

        if (overshot) {
            under_streak = 0;
            const bool was_probe = probing_up;
            probing_up = false;
            if (rung_idx > 0) {
                const size_t drop = (dt_ms > budget_ms * 1.8 && rung_idx >= 2) ? 2 : 1;
                rung_idx -= drop;
                if (was_probe) {
                    up_cooldown = up_backoff;
                    up_backoff  = std::min<int32_t>(k_max_backoff, up_backoff * 2);
                } else {
                    up_backoff  = k_initial_backoff;
                    up_cooldown = k_initial_backoff;
                }
                const double base = rung_ms[rung_idx];
                last_fail_base_ms = base > 0.0 ? base : budget_ms;
            }
            return true;
        }

        if (probing_up) {
            probing_up        = false;
            up_backoff        = k_initial_backoff;
            up_cooldown       = 0;
            last_fail_base_ms = 0.0;
        }
        if (up_cooldown > 0) {
            --up_cooldown;
            if (last_fail_base_ms > 0.0 && rung_ms[k] < last_fail_base_ms * 0.80) {
                up_cooldown = 0;
                up_backoff  = k_initial_backoff;
            }
        }

        if (rung_ms[k] <= budget_ms * k_headroom_up && dt_ms <= budget_ms) {
            ++under_streak;
            if (rung_idx + 1 < ladder.size() && under_streak >= k_probe_interval && up_cooldown == 0) {
                const double pred_ms          = predict_next_rung_ms(k, step.prompt_pos);
                const double prev_upper       = rung_ms[k + 1];
                const bool   upper_unseen     = prev_upper <= 0.0;
                const bool   upper_known_slow = prev_upper > budget_ms;
                const double margin           = upper_known_slow ? 0.92 : 0.98;
                const bool   explore_unseen   = upper_unseen && rung_ms[k] <= budget_ms * 0.65;
                if (pred_ms <= budget_ms * margin || explore_unseen) {
                    ++rung_idx;
                    under_streak = 0;
                    probing_up   = true;
                }
            }
        } else {
            under_streak = 0;
        }
        return true;
    }
};
} // namespace server_lab
