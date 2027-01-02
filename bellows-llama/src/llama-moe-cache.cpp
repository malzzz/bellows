#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#elif defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class    = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr int   prot_class = n_class; // optional eviction-shielded list (lazy stage protection, O(1) skip in victim())
    static constexpr int   n_lists    = n_class + 1;
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   layer_passes; // [n_layer] loop passes per token for each physical layer
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class (0..n_class-1) plus prot_class for eviction-shielded slots; head is LRU end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_lists];
    int32_t tail[n_lists];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    // lazy eviction shielding (allocated only when set_protected_keys is called)
    std::vector<uint32_t> prot_gen; // [n_layer*n_expert]
    uint32_t cur_prot_gen = 0;
    std::vector<int32_t> active_prot_keys;
    uint64_t prot_hits  = 0;
    uint64_t prot_fills = 0;

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        layer_passes.assign(n_layer, 1);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_lists; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        if (n_slots > 0) {
            head[0] = 0;
            tail[0] = n_slots - 1;
        }
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        prot_gen.clear();
        cur_prot_gen = 0;
        active_prot_keys.clear();
        prot_hits  = 0;
        prot_fills = 0;
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        if (crf[key] <= 1.0f) {
            return 0;
        }
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    bool is_protected(int32_t key) const {
        return cur_prot_gen != 0 && key >= 0 && (size_t) key < prot_gen.size() && prot_gen[key] == cur_prot_gen;
    }

    int target_list(int32_t key) const {
        return is_protected(key) ? prot_class : class_of(key);
    }

    // unlink slot s from its current class list without re-inserting it
    void unlink(int32_t s) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = -1;
    }

    // normalized token age matching victim() across mixed-pass layer groups
    double norm_age_of(int32_t key) const {
        const int32_t il = key_layer(key);
        return (double) (clock[il] - last_use[key]) / (double) layer_passes[il];
    }

    // update lazy eviction-shielded key set without speculative prefetch (0 transfer bytes)
    void set_protected_keys(const std::vector<int32_t> & new_keys) {
        if (n_slots <= 0 || crf.empty()) {
            return;
        }
        if (prot_gen.empty()) {
            prot_gen.assign(crf.size(), 0);
        }
        if (++cur_prot_gen == 0) {
            std::fill(prot_gen.begin(), prot_gen.end(), 0);
            cur_prot_gen = 1;
        }
        std::vector<int32_t> dedup_new;
        dedup_new.reserve(new_keys.size());
        for (int32_t k : new_keys) {
            if (k >= 0 && (size_t) k < prot_gen.size() && prot_gen[k] != cur_prot_gen) {
                prot_gen[k] = cur_prot_gen;
                dedup_new.push_back(k);
            }
        }

        // demote resident slots leaving protection via age-ordered linear merge into each class list
        // so ClassLRU's head-is-oldest-age invariant holds across existing and demoted slots
        struct age_slot_item {
            double  age;
            int32_t key;
            int32_t slot;
        };
        std::array<std::vector<age_slot_item>, n_class> by_class;
        for (int32_t k : active_prot_keys) {
            if (k >= 0 && (size_t) k < prot_gen.size() && prot_gen[k] != cur_prot_gen) {
                const int32_t il = key_layer(k);
                const int32_t e  = key_expert(k);
                if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr) {
                    const int32_t s = slot_map[il][e];
                    if (s >= 0 && s < n_slots) {
                        const int c = class_of(k);
                        by_class[c].push_back({ norm_age_of(k), k, s });
                    }
                }
            }
        }
        auto oldest_first = [](const age_slot_item & a, const age_slot_item & b) {
            if (a.age != b.age) {
                return a.age > b.age;
            }
            return a.key < b.key;
        };
        for (int c = 0; c < n_class; ++c) {
            auto & dlist = by_class[c];
            if (dlist.empty()) {
                continue;
            }
            std::sort(dlist.begin(), dlist.end(), oldest_first);
            for (const age_slot_item & item : dlist) {
                unlink(item.slot);
                list_of[item.slot] = (int8_t) c;
            }
            int32_t cur = head[c];
            for (const age_slot_item & item : dlist) {
                while (cur >= 0 && (key_of[cur] < 0 || norm_age_of(key_of[cur]) >= item.age)) {
                    cur = next[cur];
                }
                const int32_t s = item.slot;
                if (cur < 0) {
                    prev[s] = tail[c];
                    next[s] = -1;
                    if (tail[c] >= 0) {
                        next[tail[c]] = s;
                    } else {
                        head[c] = s;
                    }
                    tail[c] = s;
                } else {
                    const int32_t p = prev[cur];
                    prev[s]   = p;
                    next[s]   = cur;
                    prev[cur] = s;
                    if (p >= 0) {
                        next[p] = s;
                    } else {
                        head[c] = s;
                    }
                }
            }
        }

        // promote already-resident slots entering protection in oldest-first order for LRU-consistent fallback
        std::vector<age_slot_item> promote;
        promote.reserve(dedup_new.size());
        for (int32_t k : dedup_new) {
            const int32_t il = key_layer(k);
            const int32_t e  = key_expert(k);
            if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr) {
                const int32_t s = slot_map[il][e];
                if (s >= 0 && s < n_slots && list_of[s] != prot_class) {
                    promote.push_back({ norm_age_of(k), k, s });
                }
            }
        }
        std::sort(promote.begin(), promote.end(), oldest_first);
        for (const age_slot_item & item : promote) {
            move(item.slot, prot_class);
        }
        active_prot_keys = std::move(dedup_new);
    }

    // the CRF of a key, decayed by the token age since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        const float age = (float) (clock[il] - last_use[key]) / (float) layer_passes[il];
        return crf[key]*std::exp2(-age/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int32_t kl  = key_layer(key);
            const double  pw  = (double) layer_passes[kl];
            const double  age = (double) (clock[kl] - last_use[key]) / pw;
            const double  score = std::ldexp(age, -c) / pw; // token_age / (2^class * passes)
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            // fallback: evict LRU slot from prot_class not selected by this plan()
            res = candidate(prot_class, il);
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                const bool prot = is_protected(key);
                move(slots[e], prot ? prot_class : class_of(key));
                if (prot) {
                    prot_hits++;
                }
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            const bool prot = is_protected(key);
            move(s, prot ? prot_class : class_of(key));
            if (prot) {
                prot_fills++;
            }
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }

    struct survivor {
        int32_t old_slot;
        int32_t key;
        int8_t  cls;
        double  evict_score;
    };

    // Collect up to max_keep hottest/protected resident slots, sorted by old_slot ASCENDING
    // so D2D/D2H transfers coalesce contiguous slot runs.
    std::vector<survivor> collect_survivors(int32_t max_keep) const {
        std::vector<survivor> res;
        if (max_keep <= 0 || n_filled <= 0) {
            return res;
        }
        res.reserve((size_t) n_filled);
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t k = key_of[s];
            if (k < 0) {
                continue;
            }
            const int8_t c = list_of[s];
            double sc = -1e30;
            if (c != prot_class) {
                const int32_t il = key_layer(k);
                const double pw = (double) std::max<int32_t>(1, layer_passes[il]);
                sc = std::ldexp(norm_age_of(k), -c) / pw;
            }
            res.push_back({ s, k, c, sc });
        }
        if ((int32_t) res.size() > max_keep) {
            // Keep lowest evict_score (protected and hottest slots first)
            std::partial_sort(res.begin(), res.begin() + max_keep, res.end(),
                [](const survivor & a, const survivor & b) {
                    if (a.evict_score != b.evict_score) {
                        return a.evict_score < b.evict_score;
                    }
                    return a.key < b.key;
                });
            res.resize((size_t) max_keep);
        }
        // Sort survivors by old_slot ascending for maximal contiguous GPU/PCIe copy coalescing
        std::sort(res.begin(), res.end(), [](const survivor & a, const survivor & b) {
            return a.old_slot < b.old_slot;
        });
        return res;
    }

    // Rebuild slot state for new_n_slots placing surv[i] into new slot i, preserving CRF/age/class lists.
    void resize_from_survivors(int32_t new_n_slots, const std::vector<survivor> & surv) {
        GGML_ASSERT((int32_t) surv.size() <= new_n_slots);
        n_slots  = new_n_slots;
        empty    = new_n_slots;
        n_filled = 0;

        for (int32_t * sm : slot_map) {
            if (sm != nullptr) {
                std::fill(sm, sm + n_expert, empty);
            }
        }

        key_of.assign(n_slots, -1);
        prev.assign(n_slots, -1);
        next.assign(n_slots, -1);
        list_of.assign(n_slots, 0);
        for (int c = 0; c < n_lists; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }

        auto push_tail = [&](int32_t s, int c) {
            prev[s] = tail[c];
            next[s] = -1;
            if (tail[c] >= 0) {
                next[tail[c]] = s;
            } else {
                head[c] = s;
            }
            tail[c] = s;
            list_of[s] = (int8_t) c;
        };

        // Empty slots first at head of class 0 so victim() reuses empty slots before evicting
        for (int32_t s = (int32_t) surv.size(); s < n_slots; ++s) {
            push_tail(s, 0);
        }

        // Group surviving slots by class and sort oldest-age-first to preserve ClassLRU head invariant
        struct aged_slot {
            int32_t new_slot;
            int32_t key;
            double  age;
        };
        std::array<std::vector<aged_slot>, n_lists> by_class;
        for (size_t i = 0; i < surv.size(); ++i) {
            const int32_t ns = (int32_t) i;
            const int32_t k  = surv[i].key;
            const int c = std::clamp<int>(surv[i].cls, 0, n_lists - 1);
            key_of[ns] = k;
            const int32_t il = key_layer(k);
            const int32_t e  = key_expert(k);
            if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr) {
                slot_map[il][e] = ns;
            }
            by_class[c].push_back({ ns, k, norm_age_of(k) });
            n_filled++;
        }
        for (int c = 0; c < n_lists; ++c) {
            auto & v = by_class[c];
            std::sort(v.begin(), v.end(), [](const aged_slot & a, const aged_slot & b) {
                if (a.age != b.age) {
                    return a.age > b.age;
                }
                return a.key < b.key;
            });
            for (const aged_slot & item : v) {
                push_tail(item.new_slot, c);
            }
        }
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(__APPLE__)
    uint64_t mem_total = 0;
    size_t len = sizeof(mem_total);
    if (sysctlbyname("hw.memsize", &mem_total, &len, nullptr, 0) != 0 || mem_total == 0) {
        return 0;
    }
    const mach_port_t host = mach_host_self();
    vm_size_t page_size = 0;
    if (host_page_size(host, &page_size) != KERN_SUCCESS || page_size == 0) {
        page_size = 4096;
    }
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const kern_return_t kr = host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (kr != KERN_SUCCESS) {
        return 0;
    }
    // RAM usable by the UBC file cache: total minus wired, non-purgeable anonymous, and compressed pages
    const uint64_t non_purgeable_internal =
        vm.internal_page_count > vm.purgeable_count ? (uint64_t) (vm.internal_page_count - vm.purgeable_count) : 0;
    const uint64_t non_file_bytes =
        ((uint64_t) vm.wire_count + non_purgeable_internal + (uint64_t) vm.compressor_page_count) * (uint64_t) page_size;
    return mem_total > non_file_bytes ? (size_t) (mem_total - non_file_bytes) : 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
    };

    static constexpr int32_t n_threads = 8;
    static constexpr size_t  slot_size = 2ull*1024*1024; // per read
    static constexpr int32_t n_slots   = 4*n_threads;    // per device, so that the reads run ahead of the uploads

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    // a read into a slot and the upload from it
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          skew;   // of src in buf
        size_t          n;      // bytes uploaded
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
        bool sync_host_copy = false; // true when set_tensor_async copies out of the slot before returning
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    bool   ok    = true; // false after a failed read, then the uploads read through mmap
    size_t bytes = 0;    // read with direct I/O

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align = f->read_alignment();
            if (!f->has_direct_io() || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            bool sync_host_copy = false;
#if defined(__APPLE__)
            if (buft == nullptr) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                if (reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "MTL") == 0) {
                    buft = ggml_backend_cpu_buffer_type();
                    // Metal's set_tensor_async synchronously copies data into its own staging buffer before returning
                    sync_host_copy = true;
                }
            }
#endif
            const size_t alloc_bytes = n_slots*slot_size + (sync_host_copy ? align_max : 0);
            ggml_backend_buffer_ptr buf(buft ? ggml_backend_buft_alloc_buffer(buft, alloc_bytes) : nullptr);
            uint8_t * raw_base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            uint8_t * base = raw_base ? (sync_host_copy ? (uint8_t *) GGML_PAD((uintptr_t) raw_base, align_max) : raw_base) : nullptr;
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no %s buffer for %s, its experts are read through mmap\n",
                    __func__, sync_host_copy ? "aligned staging" : "pinned", ggml_backend_name(backend));
                continue;
            }
            stage & st = stages[backend];
            st.buf = std::move(buf);
            st.sync_host_copy = sync_host_copy;
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, sync_host_copy ? nullptr : ggml_backend_event_new(dev), false });
            }
        }
        if (stages.empty()) {
            return;
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d %s slots of %zu MiB per device\n",
            __func__, n_threads, n_slots, stages.begin()->second.sync_host_copy ? "aligned" : "pinned", slot_size/1024/1024);
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32) || defined(__APPLE__)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = CreateEventW(nullptr, TRUE, FALSE, nullptr);
            if (ov.hEvent == nullptr) {
                return false;
            }
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            CloseHandle(ov.hEvent);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads
        pieces.clear();
        for (const range & r : ranges) {
            const file * f = find(r.src, r.size);
            if (f == nullptr) {
                ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                continue;
            }
            for (size_t done = 0; done < r.size; ) {
                const size_t offs   = (r.src - f->addr) + done;
                const size_t skew   = offs & (f->align - 1);
                const size_t n      = std::min(r.size - done, slot_size - skew);
                const size_t n_read = GGML_PAD(skew + n, f->align);
                const size_t start  = offs - skew;
                pieces.push_back({ f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, r.dst, r.offs + done, r.src + done, skew, n });
                done += n;
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                ggml_backend_tensor_set_async(backend, p.dst, p.buf + p.skew, p.dst_offs, p.n);
                if (!st.sync_host_copy) {
                    slot & s = st.slots[(st.next + i) % st.slots.size()];
                    if (s.event) {
                        ggml_backend_event_record(s.event, backend);
                    }
                    s.busy = true;
                }
                bytes += p.n;
            } else {
                ggml_backend_tensor_set_async(backend, p.dst, p.src, p.dst_offs, p.n);
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }
};

// process-wide ref-counted host-buffer registrations owned by each MoE cache context
// cudaHostRegister is process-global and not ref-counted, so concurrent contexts sharing a model share entries here
struct moe_cache_pins {
    struct entry {
        size_t size;
        size_t refs;
        void (*unpin)(void *);
    };

    struct table_t {
        std::mutex mutex;
        std::map<std::pair<ggml_backend_reg_t, void *>, entry> entries;
        size_t total_bytes = 0;
    };

    static table_t & table() {
        static table_t t;
        return t;
    }

    std::vector<std::pair<ggml_backend_reg_t, void *>> handles;
    std::unordered_set<const void *> ptrs;

    moe_cache_pins() = default;
    moe_cache_pins(const moe_cache_pins &) = delete;
    moe_cache_pins & operator=(const moe_cache_pins &) = delete;

    ~moe_cache_pins() {
        if (handles.empty()) {
            return;
        }
        table_t & t = table();
        std::lock_guard<std::mutex> lock(t.mutex);
        for (const auto & key : handles) {
            const auto it = t.entries.find(key);
            if (it != t.entries.end() && --it->second.refs == 0) {
                it->second.unpin(key.second);
                t.total_bytes -= it->second.size;
                t.entries.erase(it);
            }
        }
    }

    bool has(const ggml_tensor * t) const {
        return !ptrs.empty() && t != nullptr && ptrs.count(t->data) > 0;
    }

    bool empty() const {
        return ptrs.empty();
    }

    // with -lm auto (unless --no-host), page-lock the mmap'd data of these weights in place for faster uploads, up to half of the RAM minus 4 GiB (divided among GPUs on Windows)
    // returns the bytes newly pinned by this call
    size_t pin(const llama_model & model, ggml_backend_reg_t reg, const std::vector<const ggml_tensor *> & weights, const std::vector<llama_model::mapping> & mappings) {
        // -lm mmap and --no-host keep the weights pageable
        if (model.load_mode() != LLAMA_LOAD_MODE_AUTO || model.no_host() || mappings.empty()) {
            return 0;
        }

        auto * pin_fn   = (bool (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_register_host_buffer");
        auto * unpin_fn = (void (*)(void *))         ggml_backend_reg_get_proc_address(reg, "ggml_backend_unregister_host_buffer");
        if (pin_fn == nullptr || unpin_fn == nullptr) {
            return 0;
        }

        table_t & tab = table();
        std::lock_guard<std::mutex> lock(tab.mutex);

        // reuse ranges already pinned by another context, collect unpinned weights in the file mappings
        std::map<void *, size_t> ranges;
        size_t n_bytes = 0;
        for (const ggml_tensor * t : weights) {
            if (!t->data || ptrs.count(t->data)) {
                continue;
            }
            const auto key = std::make_pair(reg, t->data);
            const auto it  = tab.entries.find(key);
            if (it != tab.entries.end()) {
                it->second.refs++;
                handles.push_back(key);
                ptrs.insert(t->data);
                continue;
            }
            const size_t size = ggml_nbytes(t);
            if (size == 0) {
                continue;
            }
            const uintptr_t ptr = (uintptr_t) t->data;
            for (const auto & m : mappings) {
                const uintptr_t base = (uintptr_t) m.addr;
                if (ptr >= base && ptr + size <= base + m.size) {
                    if (ranges.emplace(t->data, size).second) {
                        n_bytes += size;
                    }
                    break;
                }
            }
        }
        if (ranges.empty()) {
            return 0;
        }

        // pinned pages cannot be evicted, so pin at most half of the RAM and leave 4 GiB free
        // on Windows WDDM, CUDA maps every registered range into each initialized GPU against the system-wide shared GPU memory limit (50-80% of RAM)
        size_t ram_free;
        size_t ram_total;
        ggml_backend_dev_memory(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), &ram_free, &ram_total);
        const size_t margin = 4ull*1024*1024*1024;
        size_t budget       = ram_total/2 > margin ? ram_total/2 - margin : 0;
#ifdef _WIN32
        size_t n_dev = 0;
        for (const auto & d : model.devices) {
            if (ggml_backend_dev_backend_reg(d.dev) == reg) {
                n_dev++;
            }
        }
        if (n_dev > 1) {
            budget /= n_dev;
        }
#endif
        const size_t rem_free = ram_free > margin ? ram_free - margin : 0;
        const size_t rem      = std::min(budget > tab.total_bytes ? budget - tab.total_bytes : 0, rem_free);

        // each weight is pinned exactly, because a copy that starts in a pinned range must end in it
        // a copy that starts outside, e.g. of the scales stored next to a weight, stays a pageable copy
        size_t n_pinned = 0;
        for (const auto & [ptr, size] : ranges) {
            if (size > rem - n_pinned || !pin_fn(ptr, size)) {
                break;
            }
            if (n_pinned == 0 && ranges.size() > 1) {
                LLAMA_LOG_INFO("%s: pinning %.2f MiB of mmap'd weights in place...\n", __func__, std::min(n_bytes, rem)/1024.0/1024.0);
            }
            const auto key = std::make_pair(reg, ptr);
            tab.entries.emplace(key, entry{ size, 1, unpin_fn });
            handles.push_back(key);
            ptrs.insert(ptr);
            n_pinned += size;
        }
        tab.total_bytes += n_pinned;

        // nothing is logged when nothing is pinned: registration is disabled or failed, or the first weight is over the budget
        if (n_pinned == n_bytes) {
            LLAMA_LOG_INFO("%s: pinned %.2f MiB of mmap'd weights in place, -lm mmap does not pin them\n", __func__, n_pinned/1024.0/1024.0);
        } else if (n_pinned > 0) {
            LLAMA_LOG_WARN("%s: pinned %.2f of %.2f MiB of mmap'd weights, uploads from the others are slower\n", __func__, n_pinned/1024.0/1024.0, n_bytes/1024.0/1024.0);
        }
        return n_pinned;
    }
};

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget
        size_t explicit_budget_bytes = 0; // optional TOSH_MOE_CACHE_DIE_MIB override

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // C15-C per-step delta counters (timers active only when c15c_timing is true)
        uint64_t step_hits             = 0;
        uint64_t step_misses           = 0;
        uint64_t step_cpu_misses       = 0;
        uint64_t step_miss_bytes       = 0;
        uint64_t step_large_copy_bytes = 0;
        uint64_t step_large_dio_bytes  = 0;
        uint64_t step_reload_us        = 0;
        uint64_t step_sync_us          = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<size_t> layer_n_scalar;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        size_t weight_bytes = 0; // sum of layer bytes * passes for budget allocation
        size_t budget = 0;
        int32_t n_slots = 0;
        int32_t n_zero = 0;
        int32_t max_bank_slots = -1; // -1 = unset, 0 = unsupported with n_zero_cpu
        moe_cache_lru lru;
        std::unordered_map<std::string, std::pair<double, std::vector<int32_t>>> stage_prot_ranked;
        std::unordered_map<std::string, std::vector<int32_t>> stage_prot_keys;
        const std::vector<int32_t> * cur_prot_ptr = nullptr;
        // per-group device buffer used only when elastic_per_group == true
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t phys_il = -1;               // canonical physical layer index (deduplicates looped virtual layers)
        int32_t passes = 0;                 // number of virtual passes mapping to this physical layer on its device
        int32_t pass_idx = 0;               // 0-indexed loop pass for this virtual layer
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<std::array<const ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>> scalar_scale_src;
    };

    struct binding {
        int32_t id;           // device
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // host experts -> cached experts, one binding for each device that caches them
    // layers that share their experts (e.g. loop passes) can be on different devices with a layer split
    std::unordered_map<const ggml_tensor *, std::vector<binding>> bindings;
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero_cpu  = 0; // zero slots per partially-cached group when cpu_share > 0

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;
    moe_cache_pins pins;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // opt-in lazy stage-protected eviction shielding (TOSH_MOE_CACHE_STAGE_PROT_PATH)
    bool stage_prot_enabled = false;
    bool stage_initialized  = false;
    std::string cur_stage;
    uint64_t stage_switches          = 0;
    uint64_t stage_fallback_switches = 0;
    std::vector<int32_t> empty_prot_keys;

    // opt-in C15-C timing enabled only when TOSH_C15C_TRACE is set and not disabled
    bool c15c_timing = false;

    // opt-in C15-C.3/C.4 per-group elastic buffers (TOSH_C15C_ELASTIC=1, disabled by TOSH_C15C_ELASTIC_DISABLE=1)
    bool elastic_per_group = false;
    bool no_alloc_flag     = false;

    // opt-in C15-E large-batch owner prefill hint (TOSH_C15E_OWNER_PREFILL=1, disabled by TOSH_C15E_OWNER_PREFILL_DISABLE=1)
    bool owner_prefill = false;

    // opt-in C15-E slot-cache event callback (nullptr unless TOSH_C15E_TRACE is set)
    llama_moe_cache_slot_cb_t c15e_slot_cb = nullptr;
    void * c15e_slot_cb_data = nullptr;

    size_t group_alloc_size_for(const group & g, int32_t n_slots, int32_t g_n_zero, size_t g_n_scalar) const {
        const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
        const int64_t ne2 = (int64_t) n_slots + g_n_zero + 1;
        size_t res = 0;
        for (size_t ip = 0; ip < g.ref.size(); ++ip) {
            res += GGML_PAD((size_t) ne2 * g.ref[ip]->nb[2], alignment);
            for (int64_t rows : g.scale_rows[ip]) {
                if (rows > 0) {
                    res += GGML_PAD((size_t) rows * sizeof(float) * ne2, alignment);
                }
            }
        }
        res += g_n_scalar * GGML_PAD(sizeof(float), alignment);
        return res;
    }

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)), no_alloc_flag(no_alloc) {
        {
            const char * tpath = getenv("TOSH_C15C_TRACE");
            const char * tdis  = getenv("TOSH_C15C_TRACE_DISABLE");
            c15c_timing = tpath != nullptr && tpath[0] != '\0' && (tdis == nullptr || atoi(tdis) == 0);
        }
        {
            const char * el_en  = getenv("TOSH_C15C_ELASTIC");
            const char * el_dis = getenv("TOSH_C15C_ELASTIC_DISABLE");
            const bool disabled = el_dis != nullptr && el_dis[0] != '\0' && atoi(el_dis) != 0;
            elastic_per_group   = !disabled && el_en != nullptr && el_en[0] != '\0' && atoi(el_en) != 0;
        }
        {
            const char * c15e_en  = getenv("TOSH_C15E_OWNER_PREFILL");
            const char * c15e_dis = getenv("TOSH_C15E_OWNER_PREFILL_DISABLE");
            const bool disabled   = c15e_dis != nullptr && c15e_dis[0] != '\0' && atoi(c15e_dis) != 0;
            owner_prefill         = !disabled && c15e_en != nullptr && c15e_en[0] != '\0' && atoi(c15e_en) != 0;
            if (owner_prefill) {
                LLAMA_LOG_INFO("%s: C15-E owner prefill placement enabled (TOSH_C15E_OWNER_PREFILL=1)\n", __func__);
            }
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // Deduplicate physical expert weight tensors across looped virtual layers (e.g. inkling2_loop, glm-loop)
        // and count how many virtual passes execute each physical layer on its device
        struct physical_owner {
            int32_t il;
            int32_t id;
            std::vector<ggml_tensor *> experts;
            std::vector<llama_moe_cache_scales> scales;
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
            size_t n_scalar = 0;
            size_t bytes = 0;
        };
        std::unordered_map<const ggml_tensor *, std::vector<size_t>> phys_owner_idx;
        std::vector<physical_owner> phys_layers;

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }

            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) {
                return ggml_backend_get_device(d.backend) == model.dev_layer(il);
            });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());

            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            size_t layer_bytes = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * scale = scales[ip][k];
                    if (scale != nullptr) {
                        GGML_ASSERT(scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale));
                        if (ggml_nelements(scale) > 1) {
                            GGML_ASSERT((scale->ne[0] == experts[ip]->ne[2] && scale->ne[1] == 1) ||
                                        (scale->ne[0] == experts[ip]->ne[1] && scale->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(scale)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
                layer_bytes += ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
            }

            auto & owner_idxs = phys_owner_idx[experts[0]];
            const auto it_owner = std::find_if(owner_idxs.begin(), owner_idxs.end(), [&](size_t idx) {
                const physical_owner & owner = phys_layers[idx];
                return owner.id == id && owner.experts == experts && owner.scales == scales;
            });
            if (it_owner != owner_idxs.end()) {
                const int32_t pil = phys_layers[*it_owner].il;
                layers[il].phys_il  = pil;
                layers[il].pass_idx = layers[pil].passes;
                layers[pil].passes++;
                continue;
            }

            layers[il].phys_il  = (int32_t) il;
            layers[il].passes   = 1;
            layers[il].pass_idx = 0;
            owner_idxs.push_back(phys_layers.size());
            phys_layers.push_back({ (int32_t) il, id, std::move(experts), std::move(scales), std::move(scale_rows), n_scalar, layer_bytes });
        }

        for (const physical_owner & pl : phys_layers) {
            const int32_t passes = layers[pl.il].passes;
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == pl.id && llama_moe_cache_same_layout(g.ref, pl.experts) && g.scale_rows == pl.scale_rows;
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id         = pl.id;
                it->ref        = pl.experts;
                it->scale_rows = pl.scale_rows;
            }
            it->layers.push_back(pl.il);
            it->layer_n_scalar.push_back(pl.n_scalar);
            it->n_scalar     += pl.n_scalar;
            it->host_bytes   += pl.bytes;
            it->weight_bytes += pl.bytes * (size_t) passes;
            devices[pl.id].host_bytes += pl.bytes;
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero_cpu = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size_for = [&](const group & g, int32_t n_slots, int32_t g_n_zero, size_t n_scalar) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + g_n_zero + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + g_n_zero + 1), alignment);
                    }
                }
            }
            res += n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // optional per-die MoE cache MiB override (TOSH_MOE_CACHE_DIE_MIB=m0,m1,m2,m3) for equal-budget experiments
        {
            const char * die_env = getenv("TOSH_MOE_CACHE_DIE_MIB");
            const char * die_dis = getenv("TOSH_MOE_CACHE_DIE_MIB_DISABLE");
            const bool disabled  = die_dis != nullptr && die_dis[0] != '\0' && atoi(die_dis) != 0;
            if (!disabled && die_env != nullptr && die_env[0] != '\0') {
                std::vector<size_t> parsed_mib;
                std::istringstream iss(die_env);
                std::string tok;
                bool ok = true;
                while (std::getline(iss, tok, ',')) {
                    errno = 0;
                    char * endp = nullptr;
                    const double v = std::strtod(tok.c_str(), &endp);
                    if (errno == ERANGE || endp == tok.c_str() || !std::isfinite(v) || v < 0.0) {
                        ok = false;
                        break;
                    }
                    parsed_mib.push_back((size_t) std::llround(v * 1024.0 * 1024.0));
                }
                if (ok && parsed_mib.size() == devices.size()) {
                    for (size_t id = 0; id < devices.size(); ++id) {
                        devices[id].explicit_budget_bytes = parsed_mib[id];
                    }
                    LLAMA_LOG_INFO("%s: using explicit per-die MoE cache budgets from TOSH_MOE_CACHE_DIE_MIB=%s\n", __func__, die_env);
                } else {
                    LLAMA_LOG_WARN("%s: ignoring invalid TOSH_MOE_CACHE_DIE_MIB='%s' (expected %zu comma-separated MiB values)\n",
                        __func__, die_env, devices.size());
                }
            }
        }

        // hard per-tensor allocation bound (backend max buffer size and Metal 4 GiB descriptor limit)
        auto bank_fits_max_size = [&](const group & g, int32_t n_slots, int32_t g_n_zero) -> bool {
            const int64_t ne2 = (int64_t) n_slots + g_n_zero;
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t max_bank_bytes = ggml_backend_buft_get_max_size(devices[g.id].buft);
#if defined(__APPLE__)
            // keep each Metal bank tensor under 4 GiB to avoid 32-bit descriptor wrap on discrete AMD GPUs
            constexpr size_t max_metal_bank_bytes = (1ull << 32) - (16ull << 20);
            max_bank_bytes = std::min(max_bank_bytes, max_metal_bank_bytes);
#endif
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                if (GGML_PAD((size_t) (ne2 + 1) * t->nb[2], alignment) > max_bank_bytes) {
                    return false;
                }
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0 && GGML_PAD((size_t) rows * sizeof(float) * (ne2 + 1), alignment) > max_bank_bytes) {
                        return false;
                    }
                }
            }
            return true;
        };

        // probe backend MUL_MAT_ID and max single-buffer limits so oversized banks split cleanly
        auto bank_supports_slots = [&](const group & g, int32_t n_slots, int32_t g_n_zero) -> bool {
            if (!bank_fits_max_size(g, n_slots, g_n_zero)) {
                return false;
            }
            const int64_t ne2 = (int64_t) n_slots + g_n_zero;
            ggml_init_params params = {
                /*.mem_size   =*/ (1 + 8*g.ref.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr tmp(ggml_init(params));
            if (!tmp) {
                return false;
            }
            ggml_tensor * ids = ggml_new_tensor_2d(tmp.get(), GGML_TYPE_I32, n_expert_used, 1);
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * w = ggml_new_tensor_3d(tmp.get(), t->type, t->ne[0], t->ne[1], ne2);
                const int64_t b_ne1 = (ip + 1 == g.ref.size()) ? n_expert_used : 1;
                ggml_tensor * b = ggml_new_tensor_3d(tmp.get(), GGML_TYPE_F32, t->ne[0], b_ne1, 1);
                auto make_scale = [&](int k) -> ggml_tensor * {
                    const int64_t rows = g.scale_rows[ip][k];
                    if (rows > 0) {
                        return rows == 1 ? ggml_new_tensor_1d(tmp.get(), GGML_TYPE_F32, ne2) :
                            ggml_new_tensor_2d(tmp.get(), GGML_TYPE_F32, rows, ne2);
                    }
                    const ggml_tensor * s = k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? model.w_scales.get(t) : model.w_scales.get_input(t);
                    return s != nullptr ? ggml_new_tensor_1d(tmp.get(), GGML_TYPE_F32, 1) : nullptr;
                };
                ggml_tensor * w_s = make_scale(LLAMA_MOE_CACHE_SCALE_WEIGHT);
                ggml_tensor * x_s = make_scale(LLAMA_MOE_CACHE_SCALE_INPUT);
                ggml_tensor * mm  = ggml_mul_mat_id_ext(tmp.get(), w, b, ids, w_s, x_s);
                if (!ggml_backend_supports_op(devices[g.id].backend, mm)) {
                    return false;
                }
            }
            return true;
        };

        auto max_supported_slots = [&](const group & g, int32_t hi, int32_t g_n_zero) -> int32_t {
            if (hi < n_expert_used || !bank_fits_max_size(g, n_expert_used, g_n_zero)) {
                return 0;
            }
            // if the backend rejects MUL_MAT_ID even at n_expert_used (e.g. tiny synthetic test shapes),
            // keep upstream behavior (build_lookup falls back to uncached) while still enforcing max_bank_bytes
            const bool check_op = bank_supports_slots(g, n_expert_used, g_n_zero);
            auto ok = [&](int32_t n) {
                return check_op ? bank_supports_slots(g, n, g_n_zero) : bank_fits_max_size(g, n, g_n_zero);
            };
            if (ok(hi)) {
                return hi;
            }
            int32_t lo = n_expert_used;
            while (lo < hi) {
                const int32_t mid = lo + (hi - lo + 1)/2;
                if (ok(mid)) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            return lo;
        };

        // within a device, distribute budget proportionally to weight_bytes (host_bytes * passes)
        // with water-filling so budget capped by 100% coverage or max_bank_slots flows to remaining groups
        auto assign_group_budgets = [&](std::vector<group> & gs, bool post_split) {
            for (group & g : gs) {
                g.budget = 0;
            }
            for (size_t id = 0; id < devices.size(); ++id) {
                const device & d = devices[id];
                if (d.host_bytes == 0) {
                    continue;
                }
                std::vector<size_t> active;
                std::vector<size_t> max_budgets;
                for (size_t ig = 0; ig < gs.size(); ++ig) {
                    const group & g = gs[ig];
                    if (g.id != (int32_t) id || g.weight_bytes == 0) {
                        continue;
                    }
                    const int32_t cap = (int32_t) g.layers.size()*g.ref[0]->ne[2];
                    size_t max_b = 0;
                    if (!post_split) {
                        // reserve enough headroom for 100% coverage plus up to one extra pad slot per split part
                        max_b = alloc_size_for(g, cap + (int32_t) g.layers.size(), n_zero_cpu, g.n_scalar);
                    } else if (n_zero_cpu > 0 && bank_supports_slots(g, cap, 0)) {
                        // a 100%-cached group needs no zero slots
                        max_b = alloc_size_for(g, cap, 0, g.n_scalar);
                    } else {
                        const int32_t max_slots = g.max_bank_slots >= 0 ? std::min(cap, g.max_bank_slots) : cap;
                        max_b = max_slots >= n_expert_used ? alloc_size_for(g, max_slots, n_zero_cpu, g.n_scalar) : 0;
                    }
                    if (max_b == 0) {
                        continue;
                    }
                    active.push_back(ig);
                    max_budgets.push_back(max_b);
                }
                double rem = d.explicit_budget_bytes > 0 ? (double) d.explicit_budget_bytes : (double) size * d.split / split_sum;
                while (!active.empty() && rem > 0.0) {
                    double w_sum = 0.0;
                    for (size_t ig : active) {
                        w_sum += (double) gs[ig].weight_bytes;
                    }
                    if (w_sum <= 0.0) {
                        break;
                    }
                    bool any_capped = false;
                    std::vector<size_t> next_active;
                    std::vector<size_t> next_max;
                    for (size_t i = 0; i < active.size(); ++i) {
                        const size_t ig = active[i];
                        const double share = rem * ((double) gs[ig].weight_bytes / w_sum);
                        if (share >= (double) max_budgets[i]) {
                            gs[ig].budget = max_budgets[i];
                            rem -= (double) max_budgets[i];
                            any_capped = true;
                        } else {
                            next_active.push_back(ig);
                            next_max.push_back(max_budgets[i]);
                        }
                    }
                    if (!any_capped) {
                        for (size_t ig : next_active) {
                            gs[ig].budget = (size_t) (rem * ((double) gs[ig].weight_bytes / w_sum));
                        }
                        break;
                    }
                    active = std::move(next_active);
                    max_budgets = std::move(next_max);
                }
            }
        };

        assign_group_budgets(groups, false);

        {
            std::vector<group> split_groups;
            split_groups.reserve(groups.size());
            for (group & g : groups) {
                const int32_t n_expert = g.ref[0]->ne[2];
                const int32_t cap      = (int32_t) g.layers.size()*n_expert;
                const int32_t max_bank_zero = max_supported_slots(g, cap, n_zero_cpu);
                const int32_t max_bank_full = n_zero_cpu > 0 ? max_supported_slots(g, cap, 0) : max_bank_zero;
                if (max_bank_zero == 0 && max_bank_full == 0) {
                    LLAMA_LOG_WARN("%s: MoE cache bank unsupported for %zu layers on %s, they are not cached\n",
                        __func__, g.layers.size(), ggml_backend_buft_name(devices[g.id].buft));
                    continue;
                }

                // check whether the group can cache 100% of its experts without zero slots across minimal split parts
                bool want_full_no_zero = false;
                if (n_zero_cpu > 0 && max_bank_full >= n_expert_used) {
                    const size_t n_parts_full = std::min<size_t>(g.layers.size(), (size_t) ((cap + max_bank_full - 1)/max_bank_full));
                    const size_t max_part_layers_full = (g.layers.size() + n_parts_full - 1)/n_parts_full;
                    if (max_part_layers_full * (size_t) n_expert <= (size_t) max_bank_full &&
                        alloc_size_for(g, cap + (int32_t) n_parts_full - 1, 0, g.n_scalar) <= g.budget) {
                        want_full_no_zero = true;
                    }
                }
                int32_t want_slots = 0;
                if (want_full_no_zero) {
                    want_slots = cap;
                } else if (max_bank_zero >= n_expert_used) {
                    while (want_slots < cap && alloc_size_for(g, want_slots + 1, n_zero_cpu, g.n_scalar) <= g.budget) {
                        want_slots++;
                    }
                }
                const int32_t max_bank = want_full_no_zero ? max_bank_full : max_bank_zero;
                const int32_t split_n_zero = want_full_no_zero ? 0 : n_zero_cpu;
                if (want_slots < n_expert_used || want_slots <= max_bank) {
                    g.max_bank_slots = max_bank_zero;
                    split_groups.push_back(std::move(g));
                    continue;
                }

                size_t n_parts = std::min<size_t>(g.layers.size(), (size_t) ((want_slots + max_bank - 1)/max_bank));
                while (n_parts < g.layers.size()) {
                    const size_t max_part_layers = (g.layers.size() + n_parts - 1)/n_parts;
                    if (max_part_layers * (size_t) n_expert <= (size_t) max_bank) {
                        break;
                    }
                    size_t max_part_scalar = 0;
                    size_t max_part_weight = 0;
                    for (size_t p = 0; p < n_parts; ++p) {
                        const size_t i0 = p*g.layers.size()/n_parts;
                        const size_t i1 = (p + 1)*g.layers.size()/n_parts;
                        size_t s = 0;
                        size_t w = 0;
                        for (size_t k = i0; k < i1; ++k) {
                            s += g.layer_n_scalar[k];
                            w += (size_t) layers[g.layers[k]].passes;
                        }
                        max_part_scalar = std::max(max_part_scalar, s);
                        max_part_weight = std::max(max_part_weight, w);
                    }
                    const size_t per_layer_bytes = g.host_bytes / g.layers.size();
                    const size_t part_budget = g.weight_bytes > 0 ?
                        (size_t) ((double) g.budget * (double) (max_part_weight * per_layer_bytes) / (double) g.weight_bytes) :
                        (size_t) ((double) g.budget * (double) max_part_layers / (double) g.layers.size());
                    if (alloc_size_for(g, max_bank + 1, split_n_zero, max_part_scalar) > part_budget) {
                        break;
                    }
                    n_parts++;
                }

                const size_t per_layer_bytes = g.host_bytes / g.layers.size();
                for (size_t p = 0; p < n_parts; ++p) {
                    const size_t i0 = p*g.layers.size()/n_parts;
                    const size_t i1 = (p + 1)*g.layers.size()/n_parts;
                    group sub;
                    sub.id             = g.id;
                    sub.ref            = g.ref;
                    sub.scale_rows     = g.scale_rows;
                    sub.max_bank_slots = max_bank_zero;
                    for (size_t k = i0; k < i1; ++k) {
                        const int32_t lil = g.layers[k];
                        sub.layers.push_back(lil);
                        sub.layer_n_scalar.push_back(g.layer_n_scalar[k]);
                        sub.n_scalar     += g.layer_n_scalar[k];
                        sub.host_bytes   += per_layer_bytes;
                        sub.weight_bytes += per_layer_bytes * (size_t) layers[lil].passes;
                    }
                    split_groups.push_back(std::move(sub));
                }
            }
            groups = std::move(split_groups);
        }

        assign_group_budgets(groups, true);

        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        std::vector<size_t> g_n_tensors(groups.size(), 0);
        size_t n_tensors_host = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const int32_t n_expert = g.ref[0]->ne[2];
            const int32_t cap      = (int32_t) g.layers.size()*n_expert;
            if (n_zero_cpu > 0 && bank_supports_slots(g, cap, 0) && alloc_size_for(g, cap, 0, g.n_scalar) <= g.budget) {
                // every expert of this group fits in VRAM, so CPU miss fallback is never needed
                g.n_zero  = 0;
                g.n_slots = cap;
            } else {
                g.n_zero = n_zero_cpu;
                const int32_t max_slots = g.max_bank_slots >= 0 ? std::min(cap, g.max_bank_slots) : cap;
                while (g.n_slots < max_slots && alloc_size_for(g, g.n_slots + 1, g.n_zero, g.n_scalar) <= g.budget) {
                    g.n_slots++;
                }
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
            for (int32_t il : g.layers) {
                g.lru.layer_passes[il] = std::max<int32_t>(1, layers[il].passes);
            }
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            g_n_tensors[ig]  = (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors[g.id] += g_n_tensors[ig];
            n_tensors_host  += g.layers.size()*(g.n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        if (elastic_per_group) {
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (g_n_tensors[ig] > 0) {
                    groups[ig].ctx = init_ctx(g_n_tensors[ig]);
                }
            }
        } else {
            for (size_t id = 0; id < devices.size(); ++id) {
                if (n_tensors[id] > 0) {
                    devices[id].ctx = init_ctx(n_tensors[id]);
                }
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = elastic_per_group ? g.ctx.get() : devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + g.n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + g.n_zero + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                l.scalar_scale_src.assign(l.experts.size(), { nullptr, nullptr });
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + g.n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                                l.scalar_scale_src[ip][k] = scale;
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + g.n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + g.n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    set_binding(l.experts[ip], { g.id, il, (int32_t) ip, cached, bound });
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (g.n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            const size_t gsz = alloc_size_for(g, g.n_slots, g.n_zero, g.n_scalar);
            g.buf_size = gsz;
            devices[g.id].buf_size += gsz;
        }

        // Alias virtual loop layers to their canonical physical layer's slot maps
        // (also with no_alloc, so --fit measures looped layers as cached)
        for (size_t il = 0; il < layers.size(); ++il) {
            const int32_t pil = layers[il].phys_il;
            if (pil >= 0 && pil != (int32_t) il && layers[pil].ig >= 0) {
                layers[il].ig           = layers[pil].ig;
                layers[il].slot_map     = layers[pil].slot_map;
                layers[il].slot_map_cpu = layers[pil].slot_map_cpu;
                layers[il].cpu_map      = layers[pil].cpu_map;
            }
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        if (elastic_per_group) {
            for (device & d : devices) {
                d.buf_size = 0;
            }
            for (group & g : groups) {
                if (!g.ctx) {
                    continue;
                }
                g.buf = llama_memory_bufs::alloc_buf(g.ctx.get(), devices[g.id].buft, no_alloc, "MoE cache");
                if (!no_alloc) {
                    ggml_backend_buffer_clear(g.buf.get(), 0);
                    g.buf_size = ggml_backend_buffer_get_size(g.buf.get());
                }
                ggml_backend_buffer_set_usage(g.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                devices[g.id].buf_size += g.buf_size;
            }
            LLAMA_LOG_INFO("%s: C15-C elastic per-group MoE cache buffers enabled (%zu groups across %zu devices)\n",
                __func__, groups.size(), devices.size());
        } else {
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
                if (!no_alloc) {
                    ggml_backend_buffer_clear(d.buf.get(), 0);
                    d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
                }
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    int32_t max_passes = 1;
                    for (int32_t il : g.layers) {
                        max_passes = std::max(max_passes, layers[il].passes);
                    }
                    if (max_passes > 1) {
                        LLAMA_LOG_INFO("%s: %2zu layers (%dx), %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                            g.layers.size(), max_passes, ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                            (double) g.n_slots/(g.layers.size()*n_expert_used));
                    } else {
                        LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                            g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                            (double) g.n_slots/(g.layers.size()*n_expert_used));
                    }
                }
            }
        }

        if (!no_alloc) {
            const auto mappings = model.get_mappings();

            // pin the mmap'd host experts that fit in the pin budget so their uploads use fast DMA
            std::map<ggml_backend_reg_t, std::vector<const ggml_tensor *>> reg_experts;
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(devices[g.id].backend));
                auto & experts = reg_experts[reg];
                for (int32_t il : g.layers) {
                    experts.insert(experts.end(), layers[il].experts.begin(), layers[il].experts.end());
                }
            }
            const size_t mem_before = llama_moe_cache_mem_available();
            size_t newly_pinned = 0;
            for (const auto & [reg, experts] : reg_experts) {
                newly_pinned += pins.pin(model, reg, experts, mappings);
            }

            // when the unpinned mmap'd experts do not fit in the remaining page cache, read them with direct I/O
            // close to the limit the page cache still serves most of the misses after the first batches, so mmap stays faster in decode
            // LLAMA_MOE_CACHE_DIRECT_IO=0/1 turns it off/on
            size_t mapped = 0;
            std::unordered_set<const ggml_tensor *> seen_mapped;
            for (const layer & l : layers) {
                for (const ggml_tensor * t : l.experts) {
                    if (pins.has(t) || !seen_mapped.insert(t).second) {
                        continue;
                    }
                    const uint8_t * data = (const uint8_t *) t->data;
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + ggml_nbytes(t) <= (const uint8_t *) m.addr + m.size) {
                            mapped += ggml_nbytes(t);
                            break;
                        }
                    }
                }
            }
            if (mapped > 0) {
                const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
                const size_t mem_after     = llama_moe_cache_mem_available();
                size_t mem_avail = mem_after;
                if (mem_after > 0) {
                    // on Windows WDDM, cudaHostRegister defers locking pages until first GPU use
                    const size_t dropped  = mem_before > mem_after ? mem_before - mem_after : 0;
                    const size_t deferred = newly_pinned > dropped ? newly_pinned - dropped : 0;
                    mem_avail = mem_after > deferred ? mem_after - deferred : 0;
                }
#if defined(__APPLE__)
                // XNU compresses and swaps once UBC nears available RAM, so enable direct I/O as soon as mapped experts exceed available RAM
                const double dio_ratio = 1.0;
#else
                const double dio_ratio = 1.2;
#endif
                bool direct_io = mem_after > 0 && (double) mapped > dio_ratio*(double) mem_avail;
                if (env_direct_io != nullptr && *env_direct_io != '\0') {
                    direct_io = atoi(env_direct_io) != 0;
                }
                LLAMA_LOG_INFO("%s: %.2f GiB of %smmap'd host experts, %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                    mapped/1024.0/1024.0/1024.0, pins.empty() ? "" : "unpinned ", mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                    env_direct_io != nullptr && *env_direct_io != '\0' ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
                if (direct_io) {
                    std::vector<ggml_backend_t> cache_backends;
                    for (const device & d : devices) {
                        if (d.host_bytes > 0) {
                            cache_backends.push_back(d.backend);
                        }
                    }
                    reader = std::make_unique<moe_cache_reader>(model, cache_backends);
                    if (reader->stages.empty()) {
                        reader.reset();
                    }
                }
            }

            load_stage_prot_from_env();
        }
    }

    void load_stage_prot_from_env() {
        const char * env_path    = getenv("TOSH_MOE_CACHE_STAGE_PROT_PATH");
        const char * env_disable = getenv("TOSH_MOE_CACHE_STAGE_PROT_DISABLE");
        const bool disabled = env_disable != nullptr && *env_disable != '\0' && atoi(env_disable) != 0;
        if (disabled) {
            if (env_path != nullptr && *env_path != '\0') {
                LLAMA_LOG_INFO("llama_moe_cache: stage_prot disabled via TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1\n");
            }
            return;
        }
        if (env_path == nullptr || *env_path == '\0') {
            return;
        }
        std::ifstream f(env_path);
        if (!f.is_open()) {
            LLAMA_LOG_WARN("llama_moe_cache: failed to open TOSH_MOE_CACHE_STAGE_PROT_PATH='%s', stage_prot inactive\n", env_path);
            return;
        }

        struct raw_entry {
            int32_t phys_il;
            int32_t expert;
            double  score;
        };
        struct raw_stage {
            double rho = 0.0;
            std::vector<raw_entry> entries;
        };
        auto parse_i32 = [](const std::string & s, int32_t & out) -> bool {
            if (s.empty()) {
                return false;
            }
            errno = 0;
            char * endp = nullptr;
            const long v = std::strtol(s.c_str(), &endp, 10);
            if (errno != 0 || endp == s.c_str() || *endp != '\0' || v < 0 || v > std::numeric_limits<int32_t>::max()) {
                return false;
            }
            out = (int32_t) v;
            return true;
        };
        auto parse_finite_double = [](const std::string & s, double & out) -> bool {
            if (s.empty()) {
                return false;
            }
            errno = 0;
            char * endp = nullptr;
            const double v = std::strtod(s.c_str(), &endp);
            if (errno == ERANGE || endp == s.c_str() || *endp != '\0' || !std::isfinite(v)) {
                return false;
            }
            out = v;
            return true;
        };

        std::unordered_map<std::string, raw_stage> parsed;
        std::string cur_name;
        std::string line;
        int64_t implicit_rank = 1000000000LL;
        while (std::getline(f, line)) {
            const size_t hash = line.find('#');
            if (hash != std::string::npos) {
                line.resize(hash);
            }
            std::istringstream iss(line);
            std::string tok;
            if (!(iss >> tok)) {
                continue;
            }
            if (tok == "MOECACHE_STAGE_PROT_V1") {
                continue;
            }
            if (tok == "STAGE") {
                std::string sname;
                std::string rho_tok;
                std::string extra;
                double rho = 0.0;
                if (!(iss >> sname >> rho_tok) || (iss >> extra) || !parse_finite_double(rho_tok, rho)) {
                    cur_name.clear();
                    continue;
                }
                cur_name = std::move(sname);
                parsed[cur_name].rho = std::clamp(rho, 0.0, 1.0);
                implicit_rank = 1000000000LL;
                continue;
            }
            if (cur_name.empty()) {
                continue;
            }
            int32_t pil_i = -1;
            if (!parse_i32(tok, pil_i)) {
                continue;
            }
            std::string exp_tok;
            int32_t exp_id = -1;
            if (!(iss >> exp_tok) || !parse_i32(exp_tok, exp_id)) {
                continue;
            }
            double score = (double) (implicit_rank--);
            std::string score_tok;
            if (iss >> score_tok) {
                std::string extra;
                double s_in = 0.0;
                if ((iss >> extra) || !parse_finite_double(score_tok, s_in)) {
                    continue;
                }
                score = s_in;
            }
            parsed[cur_name].entries.push_back({ pil_i, exp_id, score });
        }
        if (parsed.empty()) {
            LLAMA_LOG_WARN("llama_moe_cache: no stages parsed from '%s', stage_prot inactive\n", env_path);
            return;
        }

        std::map<std::string, size_t> stage_total_slots;
        for (group & g : groups) {
            if (g.n_slots <= 0) {
                continue;
            }
            std::unordered_set<int32_t> glayers(g.layers.begin(), g.layers.end());
            for (const auto & [sname, spec] : parsed) {
                std::vector<raw_entry> filt;
                filt.reserve(spec.entries.size());
                for (const raw_entry & e : spec.entries) {
                    if (glayers.count(e.phys_il) && e.expert >= 0 && e.expert < g.lru.n_expert) {
                        filt.push_back(e);
                    }
                }
                std::sort(filt.begin(), filt.end(), [](const raw_entry & a, const raw_entry & b) {
                    if (a.score != b.score) {
                        return a.score > b.score;
                    }
                    if (a.phys_il != b.phys_il) {
                        return a.phys_il < b.phys_il;
                    }
                    return a.expert < b.expert;
                });
                std::vector<int32_t> ranked;
                ranked.reserve(filt.size());
                std::unordered_set<int32_t> seen_keys;
                for (const raw_entry & e : filt) {
                    const int32_t k = g.lru.make_key(e.phys_il, e.expert);
                    if (seen_keys.insert(k).second) {
                        ranked.push_back(k);
                    }
                }
                g.stage_prot_ranked[sname] = { spec.rho, std::move(ranked) };
            }
            rebuild_group_stage_prot(g);
            for (const auto & [sname, keys] : g.stage_prot_keys) {
                stage_total_slots[sname] += keys.size();
            }
        }

        stage_prot_enabled = true;
        std::ostringstream summary;
        bool first = true;
        for (const auto & [sname, cnt] : stage_total_slots) {
            if (!first) {
                summary << ", ";
            }
            first = false;
            summary << sname << "=" << cnt;
        }
        LLAMA_LOG_INFO("llama_moe_cache: stage_prot enabled from '%s' (%zu stages across %zu groups; protected slots: %s)\n",
            env_path, parsed.size(), groups.size(), summary.str().c_str());
        set_stage("");
    }

    static void rebuild_group_stage_prot(group & g) {
        g.cur_prot_ptr = nullptr;
        g.stage_prot_keys.clear();
        if (g.n_slots <= 0) {
            return;
        }
        for (const auto & [sname, spec] : g.stage_prot_ranked) {
            const double rho = spec.first;
            const auto & ranked = spec.second;
            const int32_t k_target = std::clamp((int32_t) std::llround(rho * (double) g.n_slots), 0, g.n_slots);
            const size_t n_take = std::min<size_t>((size_t) k_target, ranked.size());
            g.stage_prot_keys[sname].assign(ranked.begin(), ranked.begin() + n_take);
        }
    }

    void set_stage(const char * stage, bool force_reapply = false) {
        if (!stage_prot_enabled) {
            return;
        }
        const std::string st = stage != nullptr ? stage : "";
        if (!force_reapply && stage_initialized && st == cur_stage) {
            return;
        }
        cur_stage = st;
        stage_initialized = true;
        bool any_changed = false;
        bool used_fallback = false;
        for (group & g : groups) {
            if (g.n_slots <= 0) {
                continue;
            }
            const std::vector<int32_t> * target = &empty_prot_keys;
            auto it = !st.empty() ? g.stage_prot_keys.find(st) : g.stage_prot_keys.end();
            if (it != g.stage_prot_keys.end()) {
                target = &it->second;
            } else {
                used_fallback = true;
                auto it_def = g.stage_prot_keys.find("__default__");
                if (it_def != g.stage_prot_keys.end()) {
                    target = &it_def->second;
                }
            }
            if (force_reapply || target != g.cur_prot_ptr) {
                g.lru.set_protected_keys(*target);
                g.cur_prot_ptr = target;
                any_changed = true;
            }
        }
        if (any_changed && !force_reapply) {
            stage_switches++;
            if (used_fallback) {
                stage_fallback_switches++;
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    void set_binding(const ggml_tensor * w, const binding & b) {
        std::vector<binding> & bs = bindings[w];
        const auto it = std::find_if(bs.begin(), bs.end(), [&](const binding & o) { return o.id == b.id; });
        if (it != bs.end()) {
            *it = b;
        } else {
            bs.push_back(b);
        }
    }

    const binding * find_binding_dev(const ggml_tensor * w, int32_t id) const {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const auto ib = std::find_if(it->second.begin(), it->second.end(), [&](const binding & b) { return b.id == id; });
        return ib != it->second.end() ? &*ib : nullptr;
    }

    // the binding of w on the device of layer il
    const binding * find_binding(const ggml_tensor * w, int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return find_binding_dev(w, groups[layers[il].ig].id);
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? pb->cached : nullptr;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
        const binding * pb = find_binding(w, il);
        return pb != nullptr ? pb->scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return d.backend == backend; });
        if (it_dev == devices.end()) {
            return 0;
        }
        const binding * pb = find_binding_dev(w, (int32_t) (it_dev - devices.begin()));
        if (pb == nullptr) {
            return 0;
        }
        const binding & b = *pb;
        const group & g = groups[layers[b.il].ig];

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t pil = layers[b.il].phys_il >= 0 ? layers[b.il].phys_il : b.il;
        const int32_t * slots = g.lru.slot_map[pil];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);
        devices[g.id].step_large_copy_bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int64_t t_total0 = c15e_slot_cb != nullptr ? ggml_time_us() : 0;
        const int32_t il      = it->second.first;
        const int32_t pil     = layers[il].phys_il >= 0 ? layers[il].phys_il : il;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        const bool want_timing = c15c_timing || c15e_slot_cb != nullptr;
        const int64_t t_sync0 = want_timing ? ggml_time_us() : 0;
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
        const uint64_t sync_us = want_timing ? (uint64_t) std::max<int64_t>(0, ggml_time_us() - t_sync0) : 0;
        if (c15c_timing) {
            devices[g.id].step_sync_us += sync_us;
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(pil, ids.data(), ids.size(), n_tokens, n_used, g.n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        const int64_t t_rel0 = want_timing ? ggml_time_us() : 0;
        size_t bytes = 0;
        uint64_t dio_bytes = 0;
        uint64_t mmap_bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            const bool use_reader    = reader && !pins.has(w);
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + fills[i].expert*expert_size;
                if (use_reader) {
                    uploads.push_back({ bank, fills[i].slot*expert_size, src, n*expert_size });
                    dio_bytes += n*expert_size;
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    mmap_bytes += n*expert_size;
                }
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                        mmap_bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
        }
        const uint64_t reload_us = want_timing ? (uint64_t) std::max<int64_t>(0, ggml_time_us() - t_rel0) : 0;
        if (c15c_timing) {
            devices[g.id].step_reload_us += reload_us;
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;

        devices[g.id].step_hits       += n_hit;
        devices[g.id].step_misses     += fills.size() + cpu.size();
        devices[g.id].step_cpu_misses += cpu.size();
        devices[g.id].step_miss_bytes += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        if (c15e_slot_cb != nullptr) {
            int32_t virt_il = il;
            if (const char * dash = std::strrchr(lookup->name, '-')) {
                char * endp = nullptr;
                const long v = std::strtol(dash + 1, &endp, 10);
                if (endp != dash + 1 && *endp == '\0' && v >= 0 && v < (long) layers.size()) {
                    virt_il = (int32_t) v;
                }
            }
            llama_moe_cache_slot_event ev;
            ev.virt_il       = virt_il;
            ev.phys_il       = pil;
            ev.pass_idx      = (virt_il >= 0 && virt_il < (int32_t) layers.size()) ? layers[virt_il].pass_idx : 0;
            ev.owner_dev_id  = g.id;
            ev.exec_dev_id   = g.id;
            ev.group_id      = l.ig;
            ev.group_n_slots = g.n_slots;
            ev.n_tokens      = (int32_t) n_tokens;
            ev.n_unique_ids  = (int32_t) g.lru.uniq.size();
            ev.local_hits    = (int32_t) n_hit;
            ev.cold_misses   = (int32_t) (fills.size() + cpu.size());
            ev.cpu_misses    = (int32_t) cpu.size();
            ev.upload_bytes  = bytes;
            ev.dio_bytes     = dio_bytes;
            ev.mmap_bytes    = mmap_bytes;
            ev.ids_sync_us   = sync_us;
            ev.reload_us     = reload_us;
            ev.total_us      = (uint64_t) std::max<int64_t>(0, ggml_time_us() - t_total0);
            ev.uniq_ids      = g.lru.uniq.data();
            ev.n_uniq_ids    = g.lru.uniq.size();
            c15e_slot_cb(ev, c15e_slot_cb_data);
        }

        return true;
    }

    bool resize_budgets(const std::vector<size_t> & per_die_bytes, bool preserve_hot, llama_moe_cache::resize_stats * out, uint64_t min_free_vram_bytes = 0) {
        if (!elastic_per_group || no_alloc_flag || per_die_bytes.size() != devices.size()) {
            return false;
        }
        if (const char * dis = getenv("TOSH_C15C_ELASTIC_DISABLE"); dis != nullptr && dis[0] != '\0' && atoi(dis) != 0) {
            return false;
        }
        if (const char * inj = getenv("TOSH_C15C_INJECT_FAIL"); inj != nullptr && strcmp(inj, "moe_alloc") == 0) {
            LLAMA_LOG_WARN("%s: injected failure (TOSH_C15C_INJECT_FAIL=moe_alloc)\n", __func__);
            return false;
        }

        // Drain all GPU queues before touching any bank buffer
        for (device & d : devices) {
            ggml_backend_synchronize(d.backend);
        }

        llama_moe_cache::resize_stats st;
        for (const device & d : devices) {
            st.old_bytes += d.buf_size;
        }

        // Water-fill target group budgets and target slot counts per device
        std::vector<int32_t> target_slots(groups.size(), 0);
        std::vector<size_t>  target_budgets(groups.size(), 0);
        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            std::vector<size_t> active;
            std::vector<size_t> max_budgets;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (g.id != (int32_t) id || g.n_slots <= 0 || g.weight_bytes == 0) {
                    continue;
                }
                const int32_t cap = (int32_t) g.layers.size() * g.ref[0]->ne[2];
                const int32_t max_s = g.max_bank_slots >= 0 ? std::min(cap, g.max_bank_slots) : cap;
                const size_t max_b = max_s >= n_expert_used ? group_alloc_size_for(g, max_s, g.n_zero, g.n_scalar) : 0;
                if (max_b == 0) {
                    continue;
                }
                active.push_back(ig);
                max_budgets.push_back(max_b);
            }
            double rem = (double) per_die_bytes[id];
            while (!active.empty() && rem > 0.0) {
                double w_sum = 0.0;
                for (size_t ig : active) {
                    w_sum += (double) groups[ig].weight_bytes;
                }
                if (w_sum <= 0.0) {
                    break;
                }
                bool any_capped = false;
                std::vector<size_t> next_active;
                std::vector<size_t> next_max;
                for (size_t i = 0; i < active.size(); ++i) {
                    const size_t ig = active[i];
                    const double share = rem * ((double) groups[ig].weight_bytes / w_sum);
                    if (share >= (double) max_budgets[i]) {
                        target_budgets[ig] = max_budgets[i];
                        rem -= (double) max_budgets[i];
                        any_capped = true;
                    } else {
                        next_active.push_back(ig);
                        next_max.push_back(max_budgets[i]);
                    }
                }
                if (!any_capped) {
                    for (size_t ig : next_active) {
                        target_budgets[ig] = (size_t) (rem * ((double) groups[ig].weight_bytes / w_sum));
                    }
                    break;
                }
                active = std::move(next_active);
                max_budgets = std::move(next_max);
            }
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (g.id != (int32_t) id || g.n_slots <= 0) {
                    continue;
                }
                const int32_t cap = (int32_t) g.layers.size() * g.ref[0]->ne[2];
                const int32_t max_s = g.max_bank_slots >= 0 ? std::min(cap, g.max_bank_slots) : cap;
                int32_t ns = n_expert_used;
                while (ns < max_s && group_alloc_size_for(g, ns + 1, g.n_zero, g.n_scalar) <= target_budgets[ig]) {
                    ns++;
                }
                target_slots[ig] = ns;
            }
        }

        // Per-group rebuilt binding updates collected by worker threads and committed on main thread
        struct rebuilt_group_bind {
            size_t ig;
            std::vector<std::pair<const ggml_tensor *, binding>> binds;
        };
        std::vector<std::vector<rebuilt_group_bind>> die_binds(devices.size());
        std::vector<llama_moe_cache::resize_stats> die_stats(devices.size());
        std::vector<bool> die_ok(devices.size(), true);

        std::vector<int32_t> orig_slots(groups.size(), 0);
        std::vector<size_t>  orig_budgets(groups.size(), 0);
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            orig_slots[ig]   = groups[ig].n_slots;
            orig_budgets[ig] = groups[ig].budget;
        }
        const char * inj_env = getenv("TOSH_C15C_INJECT_FAIL");
        const bool inject_mid = (inj_env != nullptr && strcmp(inj_env, "moe_alloc_mid") == 0);

        auto build_group_storage = [&](size_t ig, int32_t new_slots,
                ggml_context_ptr & out_ctx, ggml_backend_buffer_ptr & out_buf,
                std::vector<ggml_tensor *> & out_banks,
                std::vector<llama_moe_cache_scales> & out_scale_banks,
                std::vector<std::pair<const ggml_tensor *, binding>> & out_binds,
                std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> & out_scalars,
                bool allow_inject = true) -> bool {
            if (allow_inject && inject_mid && groups[ig].id == 0) {
                LLAMA_LOG_WARN("%s: injected mid-resize failure (TOSH_C15C_INJECT_FAIL=moe_alloc_mid, group=%zu)\n", __func__, ig);
                return false;
            }
            const group & g = groups[ig];
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            const size_t n_t = (g.ref.size() + n_scales) * (1 + g.layers.size()) + g.n_scalar;
            ggml_init_params params = {
                /*.mem_size   =*/ n_t * ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            out_ctx.reset(ggml_init(params));
            if (!out_ctx) {
                return false;
            }
            ggml_context * ctx = out_ctx.get();
            out_banks.clear();
            out_scale_banks.clear();
            out_binds.clear();
            out_scalars.clear();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], new_slots + g.n_zero + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                out_banks.push_back(bank);
                llama_moe_cache_scales sb = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        sb[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], new_slots + g.n_zero + 1);
                        ggml_format_name(sb[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                out_scale_banks.push_back(sb);
            }
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = out_banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], new_slots + g.n_zero, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = {};
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale_bank = out_scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            const ggml_tensor * src_s = l.scalar_scale_src[ip][k];
                            if (src_s != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", src_s->name);
                                out_scalars.emplace_back(bound[k], src_s);
                            }
                            continue;
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, new_slots + g.n_zero, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, new_slots + g.n_zero, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s.s%d", l.experts[ip]->name, k);
                    }
                    out_binds.emplace_back(l.experts[ip], binding{ g.id, il, (int32_t) ip, cached, bound });
                }
            }
            try {
                out_buf = llama_memory_bufs::alloc_buf(ctx, devices[g.id].buft, false, "MoE cache");
            } catch (const std::exception & err) {
                LLAMA_LOG_ERROR("%s: alloc_buf failed for group %zu (%d slots): %s\n", __func__, ig, new_slots, err.what());
                return false;
            }
            ggml_backend_buffer_clear(out_buf.get(), 0);
            ggml_backend_buffer_set_usage(out_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            for (const auto & sb : out_scale_banks) {
                if (ggml_tensor * ib = sb[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                    const std::vector<float> ones(ggml_nelements(ib), 1.0f);
                    ggml_backend_tensor_set(ib, ones.data(), 0, ggml_nbytes(ib));
                }
            }
            for (const auto & [dst, src] : out_scalars) {
                float v = 0.0f;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }
            return true;
        };

        auto restore_survivor_scales = [&](size_t ig, const std::vector<llama_moe_cache_scales> & sbanks,
                const std::vector<moe_cache_lru::survivor> & surv) {
            const group & g = groups[ig];
            ggml_backend_t backend = devices[g.id].backend;
            for (size_t i = 0; i < surv.size(); ++i) {
                const int32_t il = g.lru.key_layer(surv[i].key);
                const int32_t e  = g.lru.key_expert(surv[i].key);
                const layer & l  = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * sb = sbanks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t ssz = (size_t) rows * sizeof(float);
                            ggml_backend_tensor_set_async(backend, sb, l.scales[ip][k].data() + (size_t) e * (size_t) rows, i * ssz, ssz);
                        }
                    }
                }
            }
        };

        auto recover_dropped_groups = [&](size_t id, const std::vector<size_t> & changed) {
            for (size_t ig : changed) {
                group & g = groups[ig];
                if (g.buf != nullptr) {
                    continue;
                }
                ggml_context_ptr rctx;
                ggml_backend_buffer_ptr rbuf;
                std::vector<ggml_tensor *> rbanks;
                std::vector<llama_moe_cache_scales> rsbanks;
                std::vector<std::pair<const ggml_tensor *, binding>> rbinds;
                std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> rscalars;
                if (build_group_storage(ig, orig_slots[ig], rctx, rbuf, rbanks, rsbanks, rbinds, rscalars, /*allow_inject=*/ false)) {
                    g.ctx         = std::move(rctx);
                    g.buf         = std::move(rbuf);
                    g.buf_size    = ggml_backend_buffer_get_size(g.buf.get());
                    g.banks       = std::move(rbanks);
                    g.scale_banks = std::move(rsbanks);
                    g.n_slots     = orig_slots[ig];
                    g.budget      = orig_budgets[ig];
                    g.lru.resize_from_survivors(g.n_slots, {});
                    die_binds[id].push_back({ ig, std::move(rbinds) });
                } else {
                    LLAMA_LOG_ERROR("%s: critical MoE group %zu recovery alloc failed on die %zu\n", __func__, ig, id);
                }
            }
            ggml_backend_synchronize(devices[id].backend);
        };

        auto resize_die_worker = [&](size_t id) {
            device & d = devices[id];
            auto & dst_st = die_stats[id];
            std::vector<size_t> changed;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id == (int32_t) id && groups[ig].n_slots > 0 && target_slots[ig] != groups[ig].n_slots) {
                    changed.push_back(ig);
                }
            }
            if (changed.empty()) {
                return;
            }

            if (!preserve_hot) {
                // Cold-drop: free all changed groups on this die first, then allocate new sizes
                size_t vf0 = 0, vt0 = 0;
                ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &vf0, &vt0);
                size_t freed_tot = 0;
                for (size_t ig : changed) {
                    dst_st.evicted_slots += (uint64_t) groups[ig].lru.n_filled;
                    freed_tot += groups[ig].buf_size;
                    groups[ig].buf.reset();
                    groups[ig].ctx.reset();
                    groups[ig].buf_size = 0;
                    groups[ig].banks.clear();
                    groups[ig].scale_banks.clear();
                }
                if (freed_tot > 0 && min_free_vram_bytes > 0) {
                    for (int w = 0; w < 10; ++w) {
                        size_t cf = 0, ct = 0;
                        ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &cf, &ct);
                        if (cf >= vf0 + freed_tot / 2) {
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                }
                for (size_t ig : changed) {
                    ggml_context_ptr nctx;
                    ggml_backend_buffer_ptr nbuf;
                    std::vector<ggml_tensor *> nbanks;
                    std::vector<llama_moe_cache_scales> nsbanks;
                    std::vector<std::pair<const ggml_tensor *, binding>> nbinds;
                    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> nscalars;
                    if (!build_group_storage(ig, target_slots[ig], nctx, nbuf, nbanks, nsbanks, nbinds, nscalars)) {
                        die_ok[id] = false;
                        recover_dropped_groups(id, changed);
                        return;
                    }
                    group & g = groups[ig];
                    g.ctx         = std::move(nctx);
                    g.buf         = std::move(nbuf);
                    g.buf_size    = ggml_backend_buffer_get_size(g.buf.get());
                    g.banks       = std::move(nbanks);
                    g.scale_banks = std::move(nsbanks);
                    g.n_slots     = target_slots[ig];
                    g.budget      = target_budgets[ig];
                    g.lru.resize_from_survivors(g.n_slots, {});
                    die_binds[id].push_back({ ig, std::move(nbinds) });
                }
                ggml_backend_synchronize(d.backend);
                return;
            }

            // Hot-preserving resize:
            // Collect survivors per changed group, decide minimal host-bounced subset (typically 1 group/die)
            // so all remaining groups on this die compact purely in HBM2 at full D2D bandwidth!
            std::unordered_map<size_t, std::vector<moe_cache_lru::survivor>> surv_by_g;
            size_t max_new_buf = 0;
            for (size_t ig : changed) {
                const int32_t keep = std::min(groups[ig].lru.n_filled, target_slots[ig]);
                surv_by_g[ig] = groups[ig].lru.collect_survivors(keep);
                dst_st.evicted_slots += (uint64_t) std::max<int32_t>(0, groups[ig].lru.n_filled - (int32_t) surv_by_g[ig].size());
                dst_st.kept_slots    += (uint64_t) surv_by_g[ig].size();
                max_new_buf = std::max(max_new_buf, group_alloc_size_for(groups[ig], target_slots[ig], groups[ig].n_zero, groups[ig].n_scalar));
            }

            size_t vram_free = 0, vram_total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &vram_free, &vram_total);
            // With MTLPurgeableStateEmpty + sync flush on Metal buffer free, freed groups reclaim immediately;
            // keep a 512 MiB buffer on top of caller min_free_vram_bytes plus live per-group Step-2 guard.
            const size_t driver_orphan_pad = (min_free_vram_bytes > 0 && vram_total > (16ull << 30)) ? (512ull << 20) : 0;
            const size_t safe_margin = std::max<size_t>(512ull * 1024 * 1024, (size_t) min_free_vram_bytes + driver_orphan_pad);

            // Choose minimal victim group(s):
            // 1) If 0 victims suffice for pure HBM2 D2D compaction, drop 0 groups.
            // 2) Otherwise pick the SMALLEST single qualifying group (minimizing evicted hot experts).
            // 3) Only if no single group unlocks enough headroom, fall back to largest-first multi-group eviction.
            auto fits_d2d = [&](const std::unordered_set<size_t> & dropped, size_t extra_freed) -> bool {
                size_t rem_max_new = 0;
                size_t rem_pos_growth = 0;
                for (size_t jg : changed) {
                    if (dropped.count(jg) == 0) {
                        const size_t nsz = group_alloc_size_for(groups[jg], target_slots[jg], groups[jg].n_zero, groups[jg].n_scalar);
                        rem_max_new = std::max(rem_max_new, nsz);
                        if (nsz > groups[jg].buf_size) {
                            rem_pos_growth += (nsz - groups[jg].buf_size);
                        }
                    }
                }
                return (vram_free + extra_freed) >= (rem_pos_growth + rem_max_new + safe_margin);
            };

            std::unordered_set<size_t> bounce_set;
            if (!fits_d2d(bounce_set, 0)) {
                std::vector<size_t> by_old_asc = changed;
                std::sort(by_old_asc.begin(), by_old_asc.end(), [&](size_t a, size_t b) {
                    return groups[a].buf_size < groups[b].buf_size;
                });
                bool found_single = false;
                for (size_t ig : by_old_asc) {
                    std::unordered_set<size_t> cand = { ig };
                    if (fits_d2d(cand, groups[ig].buf_size)) {
                        bounce_set.insert(ig);
                        found_single = true;
                        break;
                    }
                }
                if (!found_single) {
                    size_t freed_acc = 0;
                    for (auto it = by_old_asc.rbegin(); it != by_old_asc.rend(); ++it) {
                        if (fits_d2d(bounce_set, freed_acc)) {
                            break;
                        }
                        bounce_set.insert(*it);
                        freed_acc += groups[*it].buf_size;
                    }
                }
            }

            // Step 1: Free the minimal chosen victim group(s) (typically 1/die) to unlock VRAM for
            // pure HBM2 D2D compaction of all remaining groups (~67% of hot experts preserved in ~170 ms!).
            // By default, victim groups are cold-dropped (0 ms PCIe) rather than D2H+H2D bounced
            // (which costs 21-25 s at ~0.6 GiB/s over shared Vega20 MPX PCIe); set
            // TOSH_C15C_ELASTIC_BOUNCE_PCIE=1 to force full PCIe D2H+H2D preservation.
            const char * bounce_env = getenv("TOSH_C15C_ELASTIC_BOUNCE_PCIE");
            const bool do_pcie_bounce = (bounce_env != nullptr && bounce_env[0] != '\0' && atoi(bounce_env) != 0);
            struct bounced_payload {
                size_t ig;
                bool preserved = false;
                std::vector<std::vector<uint8_t>> host_banks; // [ip] contiguous [k_keep * nb2]
            };
            std::vector<bounced_payload> bounced_data;
            auto bounce_group_to_host = [&](size_t ig) {
                group & g = groups[ig];
                const auto & surv = surv_by_g[ig];
                bounced_payload bp;
                bp.ig = ig;
                bp.preserved = do_pcie_bounce;
                uint64_t g_bytes = 0;
                if (do_pcie_bounce && !surv.empty()) {
                    bp.host_banks.resize(g.banks.size());
                    const size_t page_sz = 4096;
                    const size_t max_slot_p1 = (size_t) (surv.back().old_slot + 1);
                    struct aligned_buf {
                        void * ptr = nullptr;
                        size_t len = 0;
                        aligned_buf() = default;
                        aligned_buf(const aligned_buf &) = delete;
                        aligned_buf & operator=(const aligned_buf &) = delete;
                        aligned_buf(aligned_buf && o) noexcept : ptr(o.ptr), len(o.len) { o.ptr = nullptr; o.len = 0; }
                        ~aligned_buf() { free(ptr); }
                    };
                    std::vector<aligned_buf> raw_banks(g.banks.size());
                    for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                        const size_t nb2 = g.banks[ip]->nb[2];
                        const size_t bank_nbytes = ggml_nbytes(g.banks[ip]);
                        const size_t want_sz = std::min(bank_nbytes, max_slot_p1 * nb2);
                        const size_t alloc_sz = ((want_sz + page_sz - 1) / page_sz) * page_sz;
                        void * p = nullptr;
#if !defined(_WIN32)
                        if (posix_memalign(&p, page_sz, std::max<size_t>(page_sz, alloc_sz)) == 0) {
                            raw_banks[ip].ptr = p;
                            raw_banks[ip].len = want_sz;
                        }
#endif
                        if (raw_banks[ip].ptr != nullptr) {
                            // Read in <= 256 MiB 4 KiB-aligned DMA chunks so Metal newBufferWithBytesNoCopy succeeds
                            constexpr size_t chunk_max = 256ull * 1024 * 1024;
                            const size_t aligned_main = (want_sz / page_sz) * page_sz;
                            for (size_t off = 0; off < aligned_main; off += chunk_max) {
                                const size_t csz = std::min(chunk_max, aligned_main - off);
                                ggml_backend_tensor_get_async(d.backend, g.banks[ip], (uint8_t *) raw_banks[ip].ptr + off, off, csz);
                            }
                            if (want_sz > aligned_main) {
                                ggml_backend_tensor_get_async(d.backend, g.banks[ip],
                                    (uint8_t *) raw_banks[ip].ptr + aligned_main, aligned_main, want_sz - aligned_main);
                            }
                            g_bytes += want_sz;
                        } else {
                            // Fallback: coalesced run copies into vector
                            bp.host_banks[ip].resize(surv.size() * nb2);
                            for (size_t i = 0; i < surv.size(); ) {
                                size_t run = 1;
                                while (i + run < surv.size() && surv[i + run].old_slot == surv[i].old_slot + (int32_t) run) {
                                    run++;
                                }
                                ggml_backend_tensor_get_async(d.backend, g.banks[ip],
                                    bp.host_banks[ip].data() + i * nb2,
                                    (size_t) surv[i].old_slot * nb2,
                                    run * nb2);
                                g_bytes += run * nb2;
                                i += run;
                            }
                        }
                    }
                    ggml_backend_synchronize(d.backend);
                    // Compact survivors from page-aligned DMA buffer into contiguous [0..surv.size()) host buffer
                    for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                        if (raw_banks[ip].ptr == nullptr || !bp.host_banks[ip].empty()) {
                            continue;
                        }
                        const size_t nb2 = g.banks[ip]->nb[2];
                        bp.host_banks[ip].resize(surv.size() * nb2);
                        const uint8_t * src_base = (const uint8_t *) raw_banks[ip].ptr;
                        uint8_t * dst_base = bp.host_banks[ip].data();
                        for (size_t i = 0; i < surv.size(); ) {
                            size_t run = 1;
                            while (i + run < surv.size() && surv[i + run].old_slot == surv[i].old_slot + (int32_t) run) {
                                run++;
                            }
                            memcpy(dst_base + i * nb2, src_base + (size_t) surv[i].old_slot * nb2, run * nb2);
                            i += run;
                        }
                    }
                } else if (!do_pcie_bounce) {
                    // Adjust stats: victim group slots are evicted rather than preserved
                    const uint64_t dropped = (uint64_t) surv.size();
                    if (dst_st.kept_slots >= dropped) {
                        dst_st.kept_slots -= dropped;
                    }
                    dst_st.evicted_slots += dropped;
                }
                g.buf.reset();
                g.ctx.reset();
                g.buf_size = 0;
                g.banks.clear();
                g.scale_banks.clear();
                dst_st.pcie_bytes += g_bytes;
                dst_st.groups_pcie++;
                bounced_data.push_back(std::move(bp));
            };

            const int64_t t_s1_0 = ggml_time_us();
            size_t total_bounced_old = 0;
            for (size_t ig : changed) {
                if (bounce_set.count(ig) == 0) {
                    continue;
                }
                total_bounced_old += groups[ig].buf_size;
                bounce_group_to_host(ig);
            }
            // Allow macOS AMD driver residency-set orphan queue to reap freed buffers before Step 2 allocates
            if (total_bounced_old > 0 && min_free_vram_bytes > 0) {
                for (int w = 0; w < 10; ++w) {
                    size_t cf = 0, ct = 0;
                    ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &cf, &ct);
                    if (cf >= vram_free + total_bounced_old / 2) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                }
            }
            const int64_t t_s2_0 = ggml_time_us();

            // Step 2: HBM2 D2D compaction for all non-bounced changed groups (in-VRAM 885 GB/s blit!)
            for (size_t ig : changed) {
                if (bounce_set.count(ig) != 0) {
                    continue;
                }
                group & g = groups[ig];
                // Live VRAM guard before double-allocating old+new: if actual free VRAM would dip below
                // min_free_vram_bytes (e.g. due to transient driver orphan lag), bounce this group cleanly instead.
                if (min_free_vram_bytes > 0) {
                    const size_t nsz = group_alloc_size_for(g, target_slots[ig], g.n_zero, g.n_scalar);
                    size_t cf = 0, ct = 0;
                    ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &cf, &ct);
                    if (cf < nsz + (size_t) min_free_vram_bytes + (256ull << 20)) {
                        bounce_set.insert(ig);
                        bounce_group_to_host(ig);
                        continue;
                    }
                }
                const auto & surv = surv_by_g[ig];
                ggml_context_ptr nctx;
                ggml_backend_buffer_ptr nbuf;
                std::vector<ggml_tensor *> nbanks;
                std::vector<llama_moe_cache_scales> nsbanks;
                std::vector<std::pair<const ggml_tensor *, binding>> nbinds;
                std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> nscalars;
                if (!build_group_storage(ig, target_slots[ig], nctx, nbuf, nbanks, nsbanks, nbinds, nscalars)) {
                    die_ok[id] = false;
                    recover_dropped_groups(id, changed);
                    return;
                }
                if (!surv.empty()) {
                    // Allocate a temporary view context large enough for all coalesced runs across ip
                    const size_t max_runs = surv.size() * g.banks.size() * 2 + 8;
                    ggml_init_params vparams = {
                        /*.mem_size   =*/ max_runs * ggml_tensor_overhead(),
                        /*.mem_buffer =*/ nullptr,
                        /*.no_alloc   =*/ true,
                    };
                    ggml_context_ptr vctx(ggml_init(vparams));
                    if (!vctx) {
                        die_ok[id] = false;
                        recover_dropped_groups(id, changed);
                        return;
                    }
                    uint64_t g_bytes = 0;
                    for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                        ggml_tensor * ob = g.banks[ip];
                        ggml_tensor * nb = nbanks[ip];
                        for (size_t i = 0; i < surv.size(); ) {
                            size_t run = 1;
                            while (i + run < surv.size() && surv[i + run].old_slot == surv[i].old_slot + (int32_t) run) {
                                run++;
                            }
                            ggml_tensor * sv = ggml_view_3d(vctx.get(), ob, ob->ne[0], ob->ne[1], (int64_t) run, ob->nb[1], ob->nb[2], (size_t) surv[i].old_slot * ob->nb[2]);
                            ggml_tensor * dv = ggml_view_3d(vctx.get(), nb, nb->ne[0], nb->ne[1], (int64_t) run, nb->nb[1], nb->nb[2], i * nb->nb[2]);
                            ggml_backend_view_init(sv);
                            ggml_backend_view_init(dv);
                            ggml_backend_tensor_copy_async(d.backend, d.backend, sv, dv);
                            g_bytes += run * ob->nb[2];
                            i += run;
                        }
                    }
                    restore_survivor_scales(ig, nsbanks, surv);
                    ggml_backend_synchronize(d.backend);
                    dst_st.d2d_bytes += g_bytes;
                }
                dst_st.groups_d2d++;
                // Swap new buffer in and immediately release old buffer VRAM!
                g.ctx         = std::move(nctx);
                g.buf         = std::move(nbuf);
                g.buf_size    = ggml_backend_buffer_get_size(g.buf.get());
                g.banks       = std::move(nbanks);
                g.scale_banks = std::move(nsbanks);
                g.n_slots     = target_slots[ig];
                g.budget      = target_budgets[ig];
                g.lru.resize_from_survivors(g.n_slots, surv);
                die_binds[id].push_back({ ig, std::move(nbinds) });
            }

            const int64_t t_s3_0 = ggml_time_us();
            // Step 3: Allocate new buffers for host-bounced groups and bulk H2D upload survivors
            for (auto & bp : bounced_data) {
                const size_t ig = bp.ig;
                group & g = groups[ig];
                const auto & surv = surv_by_g[ig];
                if (min_free_vram_bytes > 0) {
                    const size_t nsz = group_alloc_size_for(g, target_slots[ig], g.n_zero, g.n_scalar);
                    for (int w = 0; w < 10; ++w) {
                        size_t cf = 0, ct = 0;
                        ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &cf, &ct);
                        if (cf >= nsz + (size_t) min_free_vram_bytes) {
                            break;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    }
                }
                ggml_context_ptr nctx;
                ggml_backend_buffer_ptr nbuf;
                std::vector<ggml_tensor *> nbanks;
                std::vector<llama_moe_cache_scales> nsbanks;
                std::vector<std::pair<const ggml_tensor *, binding>> nbinds;
                std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> nscalars;
                if (!build_group_storage(ig, target_slots[ig], nctx, nbuf, nbanks, nsbanks, nbinds, nscalars)) {
                    die_ok[id] = false;
                    recover_dropped_groups(id, changed);
                    return;
                }
                if (bp.preserved && !surv.empty()) {
                    constexpr size_t chunk_max = 256ull * 1024 * 1024;
                    for (size_t ip = 0; ip < nbanks.size(); ++ip) {
                        const size_t sz = bp.host_banks[ip].size();
                        for (size_t off = 0; off < sz; off += chunk_max) {
                            const size_t csz = std::min(chunk_max, sz - off);
                            ggml_backend_tensor_set_async(d.backend, nbanks[ip], bp.host_banks[ip].data() + off, off, csz);
                        }
                    }
                    restore_survivor_scales(ig, nsbanks, surv);
                    ggml_backend_synchronize(d.backend);
                }
                bp.host_banks.clear();
                g.ctx         = std::move(nctx);
                g.buf         = std::move(nbuf);
                g.buf_size    = ggml_backend_buffer_get_size(g.buf.get());
                g.banks       = std::move(nbanks);
                g.scale_banks = std::move(nsbanks);
                g.n_slots     = target_slots[ig];
                g.budget      = target_budgets[ig];
                g.lru.resize_from_survivors(g.n_slots, bp.preserved ? surv : std::vector<moe_cache_lru::survivor>{});
                die_binds[id].push_back({ ig, std::move(nbinds) });
            }
            const int64_t t_s3_1 = ggml_time_us();
            LLAMA_LOG_INFO("%s: die %zu phases: d2h=%.1fms d2d=%.1fms h2d=%.1fms (d2d_grps=%d pcie_grps=%d)\n",
                __func__, id, (t_s2_0 - t_s1_0) / 1000.0, (t_s3_0 - t_s2_0) / 1000.0, (t_s3_1 - t_s3_0) / 1000.0,
                dst_st.groups_d2d, dst_st.groups_pcie);
        };

        // Run all 4 dies in parallel (independent MTLDevices & PCIe/HBM2 channels)
        std::vector<std::thread> workers;
        workers.reserve(devices.size());
        for (size_t id = 0; id < devices.size(); ++id) {
            workers.emplace_back(resize_die_worker, id);
        }
        for (auto & th : workers) {
            th.join();
        }

        bool all_ok = true;
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!die_ok[id]) {
                all_ok = false;
            }
            devices[id].buf_size = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    devices[id].buf_size += g.buf_size;
                }
            }
            if (die_ok[id]) {
                devices[id].explicit_budget_bytes = per_die_bytes[id];
            }
            st.new_bytes     += devices[id].buf_size;
            st.evicted_slots += die_stats[id].evicted_slots;
            st.kept_slots    += die_stats[id].kept_slots;
            st.d2d_bytes     += die_stats[id].d2d_bytes;
            st.pcie_bytes    += die_stats[id].pcie_bytes;
            st.groups_d2d    += die_stats[id].groups_d2d;
            st.groups_pcie   += die_stats[id].groups_pcie;
            for (const auto & rb : die_binds[id]) {
                for (const auto & [w, b] : rb.binds) {
                    set_binding(w, b);
                }
            }
        }

        if (stage_prot_enabled) {
            for (group & g : groups) {
                rebuild_group_stage_prot(g);
            }
            if (stage_initialized) {
                set_stage(cur_stage.c_str(), /*force_reapply=*/ true);
            }
        }

        if (out != nullptr) {
            *out = st;
        }
        LLAMA_LOG_INFO("%s: resized MoE cache %.2f -> %.2f GiB (preserve_hot=%d, kept=%llu, evicted=%llu, d2d=%.2f GiB [%d grps], pcie=%.2f GiB [%d grps], ok=%d)\n",
            __func__, st.old_bytes/(1024.0*1024.0*1024.0), st.new_bytes/(1024.0*1024.0*1024.0),
            (int) preserve_hot, (unsigned long long) st.kept_slots, (unsigned long long) st.evicted_slots,
            st.d2d_bytes/(1024.0*1024.0*1024.0), st.groups_d2d,
            st.pcie_bytes/(1024.0*1024.0*1024.0), st.groups_pcie, (int) all_ok);
        return all_ok;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes/1024.0/1024.0, reader->ok ? "" : ", disabled after a failed read");
        }
        if (stage_prot_enabled) {
            uint64_t total_prot_hits  = 0;
            uint64_t total_prot_fills = 0;
            for (const group & g : groups) {
                total_prot_hits  += g.lru.prot_hits;
                total_prot_fills += g.lru.prot_fills;
            }
            LLAMA_LOG_INFO("llama_moe_cache: stage_prot: switches = %llu (fallback = %llu), prot_hits = %llu, prot_fills = %llu\n",
                (unsigned long long) stage_switches, (unsigned long long) stage_fallback_switches,
                (unsigned long long) total_prot_hits, (unsigned long long) total_prot_fills);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t il) const {
    return pimpl->get_experts(w, il);
}

std::vector<ggml_tensor *> llama_moe_cache::get_experts_all(const ggml_tensor * w) const {
    std::vector<ggml_tensor *> res;
    const auto it = pimpl->bindings.find(w);
    if (it != pimpl->bindings.end()) {
        for (const auto & b : it->second) {
            if (b.cached != nullptr) {
                res.push_back(b.cached);
            }
        }
    }
    return res;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, il);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT,  il) : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    const int32_t pil = pimpl->layers[il].phys_il >= 0 ? pimpl->layers[il].phys_il : il;
    pimpl->layers[pil].n_used = (int32_t) selected_experts->ne[0];
    pimpl->layers[il].n_used  = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const {
    return pimpl->get_scales(w, kind, il);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    if (!pimpl->reader || pimpl->pins.has(w)) {
        return false;
    }
    pimpl->uploads.push_back({ dst, offset, (const uint8_t *) w->data + offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        size_t total_b = 0;
        for (const auto & u : pimpl->uploads) {
            total_b += u.size;
        }
        const int64_t t0 = pimpl->c15c_timing ? ggml_time_us() : 0;
        pimpl->reader->upload(backend, pimpl->uploads);
        const uint64_t dt = pimpl->c15c_timing ? (uint64_t) std::max<int64_t>(0, ggml_time_us() - t0) : 0;
        for (auto & d : pimpl->devices) {
            if (d.backend == backend) {
                d.step_large_dio_bytes += total_b;
                d.step_reload_us       += dt;
                break;
            }
        }
        pimpl->uploads.clear();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    if (pimpl->elastic_per_group) {
        for (const auto & g : pimpl->groups) {
            if (g.buf) {
                res[ggml_backend_buffer_get_type(g.buf.get())] += g.buf_size;
            }
        }
    } else {
        for (const auto & d : pimpl->devices) {
            if (d.buf) {
                res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
            }
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

llama_moe_cache_layer_info llama_moe_cache::get_layer_info(int32_t il) const {
    llama_moe_cache_layer_info info;
    if (il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return info;
    }
    const auto & l = pimpl->layers[il];
    info.phys_il = l.phys_il >= 0 ? l.phys_il : il;
    const auto & pl = pimpl->layers[info.phys_il];
    info.passes = pl.passes;
    if (l.ig < 0 || l.ig >= (int32_t) pimpl->groups.size()) {
        return info;
    }
    const auto & g = pimpl->groups[l.ig];
    info.group_id     = l.ig;
    info.dev_id       = g.id;
    info.n_slots      = g.n_slots;
    info.n_zero       = g.n_zero;
    info.alignment    = ggml_backend_buft_get_alignment(pimpl->devices[g.id].buft);
    info.budget       = g.budget;
    info.host_bytes   = g.host_bytes;
    info.weight_bytes = g.weight_bytes;
    uint64_t eb = 0;
    for (size_t ip = 0; ip < g.ref.size(); ++ip) {
        eb += (uint64_t) g.ref[ip]->nb[2];
        for (int64_t rows : g.scale_rows[ip]) {
            if (rows > 0) {
                eb += (uint64_t) rows * sizeof(float);
            }
        }
    }
    info.expert_bytes = eb;
    return info;
}

uint32_t llama_moe_cache::n_groups() const {
    return (uint32_t) pimpl->groups.size();
}

void llama_moe_cache::set_stage(const char * stage) {
    pimpl->set_stage(stage);
}

bool llama_moe_cache::stage_prot_enabled() const {
    return pimpl->stage_prot_enabled;
}

std::vector<llama_moe_cache_die_stats> llama_moe_cache::get_die_stats(bool reset_deltas) {
    std::vector<llama_moe_cache_die_stats> out;
    out.reserve(pimpl->devices.size());
    for (size_t id = 0; id < pimpl->devices.size(); ++id) {
        auto & d = pimpl->devices[id];
        llama_moe_cache_die_stats st;
        st.buft           = d.buf ? ggml_backend_buffer_get_type(d.buf.get()) : d.buft;
        st.dev_id         = (int32_t) id;
        st.reserved_bytes = d.buf_size;
        st.host_bytes     = d.host_bytes;
        st.step_hits             = d.step_hits;
        st.step_misses           = d.step_misses;
        st.step_cpu_misses       = d.step_cpu_misses;
        st.step_miss_bytes       = d.step_miss_bytes;
        st.step_large_copy_bytes = d.step_large_copy_bytes;
        st.step_large_dio_bytes  = d.step_large_dio_bytes;
        st.step_reload_us        = d.step_reload_us;
        st.step_sync_us          = d.step_sync_us;
        if (reset_deltas) {
            d.step_hits             = 0;
            d.step_misses           = 0;
            d.step_cpu_misses       = 0;
            d.step_miss_bytes       = 0;
            d.step_large_copy_bytes = 0;
            d.step_large_dio_bytes  = 0;
            d.step_reload_us        = 0;
            d.step_sync_us          = 0;
        }
        uint64_t slot_total_bytes = 0;
        for (const auto & g : pimpl->groups) {
            if (g.id != (int32_t) id || g.n_slots <= 0) {
                continue;
            }
            uint64_t eb = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                eb += (uint64_t) g.ref[ip]->nb[2];
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        eb += (uint64_t) rows * sizeof(float);
                    }
                }
            }
            st.n_slots_total  += g.n_slots;
            st.n_slots_filled += g.lru.n_filled;
            slot_total_bytes  += (uint64_t) g.n_slots * eb;
            st.filled_bytes   += (uint64_t) g.lru.n_filled * eb;
            st.unfilled_bytes += (uint64_t) std::max<int32_t>(0, g.n_slots - g.lru.n_filled) * eb;
            for (int32_t s = 0; s < g.n_slots; ++s) {
                if (g.lru.key_of[s] < 0) {
                    continue;
                }
                const int8_t cls = g.lru.list_of[s];
                if (cls == moe_cache_lru::prot_class) {
                    st.pinned_bytes += eb;
                } else if (cls <= 1) {
                    st.cold_reloadable_bytes += eb;
                } else {
                    st.warm_reloadable_bytes += eb;
                }
            }
        }
        if (st.reserved_bytes > slot_total_bytes) {
            // zero slots, pad slot, and alignment overhead
            st.pinned_bytes += (st.reserved_bytes - slot_total_bytes);
        }
        out.push_back(st);
    }
    return out;
}

uint64_t llama_moe_cache::host_mem_available() {
    return (uint64_t) llama_moe_cache_mem_available();
}

bool llama_moe_cache::elastic_enabled() const {
    return pimpl->elastic_per_group;
}

uint32_t llama_moe_cache::n_devices() const {
    return (uint32_t) pimpl->devices.size();
}

bool llama_moe_cache::resize_budgets(const std::vector<size_t> & per_die_bytes, bool preserve_hot, resize_stats * out, uint64_t min_free_vram_bytes) {
    return pimpl->resize_budgets(per_die_bytes, preserve_hot, out, min_free_vram_bytes);
}

bool llama_moe_cache::owner_prefill_enabled() const {
    return pimpl->owner_prefill;
}

ggml_backend_t llama_moe_cache::get_owner_prefill_backend(const ggml_tensor * w, int32_t il) const {
    if (!pimpl->owner_prefill) {
        return nullptr;
    }
    const auto * pb = pimpl->find_binding(w, il);
    if (pb == nullptr || pb->id < 0 || pb->id >= (int32_t) pimpl->devices.size()) {
        return nullptr;
    }
    return pimpl->devices[pb->id].backend;
}

llama_moe_cache_proj_audit llama_moe_cache::audit_large_proj(ggml_backend_t exec_backend, const ggml_tensor * w, const std::vector<bool> & used) const {
    llama_moe_cache_proj_audit a;
    if (w == nullptr) {
        return a;
    }
    a.expert_bytes = (uint64_t) w->nb[2];
    const auto it_dev = std::find_if(pimpl->devices.begin(), pimpl->devices.end(), [&](const auto & d) {
        return d.backend == exec_backend;
    });
    if (it_dev != pimpl->devices.end()) {
        a.exec_dev_id = (int32_t) (it_dev - pimpl->devices.begin());
    }
    const auto it_b = pimpl->bindings.find(w);
    if (it_b == pimpl->bindings.end() || it_b->second.empty()) {
        for (bool u : used) {
            if (u) {
                a.n_unique_ids++;
                a.cold_misses++;
            }
        }
        return a;
    }

    const auto * exec_pb  = a.exec_dev_id >= 0 ? pimpl->find_binding_dev(w, a.exec_dev_id) : nullptr;
    const auto & owner_pb = exec_pb != nullptr ? *exec_pb : it_b->second.front();
    const auto & owner_l  = pimpl->layers[owner_pb.il];
    const int32_t pil     = owner_l.phys_il >= 0 ? owner_l.phys_il : owner_pb.il;
    const auto & owner_g  = pimpl->groups[owner_l.ig];

    a.phys_il        = pil;
    a.owner_dev_id   = owner_pb.id;
    a.proj_idx       = owner_pb.ip;
    a.group_id       = owner_l.ig;
    a.group_n_slots  = owner_g.n_slots;
    a.group_n_filled = owner_g.lru.n_filled;

    const int32_t * owner_slots = owner_g.lru.slot_map[pil];
    const int32_t * exec_slots  = nullptr;
    int32_t         exec_nslots = 0;
    if (exec_pb != nullptr) {
        const auto & exec_l = pimpl->layers[exec_pb->il];
        const int32_t epil  = exec_l.phys_il >= 0 ? exec_l.phys_il : exec_pb->il;
        const auto & exec_g = pimpl->groups[exec_l.ig];
        exec_slots  = exec_g.lru.slot_map[epil];
        exec_nslots = exec_g.n_slots;
    }

    for (size_t e = 0; e < used.size(); ++e) {
        if (!used[e]) {
            continue;
        }
        a.n_unique_ids++;
        const bool hit_exec = exec_slots != nullptr && exec_slots[e] < exec_nslots;
        if (hit_exec) {
            a.local_hits++;
        } else {
            bool hit_remote = owner_slots != nullptr && owner_slots[e] < owner_g.n_slots;
            if (!hit_remote && it_b->second.size() > 1) {
                for (const auto & ob : it_b->second) {
                    if (ob.id == a.exec_dev_id) {
                        continue;
                    }
                    const auto & ol = pimpl->layers[ob.il];
                    const int32_t opil = ol.phys_il >= 0 ? ol.phys_il : ob.il;
                    const auto & og = pimpl->groups[ol.ig];
                    if (og.lru.slot_map[opil] != nullptr && og.lru.slot_map[opil][e] < og.n_slots) {
                        hit_remote = true;
                        break;
                    }
                }
            }
            if (hit_remote) {
                a.remote_resident_misses++;
            } else {
                a.cold_misses++;
            }
        }
    }
    return a;
}

void llama_moe_cache::set_c15e_slot_callback(llama_moe_cache_slot_cb_t cb, void * user_data) {
    pimpl->c15e_slot_cb      = cb;
    pimpl->c15e_slot_cb_data = user_data;
}
