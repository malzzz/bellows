#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

struct llama_moe_cache_layer_info {
    int32_t  group_id     = -1;
    int32_t  dev_id       = -1;
    int32_t  phys_il      = -1;
    int32_t  passes       = 0;
    int32_t  n_slots      = 0;
    int32_t  n_zero       = 0;
    uint64_t alignment    = 0;
    uint64_t budget       = 0;
    uint64_t expert_bytes = 0;
    uint64_t host_bytes   = 0;
    uint64_t weight_bytes = 0;
};

struct llama_moe_cache_die_stats {
    ggml_backend_buffer_type_t buft = nullptr;
    int32_t  dev_id                = -1;
    uint64_t reserved_bytes        = 0;
    uint64_t filled_bytes          = 0;
    uint64_t pinned_bytes          = 0; // protected slots + zero slots + padding/scales
    uint64_t cold_reloadable_bytes = 0; // resident unprotected slots in CRF class <= 1
    uint64_t warm_reloadable_bytes = 0; // resident unprotected slots in CRF class >= 2
    uint64_t unfilled_bytes        = 0;
    uint64_t host_bytes            = 0;
    int32_t  n_slots_total         = 0;
    int32_t  n_slots_filled        = 0;
    // per-step deltas (reset when reset_deltas = true)
    uint64_t step_hits             = 0;
    uint64_t step_misses           = 0;
    uint64_t step_cpu_misses       = 0;
    uint64_t step_miss_bytes       = 0;
    uint64_t step_large_copy_bytes = 0;
    uint64_t step_large_dio_bytes  = 0;
    uint64_t step_host_hit_bytes   = 0;
    uint64_t step_reload_us        = 0;
    uint64_t step_sync_us          = 0;
};

struct llama_moe_cache_host_stats {
    bool     enabled          = false;
    uint64_t budget_bytes     = 0;
    uint64_t headroom_bytes   = 0;
    uint64_t used_bytes       = 0;
    uint64_t peak_used_bytes  = 0;
    uint64_t shadow_bytes     = 0;
    uint64_t hits             = 0;
    uint64_t hit_bytes        = 0;
    uint64_t cold_misses      = 0;
    uint64_t cold_miss_bytes  = 0;
    uint64_t cap_misses       = 0;
    uint64_t cap_miss_bytes   = 0;
    uint64_t evictions        = 0;
    uint64_t shadow_evictions = 0;
    uint64_t failed_fills     = 0;
    uint64_t pressure_pauses  = 0;
};

struct llama_moe_cache_proj_audit {
    int32_t  phys_il                = -1;
    int32_t  owner_dev_id           = -1;
    int32_t  exec_dev_id            = -1;
    int32_t  proj_idx               = -1;
    int32_t  group_id               = -1;
    int32_t  group_n_slots          = 0;
    int32_t  group_n_filled         = 0;
    int32_t  n_unique_ids           = 0;
    int32_t  local_hits             = 0;
    int32_t  remote_resident_misses = 0;
    int32_t  cold_misses            = 0;
    uint64_t expert_bytes           = 0;
};

struct llama_moe_cache_slot_event {
    int32_t         virt_il       = -1;
    int32_t         phys_il       = -1;
    int32_t         pass_idx      = 0;
    int32_t         owner_dev_id  = -1;
    int32_t         exec_dev_id   = -1;
    int32_t         group_id      = -1;
    int32_t         group_n_slots = 0;
    int32_t         n_tokens      = 0;
    int32_t         n_unique_ids  = 0;
    int32_t         local_hits    = 0;
    int32_t         cold_misses   = 0;
    int32_t         cpu_misses    = 0;
    uint64_t        expert_bytes  = 0;
    uint64_t        upload_bytes  = 0;
    uint64_t        host_hit_bytes = 0;
    uint64_t        dio_bytes     = 0;
    uint64_t        mmap_bytes    = 0;
    uint64_t        ids_sync_us   = 0;
    uint64_t        reload_us     = 0;
    uint64_t        total_us      = 0;
    const int32_t * uniq_ids      = nullptr;
    size_t          n_uniq_ids    = 0;
};

using llama_moe_cache_slot_cb_t = void (*)(const llama_moe_cache_slot_event & ev, void * user_data);

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // when the mmap'd experts do not fit in the RAM, the uploaded experts are read from the model files with direct I/O instead of through mmap
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share);
    ~llama_moe_cache();

    // the experts of w in the cache of the device of layer il, nullptr if w is not cached there
    ggml_tensor * get_experts(const ggml_tensor * w, int32_t il) const;

    // the experts of w in the caches of all devices
    std::vector<ggml_tensor *> get_experts_all(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device of layer il: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind, int32_t il) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // for large batches: queue an upload of size bytes at offset of the host experts w to the copy dst of w with direct I/O
    // returns false if direct I/O is not used for w
    bool upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size);

    // issue the queued uploads, so that the reads of all of them are pipelined with their uploads
    void flush_uploads(ggml_backend_t backend, uint64_t * out_host_hit_bytes = nullptr, uint64_t * out_dio_bytes = nullptr, uint64_t * out_mmap_bytes = nullptr);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // read-only metadata for routing trace v2 and offline replay verification
    llama_moe_cache_layer_info get_layer_info(int32_t il) const;
    uint32_t                   n_groups() const;

    // opt-in lazy stage-protected eviction shielding (TOSH_MOE_CACHE_STAGE_PROT_PATH,
    // disabled via TOSH_MOE_CACHE_STAGE_PROT_DISABLE=1). Zero-cost no-op when inactive.
    void set_stage(const char * stage);
    bool stage_prot_enabled() const;

    // opt-in C15-C per-die residency and reload telemetry (zero-cost when TOSH_C15C_TRACE unset)
    std::vector<llama_moe_cache_die_stats> get_die_stats(bool reset_deltas);
    static uint64_t host_mem_available();

    // opt-in C15-C.3/C.4 elastic per-group buffer resizing (active only when TOSH_C15C_ELASTIC=1
    // and TOSH_C15C_ELASTIC_DISABLE is unset/0)
    struct resize_stats {
        uint64_t old_bytes     = 0;
        uint64_t new_bytes     = 0;
        uint64_t evicted_slots = 0;
        uint64_t kept_slots    = 0;
        uint64_t d2d_bytes     = 0;
        uint64_t pcie_bytes    = 0; // D2H + H2D host-bounced bytes (1 direction count; round-trip = 2x)
        int32_t  groups_d2d    = 0;
        int32_t  groups_pcie   = 0;
    };
    bool     elastic_enabled() const;
    uint32_t n_devices() const;
    bool     resize_budgets(const std::vector<size_t> & per_die_bytes, bool preserve_hot, resize_stats * out = nullptr, uint64_t min_free_vram_bytes = 0);

    // opt-in C15-E large-batch owner prefill hint (TOSH_C15E_OWNER_PREFILL=1,
    // disabled via TOSH_C15E_OWNER_PREFILL_DISABLE=1) and read-only audit helpers
    bool                       owner_prefill_enabled() const;
    ggml_backend_t             get_owner_prefill_backend(const ggml_tensor * w, int32_t il) const;
    llama_moe_cache_proj_audit audit_large_proj(ggml_backend_t exec_backend, const ggml_tensor * w, const std::vector<bool> & used) const;
    void                       set_c15e_slot_callback(llama_moe_cache_slot_cb_t cb, void * user_data);

    // opt-in C15-G bounded host expert tier telemetry (default OFF unless TOSH_C15G_HOST_CACHE_MIB set)
    bool                       host_tier_enabled() const;
    llama_moe_cache_host_stats get_host_tier_stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;
