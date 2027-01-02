#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);

// opt-in C15 MoE routing trace v2 and lazy stage-protected MoE cache hooks
// (no-op unless TOSH_MOE_TRACE_V2 or TOSH_MOE_CACHE_STAGE_PROT_PATH is set)
LLAMA_API void llama_moe_trace_set_context(
        struct llama_context * ctx,
        int64_t                req_id,
        int64_t                session_id,
        const char           * stage,
        int32_t                phase);

LLAMA_API void llama_moe_trace_record_commit(
        struct llama_context * ctx,
        int64_t                req_id,
        int64_t                session_id,
        const char           * stage,
        int32_t                n_draft,
        int32_t                n_accepted,
        int32_t                n_committed);

// opt-in C15-C per-die elastic KV/MoE residency and reload telemetry snapshot
struct llama_c15c_die_snapshot {
    std::string dev_name;
    int32_t  dev_id                 = -1;
    uint64_t vram_total_bytes       = 0;
    uint64_t vram_free_bytes        = 0;
    uint64_t model_bytes            = 0;
    uint64_t compute_bytes          = 0;
    uint64_t kv_reserved_bytes      = 0;
    uint64_t kv_scalable_bytes      = 0;
    uint64_t kv_live_bytes          = 0;
    uint64_t kv_pinned_bytes        = 0;
    uint64_t kv_idle_reclaim_bytes  = 0;
    uint64_t kv_free_reclaim_bytes  = 0;
    uint64_t moe_reserved_bytes     = 0;
    uint64_t moe_live_bytes         = 0;
    uint64_t moe_pinned_bytes       = 0;
    uint64_t moe_cold_reclaim_bytes = 0;
    uint64_t moe_warm_reclaim_bytes = 0;
    uint64_t moe_unfilled_bytes     = 0;
    uint64_t moe_host_bytes         = 0;
    int32_t  moe_slots_total        = 0;
    int32_t  moe_slots_filled       = 0;
    uint64_t moe_inflight_bytes     = 0;
    uint64_t moe_step_hits          = 0;
    uint64_t moe_step_misses        = 0;
    uint64_t moe_step_cpu_misses    = 0;
    uint64_t moe_step_miss_bytes    = 0;
    uint64_t moe_step_large_copy_bytes = 0;
    uint64_t moe_step_large_dio_bytes  = 0;
    uint64_t moe_step_host_hit_bytes   = 0;
    uint64_t moe_step_reload_us     = 0;
    uint64_t moe_step_sync_us       = 0;
};

struct llama_c15c_snapshot {
    uint64_t host_avail_bytes = 0;
    uint32_t kv_cells_total   = 0;
    uint32_t kv_cells_used    = 0;
    uint32_t kv_cells_active  = 0;
    uint32_t kv_cells_idle    = 0;
    uint32_t kv_cells_shared  = 0;
    uint32_t kv_cells_free    = 0;
    std::vector<llama_c15c_die_snapshot> dies;
};

LLAMA_API llama_c15c_snapshot llama_c15c_get_snapshot(
        struct llama_context             * ctx,
        struct llama_context             * ctx_dft,
        const std::vector<llama_seq_id>  & active_seqs,
        bool                               reset_step_deltas);

// opt-in C15-C.3/C.4 elastic KV/MoE partition resizing (generation-tagged leases)
enum llama_c15c_resize_status {
    LLAMA_C15C_RESIZE_OK                    = 0,
    LLAMA_C15C_RESIZE_DISABLED              = 1,
    LLAMA_C15C_RESIZE_INSUFFICIENT_HEADROOM = 2,
    LLAMA_C15C_RESIZE_LIVE_KV_EXCEEDS       = 3,
    LLAMA_C15C_RESIZE_ALLOC_FAILED          = 4,
    LLAMA_C15C_RESIZE_UNSUPPORTED           = 5,
};

struct llama_c15c_resize_metrics {
    enum llama_c15c_resize_status status = LLAMA_C15C_RESIZE_UNSUPPORTED;
    uint64_t lease_gen        = 0;
    uint32_t old_kv_cells     = 0;
    uint32_t new_kv_cells     = 0;
    uint32_t live_kv_cells    = 0;
    uint64_t old_moe_bytes    = 0;
    uint64_t new_moe_bytes    = 0;
    uint64_t moe_evicted_slots = 0;
    uint64_t moe_kept_slots   = 0;
    uint64_t moe_d2d_bytes    = 0;
    uint64_t moe_pcie_bytes   = 0;
    int32_t  moe_groups_d2d   = 0;
    int32_t  moe_groups_pcie  = 0;
    double   drain_sync_ms    = 0.0;
    double   moe_resize_ms    = 0.0;
    double   kv_resize_ms     = 0.0;
    double   sched_reserve_ms = 0.0;
    double   total_ms         = 0.0;
    std::vector<uint64_t> vram_free_after;
};

// Resize physical KV capacity (and optionally paired MTP draft context KV) together with
// per-die MoE cache budgets under a generation-tagged lease.
// Requires TOSH_C15C_ELASTIC=1 (and TOSH_C15C_ELASTIC_DISABLE unset/0) for MoE cache resize.
// Safe fallback: if any die fails min_free_vram_bytes headroom preflight or live_kv > new_kv_size,
// returns non-OK status with zero mutation and unchanged lease_gen.
LLAMA_API llama_c15c_resize_metrics llama_c15c_resize_partition(
        struct llama_context       * ctx,
        struct llama_context       * ctx_dft,
        uint32_t                     new_kv_size,
        const std::vector<size_t>  & per_die_moe_bytes,
        bool                         preserve_live_kv,
        bool                         preserve_hot_moe,
        uint64_t                     min_free_vram_bytes);

struct llama_c15g_host_stats {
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

LLAMA_API llama_c15g_host_stats llama_c15g_get_host_stats(const struct llama_context * ctx);

LLAMA_API uint64_t llama_c15c_get_lease_gen(const struct llama_context * ctx);
