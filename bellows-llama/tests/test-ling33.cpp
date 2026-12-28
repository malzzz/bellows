// Adversarial regression tests for Ling-3.3-flash (bailingmoe3 CSA + M-RoPE + Ling3 DSpark):
//   1. Overlapping unified KV pool detection (st.overlapping == true), 0-pool bystander seq,
//      and dirty-cache recovery back to non-overlapping (ling_kpool_cache_dirty).
//   2. Multi-ubatch equal-position M-RoPE image prefill with negative spatial coordinates,
//      cell_order state save/restore (host + cross-slot + ON_DEVICE), and version mismatch rejection.
//   3. Speculative rollback across pool boundaries and CPU vs Metal parity past indexer_top_k
//      (including F16, Q8_0, and TurboQuant KV caches).
//   4. Ling3 DSpark target validation error paths, multi-batch pinned image injection exceeding
//      row-based SWA window, multi-slot draft_ling_mla with heterogeneous n_max and p_min > 0,
//      blocks_per_batch splitting, and quantized draft KV (k_rotated == true).

#include "common.h"
#include "fit.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

static double calc_nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size() && !a.empty());
    double mse_ab = 0.0;
    double mse_a0 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        mse_ab += d * d;
        mse_a0 += (double) a[i] * (double) a[i];
    }
    return mse_a0 > 0.0 ? mse_ab / mse_a0 : mse_ab;
}

static float calc_max_abs(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, fabsf(a[i] - b[i]));
    }
    return m;
}

static std::vector<float> g_pool;

static void init_pool(size_t seed, float stdev) {
    g_pool.resize(4 * 1024 * 1024);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_pool) {
        v = dist(gen);
    }
}

static void fill_tensor_data(struct ggml_tensor * tensor, void * /*userdata*/) {
    const size_t n = ggml_nelements(tensor);
    std::vector<float> tmp(n);
    const size_t start = std::hash<std::string>{}(tensor->name) % g_pool.size();
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(g_pool.size() - pos, n - i);
        std::memcpy(tmp.data() + i, g_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }

    if (strstr(tensor->name, "ssm_a") != nullptr) {
        for (float & v : tmp) {
            v = fabsf(v) + 0.1f;
        }
    } else if (strstr(tensor->name, "exp_probs_b") != nullptr) {
        for (size_t k = 0; k < n; ++k) {
            tmp[k] = 0.25f * (float) k;
        }
    } else if (strstr(tensor->name, "norm.weight") != nullptr) {
        for (float & v : tmp) {
            v = 1.0f + 0.05f * v;
        }
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(n);
        for (size_t k = 0; k < n; ++k) {
            tmp16[k] = ggml_fp32_to_fp16(tmp[k]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported tensor type in fixture");
    }
}

struct kv_writer {
    gguf_context * ctx;
    llm_arch arch;
    void u32(llm_kv k, uint32_t v)     { gguf_set_val_u32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void i32(llm_kv k, int32_t v)      { gguf_set_val_i32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void f32(llm_kv k, float v)        { gguf_set_val_f32 (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void b  (llm_kv k, bool v)         { gguf_set_val_bool(ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void str(llm_kv k, const char * v) { gguf_set_val_str (ctx, llama_arch_kv_name(arch, k).c_str(), v); }
    void u32v(llm_kv k, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    }
    void i32v(llm_kv k, const std::vector<int32_t> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_INT32, v.data(), v.size());
    }
    void f32v(llm_kv k, const std::vector<float> & v) {
        gguf_set_arr_data(ctx, llama_arch_kv_name(arch, k).c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }
};

static void add_dummy_vocab(gguf_context * gctx, llm_arch arch, uint32_t n_vocab, int32_t mask_id = -1) {
    kv_writer w{ gctx, arch };
    w.str(LLM_KV_TOKENIZER_MODEL, "test");
    std::vector<std::string> toks(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        toks[i] = "t" + std::to_string(i);
        ptrs[i] = toks[i].c_str();
    }
    gguf_set_arr_str(gctx, llama_arch_kv_name(arch, LLM_KV_TOKENIZER_LIST).c_str(), ptrs.data(), n_vocab);
    w.f32v(LLM_KV_TOKENIZER_SCORES, scores);
    if (mask_id >= 0) {
        w.u32(LLM_KV_TOKENIZER_MASK_ID, (uint32_t) mask_id);
    }
}

struct ling33_dims {
    uint32_t n_vocab      = 64;
    uint32_t n_ctx        = 512;
    uint32_t n_embd       = 256;
    uint32_t n_head       = 2;
    uint32_t head_dim_kda = 128;
    uint32_t q_rank       = 128;
    uint32_t kv_rank      = 512;
    uint32_t qk_nope      = 128;
    uint32_t qk_rope      = 64;
    uint32_t v_dim        = 128;
    uint32_t idx_head     = 2;
    uint32_t idx_dim      = 128;
    uint32_t idx_kpool    = 4;
    uint32_t idx_top_k    = 12;
    uint32_t n_layer      = 2; // layer 0: KDA dense, layer 1: CSA MLA MoE
    uint32_t n_ff         = 256;
    uint32_t n_ff_exp     = 128;
    uint32_t n_ff_shexp   = 128;
    uint32_t n_expert     = 4;
    uint32_t n_expert_used = 2;
    std::vector<uint32_t> mrope_sections = { 8, 12, 12, 0 };
};

static gguf_context_ptr make_ling33_gguf(const ling33_dims & d, bool all_csa = false) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer w{ ret.get(), LLM_ARCH_BAILINGMOE3 };

    w.str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_BAILINGMOE3));
    w.u32(LLM_KV_VOCAB_SIZE, d.n_vocab);
    w.u32(LLM_KV_CONTEXT_LENGTH, d.n_ctx);
    w.u32(LLM_KV_EMBEDDING_LENGTH, d.n_embd);
    w.u32(LLM_KV_FEED_FORWARD_LENGTH, d.n_ff);
    w.u32(LLM_KV_BLOCK_COUNT, d.n_layer);
    w.u32(LLM_KV_LEADING_DENSE_BLOCK_COUNT, 1);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT, d.n_head);
    std::vector<uint32_t> head_kv(d.n_layer, all_csa ? 1u : 0u);
    head_kv[d.n_layer - 1] = 1;
    w.u32v(LLM_KV_ATTENTION_HEAD_COUNT_KV, head_kv);
    w.u32(LLM_KV_ATTENTION_Q_LORA_RANK, d.q_rank);
    w.u32(LLM_KV_ATTENTION_KV_LORA_RANK, d.kv_rank);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH, d.kv_rank + d.qk_rope);
    // Intentionally set attention.value_length = v_dim != kv_rank to match real Ling-3.3 GGUFs
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH, d.v_dim);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH_MLA, d.qk_nope + d.qk_rope);
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, d.v_dim);
    w.u32(LLM_KV_ROPE_DIMENSION_COUNT, d.qk_rope);
    w.f32(LLM_KV_ROPE_FREQ_BASE, 20000000.0f);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_EPS, 1e-6f);
    if (!d.mrope_sections.empty()) {
        w.u32v(LLM_KV_ROPE_DIMENSION_SECTIONS, d.mrope_sections);
    }
    w.u32(LLM_KV_SSM_CONV_KERNEL, 4);
    w.u32(LLM_KV_KDA_HEAD_DIM, d.head_dim_kda);
    w.b  (LLM_KV_KDA_SAFE_GATE, true);
    w.f32(LLM_KV_KDA_GATE_LOWER_BOUND, -5.0f);

    if (d.idx_kpool > 0) {
        w.u32(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, d.idx_head);
        w.u32(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, d.idx_dim);
        w.u32(LLM_KV_ATTENTION_INDEXER_TOP_K, d.idx_top_k);
        w.u32(LLM_KV_ATTENTION_INDEXER_KPOOL, d.idx_kpool);
        w.b  (LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    }

    w.u32(LLM_KV_EXPERT_COUNT, d.n_expert);
    w.u32(LLM_KV_EXPERT_USED_COUNT, d.n_expert_used);
    w.u32(LLM_KV_EXPERT_GROUP_COUNT, 2);
    w.u32(LLM_KV_EXPERT_GROUP_USED_COUNT, 1);
    w.u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, d.n_ff_exp);
    w.u32(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, d.n_ff_shexp);
    w.u32(LLM_KV_EXPERT_SHARED_COUNT, 1);
    w.f32(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
    w.b  (LLM_KV_EXPERT_WEIGHTS_NORM, true);
    w.u32(LLM_KV_EXPERT_GATING_FUNC, 2);
    std::vector<float> swiglu_clamp(d.n_layer, 10.0f);
    swiglu_clamp[0] = 0.0f;
    w.f32v(LLM_KV_SWIGLU_CLAMP_EXP, swiglu_clamp);
    w.f32v(LLM_KV_SWIGLU_CLAMP_SHEXP, swiglu_clamp);

    add_dummy_vocab(ret.get(), LLM_ARCH_BAILINGMOE3, d.n_vocab);
    return ret;
}

static gguf_context_ptr make_ling33_dspark_gguf(
        const ling33_dims & d,
        uint32_t n_swa = 20,
        uint32_t block_size = 5,
        std::vector<int32_t> target_layers = { 1, 2 }) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer w{ ret.get(), LLM_ARCH_DFLASH };

    w.str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_DFLASH));
    w.str(LLM_KV_DFLASH_BACKBONE, "ling3_mla");
    w.u32(LLM_KV_VOCAB_SIZE, d.n_vocab);
    w.u32(LLM_KV_CONTEXT_LENGTH, d.n_ctx);
    w.u32(LLM_KV_EMBEDDING_LENGTH, d.n_embd);
    w.u32(LLM_KV_BLOCK_COUNT, 1);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT, d.n_head);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT_KV, 1);
    w.u32(LLM_KV_ATTENTION_Q_LORA_RANK, d.q_rank);
    w.u32(LLM_KV_ATTENTION_KV_LORA_RANK, d.kv_rank);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH, d.kv_rank + d.qk_rope);
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH, d.kv_rank);
    w.u32(LLM_KV_ATTENTION_KEY_LENGTH_MLA, d.qk_nope + d.qk_rope);
    w.u32(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, d.v_dim);
    w.u32(LLM_KV_ROPE_DIMENSION_COUNT, d.qk_rope);
    w.f32(LLM_KV_ROPE_FREQ_BASE, 20000000.0f);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    w.u32v(LLM_KV_ROPE_DIMENSION_SECTIONS, d.mrope_sections);
    w.str(LLM_KV_ROPE_SCALING_TYPE, "none");
    w.u32(LLM_KV_ATTENTION_SLIDING_WINDOW, n_swa);
    w.b  (LLM_KV_ATTENTION_CAUSAL, false);
    w.u32(LLM_KV_DFLASH_BLOCK_SIZE, block_size);
    w.i32v(LLM_KV_TARGET_LAYERS, target_layers);
    gguf_set_val_str(ret.get(), "dflash.sample_from_anchor", "true");
    gguf_set_val_str(ret.get(), "dflash.has_confidence_head", "true");

    w.u32(LLM_KV_EXPERT_COUNT, d.n_expert);
    w.u32(LLM_KV_EXPERT_USED_COUNT, d.n_expert_used);
    w.u32(LLM_KV_EXPERT_GROUP_COUNT, 2);
    w.u32(LLM_KV_EXPERT_GROUP_USED_COUNT, 1);
    w.u32(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, d.n_ff_exp);
    w.u32(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, d.n_ff_shexp);
    w.u32(LLM_KV_EXPERT_SHARED_COUNT, 1);
    w.f32(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
    w.b  (LLM_KV_EXPERT_WEIGHTS_NORM, true);
    w.u32(LLM_KV_EXPERT_GATING_FUNC, 2);
    w.f32v(LLM_KV_SWIGLU_CLAMP_EXP, std::vector<float>{ 0.0f });
    w.f32v(LLM_KV_SWIGLU_CLAMP_SHEXP, std::vector<float>{ 0.0f });

    add_dummy_vocab(ret.get(), LLM_ARCH_DFLASH, d.n_vocab, /* mask_id */ 10);

    // DFlash inspects markov_w1.weight to detect VARIANT_DSPARK and markov rank
    ggml_tensor t;
    std::memset(&t, 0, sizeof(t));
    t.type = GGML_TYPE_F16;
    t.ne[0] = 32;
    t.ne[1] = d.n_vocab;
    t.ne[2] = 1;
    t.ne[3] = 1;
    ggml_set_name(&t, "markov_w1.weight");
    gguf_add_tensor(ret.get(), &t);

    return ret;
}

static gguf_context_ptr make_llama_gguf(uint32_t n_vocab, uint32_t n_embd) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer w{ ret.get(), LLM_ARCH_LLAMA };
    w.str(LLM_KV_GENERAL_ARCHITECTURE, llama_arch_name(LLM_ARCH_LLAMA));
    w.u32(LLM_KV_VOCAB_SIZE, n_vocab);
    w.u32(LLM_KV_CONTEXT_LENGTH, 256);
    w.u32(LLM_KV_EMBEDDING_LENGTH, n_embd);
    w.u32(LLM_KV_FEED_FORWARD_LENGTH, 256);
    w.u32(LLM_KV_BLOCK_COUNT, 2);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT, 2);
    w.u32(LLM_KV_ATTENTION_HEAD_COUNT_KV, 2);
    w.f32(LLM_KV_ROPE_FREQ_BASE, 10000.0f);
    w.f32(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    add_dummy_vocab(ret.get(), LLM_ARCH_LLAMA, n_vocab);
    return ret;
}

static std::string g_captured_logs;
static bool        g_capture_logs = false;

struct scoped_temp_file {
    std::string path;
    explicit scoped_temp_file(std::string p) : path(std::move(p)) {}
    ~scoped_temp_file() {
        if (!path.empty()) {
            unlink(path.c_str());
        }
    }
    scoped_temp_file(const scoped_temp_file &) = delete;
    scoped_temp_file & operator=(const scoped_temp_file &) = delete;
};

static std::string write_ling33_main_file(const ling33_dims & d, const char * tag, ggml_type kda_wt = GGML_TYPE_F16) {
    auto gctx = make_ling33_gguf(d);
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), gctx.get());

    const int64_t embd     = d.n_embd;
    const int64_t vocab    = d.n_vocab;
    const int64_t heads    = d.n_head;
    const int64_t head_kda = d.head_dim_kda;
    const int64_t d_inner  = heads * head_kda;
    const int64_t d_conv   = 4;
    const int64_t q_rank   = d.q_rank;
    const int64_t kv_rank  = d.kv_rank;
    const int64_t nope     = d.qk_nope;
    const int64_t rope     = d.qk_rope;
    const int64_t v_dim    = d.v_dim;
    const int64_t idx_head = d.idx_head;
    const int64_t idx_dim  = d.idx_dim;
    const int64_t kpool    = d.idx_kpool;
    const int64_t n_ff     = d.n_ff;
    const int64_t n_exp    = d.n_expert;
    const int64_t ff_exp   = d.n_ff_exp;
    const int64_t ff_sh    = d.n_ff_shexp;

    struct tdesc { std::string name; ggml_type type; std::vector<int64_t> ne; };
    std::vector<tdesc> descs = {
        { "token_embd.weight",  GGML_TYPE_F16, { embd, vocab } },
        { "output_norm.weight", GGML_TYPE_F32, { embd } },
        { "output.weight",      GGML_TYPE_F16, { embd, vocab } },
        // Layer 0: KDA + dense FFN
        { "blk.0.attn_norm.weight",     GGML_TYPE_F32, { embd } },
        { "blk.0.ssm_conv1d_q.weight",  GGML_TYPE_F32, { d_conv, 1, d_inner, 1 } },
        { "blk.0.ssm_conv1d_k.weight",  GGML_TYPE_F32, { d_conv, 1, d_inner, 1 } },
        { "blk.0.ssm_conv1d_v.weight",  GGML_TYPE_F32, { d_conv, 1, d_inner, 1 } },
        { "blk.0.attn_q.weight",        kda_wt,        { embd, d_inner } },
        { "blk.0.attn_k.weight",        kda_wt,        { embd, d_inner } },
        { "blk.0.attn_v.weight",        kda_wt,        { embd, d_inner } },
        { "blk.0.ssm_f_a.weight",       kda_wt,        { embd, d_inner } },
        { "blk.0.ssm_beta.weight",      GGML_TYPE_F16, { embd, heads } },
        { "blk.0.ssm_a",                GGML_TYPE_F32, { 1, heads } },
        { "blk.0.ssm_dt.bias",          GGML_TYPE_F32, { d_inner } },
        { "blk.0.ssm_g_a.weight",       kda_wt,        { embd, d_inner } },
        { "blk.0.ssm_norm.weight",      GGML_TYPE_F32, { head_kda } },
        { "blk.0.attn_output.weight",   kda_wt,        { d_inner, embd } },
        { "blk.0.ffn_norm.weight",      GGML_TYPE_F32, { embd } },
        { "blk.0.ffn_gate.weight",      GGML_TYPE_F16, { embd, n_ff } },
        { "blk.0.ffn_up.weight",        GGML_TYPE_F16, { embd, n_ff } },
        { "blk.0.ffn_down.weight",      GGML_TYPE_F16, { n_ff, embd } },
        // Layer 1: CSA MLA + MoE FFN
        { "blk.1.attn_norm.weight",          GGML_TYPE_F32, { embd } },
        { "blk.1.attn_q_a.weight",           GGML_TYPE_F16, { embd, q_rank } },
        { "blk.1.attn_q_a_norm.weight",      GGML_TYPE_F32, { q_rank } },
        { "blk.1.attn_q_b.weight",           GGML_TYPE_F16, { q_rank, heads * (nope + rope) } },
        { "blk.1.attn_kv_a_mqa.weight",      GGML_TYPE_F16, { embd, kv_rank + rope } },
        { "blk.1.attn_kv_a_norm.weight",     GGML_TYPE_F32, { kv_rank } },
        { "blk.1.attn_k_b.weight",           GGML_TYPE_F16, { nope, kv_rank, heads } },
        { "blk.1.attn_v_b.weight",           GGML_TYPE_F16, { kv_rank, v_dim, heads } },
        { "blk.1.attn_gate.weight",          GGML_TYPE_F32, { embd, heads } },
        { "blk.1.attn_output.weight",        GGML_TYPE_F16, { heads * v_dim, embd } },
        { "blk.1.indexer.k_norm.weight",     GGML_TYPE_F32, { idx_dim } },
        { "blk.1.indexer.k_norm.bias",       GGML_TYPE_F32, { idx_dim } },
        { "blk.1.indexer.proj.weight",       GGML_TYPE_F32, { embd, idx_head } },
        { "blk.1.indexer.attn_k.weight",     GGML_TYPE_F32, { embd, idx_dim } },
        { "blk.1.indexer.attn_q_b.weight",   GGML_TYPE_F32, { q_rank, idx_head * idx_dim } },
        { "blk.1.indexer_compressor_gate.weight", GGML_TYPE_F32, { embd, idx_dim } },
        { "blk.1.indexer_compressor_ape.weight",  GGML_TYPE_F32, { idx_dim, kpool } },
        { "blk.1.ffn_norm.weight",           GGML_TYPE_F32, { embd } },
        { "blk.1.ffn_gate_inp.weight",       GGML_TYPE_F32, { embd, n_exp } },
        { "blk.1.exp_probs_b.bias",          GGML_TYPE_F32, { n_exp } },
        { "blk.1.ffn_gate_exps.weight",      GGML_TYPE_F16, { embd, ff_exp, n_exp } },
        { "blk.1.ffn_up_exps.weight",        GGML_TYPE_F16, { embd, ff_exp, n_exp } },
        { "blk.1.ffn_down_exps.weight",      GGML_TYPE_F16, { ff_exp, embd, n_exp } },
        { "blk.1.ffn_gate_shexp.weight",     GGML_TYPE_F16, { embd, ff_sh } },
        { "blk.1.ffn_up_shexp.weight",       GGML_TYPE_F16, { embd, ff_sh } },
        { "blk.1.ffn_down_shexp.weight",     GGML_TYPE_F16, { ff_sh, embd } },
    };

    size_t total_mem = 2 * 1024 * 1024;
    for (const auto & td : descs) {
        int64_t ne = 1;
        for (int64_t x : td.ne) { ne *= x; }
        const size_t nbytes = (size_t) (ne / ggml_blck_size(td.type)) * ggml_type_size(td.type);
        total_mem += nbytes + ggml_tensor_overhead() + 256;
    }
    ggml_init_params gp = { total_mem, nullptr, false };
    ggml_context_ptr ctx_data(ggml_init(gp));
    GGML_ASSERT(ctx_data != nullptr);

    for (const auto & td : descs) {
        ggml_tensor * t = nullptr;
        if (td.ne.size() == 1) {
            t = ggml_new_tensor_1d(ctx_data.get(), td.type, td.ne[0]);
        } else if (td.ne.size() == 2) {
            t = ggml_new_tensor_2d(ctx_data.get(), td.type, td.ne[0], td.ne[1]);
        } else if (td.ne.size() == 3) {
            t = ggml_new_tensor_3d(ctx_data.get(), td.type, td.ne[0], td.ne[1], td.ne[2]);
        } else {
            t = ggml_new_tensor_4d(ctx_data.get(), td.type, td.ne[0], td.ne[1], td.ne[2], td.ne[3]);
        }
        ggml_set_name(t, td.name.c_str());
        const size_t n = ggml_nelements(t);
        const size_t start = std::hash<std::string>{}(td.name) % g_pool.size();
        if (td.type == GGML_TYPE_Q8_0 || td.type == GGML_TYPE_Q5_K) {
            std::vector<float> tmp(n);
            for (size_t k = 0; k < n; ++k) {
                tmp[k] = g_pool[(start + k) % g_pool.size()];
            }
            const int64_t nrows = ggml_nrows(t);
            const int64_t n_per_row = t->ne[0];
            ggml_quantize_chunk(td.type, tmp.data(), t->data, 0, nrows, n_per_row, nullptr);
        } else {
            for (size_t k = 0; k < n; ++k) {
                float v = g_pool[(start + k) % g_pool.size()];
                if (td.name.find("ssm_a") != std::string::npos) {
                    v = fabsf(v) + 0.1f;
                } else if (td.name.find("norm.weight") != std::string::npos) {
                    v = 1.0f + 0.05f * v;
                }
                if (td.type == GGML_TYPE_F32) {
                    ((float *) t->data)[k] = v;
                } else {
                    ((ggml_fp16_t *) t->data)[k] = ggml_fp32_to_fp16(v);
                }
            }
        }
        gguf_add_tensor(out.get(), t);
    }

    const std::string path = std::string("/tmp/test-ling33-main-") + std::to_string((int) getpid()) + "-" + tag + ".gguf";
    GGML_ASSERT(gguf_write_to_file(out.get(), path.c_str(), false));
    return path;
}

static std::string write_ling33_dspark_file(
        const ling33_dims & d,
        const char * tag,
        uint32_t n_swa = 20,
        uint32_t block_size = 5,
        std::vector<int32_t> target_layers = { 1, 2 }) {
    auto gctx = make_ling33_dspark_gguf(d, n_swa, block_size, target_layers);
    // Remove dummy markov_w1 added by make_ling33_dspark_gguf and rebuild full tensor table with data
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), gctx.get());

    const int64_t embd  = d.n_embd;
    const int64_t vocab = d.n_vocab;
    const int64_t heads = d.n_head;
    const int64_t q_rank  = d.q_rank;
    const int64_t kv_rank = d.kv_rank;
    const int64_t nope    = d.qk_nope;
    const int64_t rope    = d.qk_rope;
    const int64_t v_dim   = d.v_dim;
    const int64_t rank    = 32;
    const int64_t n_exp   = d.n_expert;
    const int64_t ff_exp  = d.n_ff_exp;
    const int64_t ff_sh   = d.n_ff_shexp;

    struct tdesc { std::string name; ggml_type type; std::vector<int64_t> ne; };
    std::vector<tdesc> descs = {
        { "fc.weight",               GGML_TYPE_F16, { (int64_t) target_layers.size() * embd, embd } },
        { "enc.output_norm.weight",  GGML_TYPE_F32, { embd } },
        { "output_norm.weight",      GGML_TYPE_F32, { embd } },
        { "markov_w1.weight",        GGML_TYPE_F16, { rank, vocab } },
        { "markov_w2.weight",        GGML_TYPE_F16, { rank, vocab } },
        { "conf_proj.weight",        GGML_TYPE_F32, { embd + rank, 1 } },
        { "conf_proj.bias",          GGML_TYPE_F32, { 1 } },
        { "blk.0.attn_norm.weight",       GGML_TYPE_F32, { embd } },
        { "blk.0.attn_q_a.weight",        GGML_TYPE_F16, { embd, q_rank } },
        { "blk.0.attn_q_a_norm.weight",   GGML_TYPE_F32, { q_rank } },
        { "blk.0.attn_q_b.weight",        GGML_TYPE_F16, { q_rank, heads * (nope + rope) } },
        { "blk.0.attn_kv_a_mqa.weight",   GGML_TYPE_F16, { embd, kv_rank + rope } },
        { "blk.0.attn_kv_a_norm.weight",  GGML_TYPE_F32, { kv_rank } },
        { "blk.0.attn_k_b.weight",        GGML_TYPE_F16, { nope, kv_rank, heads } },
        { "blk.0.attn_v_b.weight",        GGML_TYPE_F16, { kv_rank, v_dim, heads } },
        { "blk.0.attn_gate.weight",       GGML_TYPE_F32, { embd, heads } },
        { "blk.0.attn_output.weight",     GGML_TYPE_F16, { heads * v_dim, embd } },
        { "blk.0.ffn_norm.weight",        GGML_TYPE_F32, { embd } },
        { "blk.0.ffn_gate_inp.weight",    GGML_TYPE_F32, { embd, n_exp } },
        { "blk.0.exp_probs_b.bias",       GGML_TYPE_F32, { n_exp } },
        { "blk.0.ffn_gate_exps.weight",   GGML_TYPE_F16, { embd, ff_exp, n_exp } },
        { "blk.0.ffn_up_exps.weight",     GGML_TYPE_F16, { embd, ff_exp, n_exp } },
        { "blk.0.ffn_down_exps.weight",   GGML_TYPE_F16, { ff_exp, embd, n_exp } },
        { "blk.0.ffn_gate_shexp.weight",  GGML_TYPE_F16, { embd, ff_sh } },
        { "blk.0.ffn_up_shexp.weight",    GGML_TYPE_F16, { embd, ff_sh } },
        { "blk.0.ffn_down_shexp.weight",  GGML_TYPE_F16, { ff_sh, embd } },
    };

    size_t total_mem = 1024 * 1024;
    for (const auto & td : descs) {
        int64_t ne = 1;
        for (int64_t x : td.ne) { ne *= x; }
        total_mem += (size_t) ne * ggml_type_size(td.type) + ggml_tensor_overhead() + 256;
    }
    ggml_init_params gp = { total_mem, nullptr, false };
    ggml_context_ptr ctx_data(ggml_init(gp));
    GGML_ASSERT(ctx_data != nullptr);

    for (const auto & td : descs) {
        ggml_tensor * t = nullptr;
        if (td.ne.size() == 1) {
            t = ggml_new_tensor_1d(ctx_data.get(), td.type, td.ne[0]);
        } else if (td.ne.size() == 2) {
            t = ggml_new_tensor_2d(ctx_data.get(), td.type, td.ne[0], td.ne[1]);
        } else {
            t = ggml_new_tensor_3d(ctx_data.get(), td.type, td.ne[0], td.ne[1], td.ne[2]);
        }
        ggml_set_name(t, td.name.c_str());
        const size_t n = ggml_nelements(t);
        const size_t start = std::hash<std::string>{}(td.name) % g_pool.size();
        for (size_t k = 0; k < n; ++k) {
            float v = g_pool[(start + k) % g_pool.size()];
            if (td.name.find("norm.weight") != std::string::npos) {
                v = 1.0f + 0.05f * v;
            }
            if (td.type == GGML_TYPE_F32) {
                ((float *) t->data)[k] = v;
            } else {
                ((ggml_fp16_t *) t->data)[k] = ggml_fp32_to_fp16(v);
            }
        }
        gguf_add_tensor(out.get(), t);
    }

    const std::string path = std::string("/tmp/test-ling33-dspark-") + std::to_string((int) getpid()) + "-" + tag + ".gguf";
    GGML_ASSERT(gguf_write_to_file(out.get(), path.c_str(), false));
    return path;
}

static llama_model_ptr load_model_file(const std::string & path, const std::vector<ggml_backend_dev_t> & devs) {
    llama_model_params mp = llama_model_default_params();
    std::vector<ggml_backend_dev_t> d = devs;
    d.push_back(nullptr);
    mp.devices = d.data();
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.progress_callback = [](float, void *) { return true; };
    llama_model_ptr m(llama_model_load_from_file(path.c_str(), mp));
    GGML_ASSERT(m != nullptr);
    return m;
}

static llama_model_ptr load_model(gguf_context * gctx, const std::vector<ggml_backend_dev_t> & devs) {
    llama_model_params mp = llama_model_default_params();
    std::vector<ggml_backend_dev_t> d = devs;
    d.push_back(nullptr);
    mp.devices = d.data();
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.progress_callback = [](float, void *) { return true; };
    llama_model_ptr m(llama_model_init_from_user(gctx, fill_tensor_data, nullptr, mp));
    GGML_ASSERT(m != nullptr);
    return m;
}

struct mrope_entry {
    llama_token tok;
    std::array<llama_pos, 4> pos; // [t, y, x, z]
    std::vector<llama_seq_id> seqs;
    bool output = false;
};

static void decode_entries(llama_context * ctx, const std::vector<mrope_entry> & entries) {
    llama_batch_ext_ptr b(llama_batch_ext_init(ctx));
    for (const auto & e : entries) {
        int32_t idx = llama_batch_ext_add_token(b.get(), e.seqs[0], e.tok);
        GGML_ASSERT(idx >= 0);
        for (size_t s = 1; s < e.seqs.size(); ++s) {
            GGML_ASSERT(llama_batch_ext_add_seq(b.get(), idx, e.seqs[s]));
        }
        llama_batch_ext_set_pos(b.get(), idx, e.pos.data());
        if (e.output) {
            llama_batch_ext_set_output_logits(b.get(), idx, true);
        }
    }
    const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get());
    GGML_ASSERT(rc == 0);
}

static std::vector<float> get_logits_vec(llama_context * ctx, int32_t idx, uint32_t n_vocab) {
    const float * p = llama_get_logits_ith(ctx, idx);
    GGML_ASSERT(p != nullptr);
    return std::vector<float>(p, p + n_vocab);
}

static std::array<llama_pos, 4> text_pos(llama_pos p) {
    return { p, p, p, 0 };
}

static std::array<llama_pos, 4> ling3vl_img_pos(llama_pos pos_0, int nx, int ny, int i) {
    const llama_pos x = pos_0 + (i % nx) - (nx - 1) / 2;
    const llama_pos y = pos_0 + (i / nx) - (ny - 1) / 2;
    return { pos_0, y, x, 0 };
}

// Test 1: overlapping unified KV pools (st.overlapping == true), 0-pool bystander seq,
// negative M-RoPE coordinates, sparse pruning past top_k, and dirty-cache recovery.
static void test_overlapping_and_recovery(const std::vector<ggml_backend_dev_t> & devs, const char * dev_name) {
    printf("[TEST 1] overlapping unified KV + dirty recovery (%s)...\n", dev_name);
    ling33_dims d;
    d.idx_top_k = 12; // 3 pools of 4 -> sequence lengths > 12 force real sparse pruning
    auto gctx = make_ling33_gguf(d);
    auto model = load_model(gctx.get(), devs);

    auto make_ctx = [&](uint32_t n_seq_max, bool unified) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 32;
        cp.n_seq_max       = n_seq_max;
        cp.kv_unified      = unified;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        llama_context_ptr c(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    auto ctx_ov   = make_ctx(3, true);
    auto ctx_ref0 = make_ctx(1, false);
    auto ctx_ref1 = make_ctx(1, false);

    // Step A: Seq 0 and Seq 1 independently decode identical 3-token prefixes into distinct cells
    // [c0,c1,c2] and [c3,c4,c5] (giving identical KDA states), then share cell c6 at pos=3.
    // Pool 0 of Seq 0 = [c0,c1,c2,c6] and Pool 0 of Seq 1 = [c3,c4,c5,c6] share rep cell c6
    // with distinct members -> forces st.overlapping == true in llama_memory_hybrid_idx!
    std::vector<mrope_entry> seq0_prefix = {
        { 1, text_pos(0), {0}, false },
        { 2, text_pos(1), {0}, false },
        { 3, text_pos(2), {0}, false },
    };
    std::vector<mrope_entry> seq1_prefix = {
        { 1, text_pos(0), {1}, false },
        { 2, text_pos(1), {1}, false },
        { 3, text_pos(2), {1}, false },
    };
    decode_entries(ctx_ov.get(), seq0_prefix);
    decode_entries(ctx_ov.get(), seq1_prefix);
    decode_entries(ctx_ref0.get(), seq0_prefix);
    decode_entries(ctx_ref1.get(), seq0_prefix);

    // Shared cell at pos=3 (completes overlapping pools with identical rep cell!)
    decode_entries(ctx_ov.get(), { { 20, text_pos(3), {0, 1}, false } });
    decode_entries(ctx_ref0.get(), { { 20, text_pos(3), {0}, false } });
    decode_entries(ctx_ref1.get(), { { 20, text_pos(3), {0}, false } });

    // Bystander Seq 2 with 0 complete pools while Seq 0 & Seq 1 overlap (st.overlapping && n_pool_ub == 0)
    decode_entries(ctx_ov.get(), {
        { 30, text_pos(0), {2}, false },
        { 31, text_pos(1), {2}, true  },
    });

    // Now add a 12-token negative-coord M-RoPE image (nx=6, ny=2 at pos=1? No, pos=4 -> x in [2..7];
    // use nx=11, ny=1 at pos=4 -> x in [-1, 0, ..., 9] -> genuinely negative x!) to Seq 0,
    // and 12 text tokens to Seq 1, pushing both past indexer_top_k=12 while overlapping!
    std::vector<mrope_entry> s0_more_ov, s0_more_ref;
    for (int i = 0; i < 11; ++i) {
        auto p = ling3vl_img_pos(4, 11, 1, i);
        s0_more_ov.push_back({ (llama_token)(40 + i), p, {0}, false });
        s0_more_ref.push_back({ (llama_token)(40 + i), p, {0}, false });
    }
    s0_more_ov.push_back({ 55, text_pos(5), {0}, true });
    s0_more_ref.push_back({ 55, text_pos(5), {0}, true });

    std::vector<mrope_entry> s1_more_ov, s1_more_ref;
    for (int i = 0; i < 12; ++i) {
        bool out = (i == 11);
        s1_more_ov.push_back({ (llama_token)(21 + i), text_pos(4 + i), {1}, out });
        s1_more_ref.push_back({ (llama_token)(21 + i), text_pos(4 + i), {0}, out });
    }

    decode_entries(ctx_ov.get(), s0_more_ov);
    decode_entries(ctx_ref0.get(), s0_more_ref);
    const auto l0_ov  = get_logits_vec(ctx_ov.get(),   (int32_t) s0_more_ov.size() - 1,  d.n_vocab);
    const auto l0_ref = get_logits_vec(ctx_ref0.get(), (int32_t) s0_more_ref.size() - 1, d.n_vocab);
    const double nmse0 = calc_nmse(l0_ref, l0_ov);
    printf("  overlapping Seq 0 (img neg-x, n_tok=16 > top_k=12) NMSE = %.3e\n", nmse0);
    GGML_ASSERT(nmse0 < 1e-5);

    decode_entries(ctx_ov.get(), s1_more_ov);
    decode_entries(ctx_ref1.get(), s1_more_ref);
    const auto l1_ov  = get_logits_vec(ctx_ov.get(),   (int32_t) s1_more_ov.size() - 1,  d.n_vocab);
    const auto l1_ref = get_logits_vec(ctx_ref1.get(), (int32_t) s1_more_ref.size() - 1, d.n_vocab);
    const double nmse1 = calc_nmse(l1_ref, l1_ov);
    printf("  overlapping Seq 1 (text, n_tok=16 > top_k=12) NMSE = %.3e\n", nmse1);
    GGML_ASSERT(nmse1 < 1e-5);

    // Step B: Remove Seq 1 -> overlap ends (st.overlapping transitions true -> false,
    // triggering ling_kpool_cache_dirty full re-pool recovery!). Decode 8 more tokens on Seq 0.
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_ov.get()), 1, -1, -1));
    for (int step = 0; step < 8; ++step) {
        mrope_entry e0{ (llama_token)(5 + step), text_pos(6 + step), {0}, true };
        decode_entries(ctx_ov.get(), { e0 });
        decode_entries(ctx_ref0.get(), { e0 });
        const auto lo = get_logits_vec(ctx_ov.get(), 0, d.n_vocab);
        const auto lr = get_logits_vec(ctx_ref0.get(), 0, d.n_vocab);
        const double nmse = calc_nmse(lr, lo);
        if (step == 0 || step == 7) {
            printf("  post-overlap recovery step %d NMSE = %.3e\n", step, nmse);
        }
        GGML_ASSERT(nmse < 1e-5);
    }
    printf("  [PASS] test_overlapping_and_recovery (%s)\n", dev_name);
}

// Test 2: Multi-ubatch equal-position negative M-RoPE image prefill + cell_order state
// save/restore (host cross-slot + ON_DEVICE) + corrupt state version rejection.
static void test_image_multi_ubatch_and_state_roundtrip(const std::vector<ggml_backend_dev_t> & devs, const char * dev_name) {
    printf("[TEST 2] multi-ubatch image + state roundtrip + version rejection (%s)...\n", dev_name);
    ling33_dims d;
    d.idx_top_k = 12;
    auto gctx = make_ling33_gguf(d);
    auto model = load_model(gctx.get(), devs);

    auto make_ctx = [&](uint32_t n_ubatch, uint32_t n_seq_max, bool unified) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = n_ubatch;
        cp.n_seq_max       = n_seq_max;
        cp.kv_unified      = unified;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        llama_context_ptr c(llama_init_from_model(model.get(), cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    // Single-ubatch reference vs multi-ubatch (n_ubatch=8 splits 16-token image into 2 ubatches!)
    auto ctx_single = make_ctx(64, 1, false);
    auto ctx_multi  = make_ctx(8,  2, true);

    std::vector<mrope_entry> prompt;
    prompt.push_back({ 1, text_pos(0), {0}, false });
    // 16 image tokens all at pos_0=1, nx=4, ny=4 -> x,y in [0,1,2,3];
    // Wait: use pos_0=0? Text token is at 0, so put nx=6, ny=3 at pos_0=1 -> x in [-1,0,1,2,3,4], y in [0,1,2]!
    for (int i = 0; i < 18; ++i) {
        prompt.push_back({ (llama_token)(10 + (i % 40)), ling3vl_img_pos(1, 6, 3, i), {0}, false });
    }
    prompt.push_back({ 2, text_pos(2), {0}, true });

    decode_entries(ctx_single.get(), prompt);
    decode_entries(ctx_multi.get(), prompt);

    const auto l_single = get_logits_vec(ctx_single.get(), (int32_t) prompt.size() - 1, d.n_vocab);
    const auto l_multi  = get_logits_vec(ctx_multi.get(),  (int32_t) prompt.size() - 1, d.n_vocab);
    const double nmse_ub = calc_nmse(l_single, l_multi);
    printf("  multi-ubatch (n_ubatch=8) vs single-ubatch image NMSE = %.3e\n", nmse_ub);
    GGML_ASSERT(nmse_ub < 1e-5);

    // Save Seq 0 state to host buffer
    const size_t sz_est = llama_state_seq_get_size(ctx_multi.get(), 0);
    GGML_ASSERT(sz_est > 0);
    std::vector<uint8_t> buf(sz_est);
    const size_t sz_wr = llama_state_seq_get_data(ctx_multi.get(), buf.data(), buf.size(), 0);
    GGML_ASSERT(sz_wr == sz_est);

    // Restore into Seq 1 (cross-slot restore!)
    const size_t sz_rd = llama_state_seq_set_data(ctx_multi.get(), buf.data(), buf.size(), 1);
    GGML_ASSERT(sz_rd == sz_wr);

    // Decode 6 more tokens on both Seq 0 and Seq 1 and compare exact parity
    for (int step = 0; step < 6; ++step) {
        decode_entries(ctx_multi.get(), {
            { (llama_token)(20 + step), text_pos(3 + step), {0}, true },
            { (llama_token)(20 + step), text_pos(3 + step), {1}, true },
        });
        const auto l0 = get_logits_vec(ctx_multi.get(), 0, d.n_vocab);
        const auto l1 = get_logits_vec(ctx_multi.get(), 1, d.n_vocab);
        const float max_abs = calc_max_abs(l0, l1);
        if (step == 0 || step == 5) {
            printf("  cross-slot state restore step %d max_abs = %.3e\n", step, max_abs);
        }
        GGML_ASSERT(max_abs < 1e-4f);
    }

    // ON_DEVICE state save/restore
    const size_t dev_est = llama_state_seq_get_size_ext(ctx_multi.get(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    GGML_ASSERT(dev_est > 0);
    std::vector<uint8_t> dev_buf(dev_est);
    const size_t dev_wr = llama_state_seq_get_data_ext(ctx_multi.get(), dev_buf.data(), dev_buf.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    GGML_ASSERT(dev_wr == dev_est);
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_multi.get()), 0, -1, -1));
    const size_t dev_rd = llama_state_seq_set_data_ext(ctx_multi.get(), dev_buf.data(), dev_buf.size(), 0, LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    GGML_ASSERT(dev_rd == dev_wr);
    decode_entries(ctx_multi.get(), {
        { 33, text_pos(9), {0}, true },
        { 33, text_pos(9), {1}, true },
    });
    const float dev_max = calc_max_abs(get_logits_vec(ctx_multi.get(), 0, d.n_vocab),
                                       get_logits_vec(ctx_multi.get(), 1, d.n_vocab));
    printf("  ON_DEVICE restore max_abs = %.3e\n", dev_max);
    GGML_ASSERT(dev_max < 1e-4f);

    // Corrupt the LING_VL_KPOOL_STATE_VERSION header (0x4c330001) and verify clean rejection
    const uint32_t expected_ver = 0x4c330001u;
    size_t ver_off = SIZE_MAX;
    for (size_t off = 0; off + 4 <= buf.size(); ++off) {
        uint32_t v;
        std::memcpy(&v, buf.data() + off, 4);
        if (v == expected_ver) {
            ver_off = off;
            break;
        }
    }
    GGML_ASSERT(ver_off != SIZE_MAX);
    std::vector<uint8_t> bad_buf = buf;
    const uint32_t wrong_ver = 0x4c330002u; // text version into VL model
    std::memcpy(bad_buf.data() + ver_off, &wrong_ver, 4);
    const size_t bad_rd = llama_state_seq_set_data(ctx_multi.get(), bad_buf.data(), bad_buf.size(), 1);
    GGML_ASSERT(bad_rd == 0);
    printf("  [PASS] test_image_multi_ubatch_and_state_roundtrip (%s)\n", dev_name);
}

// Test 3: Speculative rollback across pool boundaries + CPU vs Metal parity past top_k + Q8_0 / Turbo4 KV
static void test_rollback_and_cpu_metal_parity(const std::vector<ggml_backend_dev_t> & gpu_devs) {
    printf("[TEST 3] rollback + CPU vs Metal parity + Q8_0/Turbo4 KV...\n");
    ling33_dims d;
    d.idx_top_k = 12;
    auto gctx = make_ling33_gguf(d);

    auto m_cpu = load_model(gctx.get(), { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) });
    auto m_gpu = gpu_devs.empty() ? nullptr : load_model(gctx.get(), gpu_devs);

    auto make_ctx = [&](llama_model * m, ggml_type kv_type) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = 256;
        cp.n_batch         = 64;
        cp.n_ubatch        = 16;
        cp.n_seq_max       = 1;
        cp.n_rs_seq        = 8;
        cp.type_k          = kv_type;
        cp.type_v          = kv_type;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        llama_context_ptr c(llama_init_from_model(m, cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    std::vector<mrope_entry> prefix;
    prefix.push_back({ 1, text_pos(0), {0}, false });
    for (int i = 0; i < 14; ++i) {
        prefix.push_back({ (llama_token)(5 + i), ling3vl_img_pos(1, 7, 2, i), {0}, false });
    }
    prefix.push_back({ 2, text_pos(2), {0}, false });
    prefix.push_back({ 3, text_pos(3), {0}, true  });

    // Rollback test on GPU (or CPU if no GPU)
    llama_model * m_rb = m_gpu ? m_gpu.get() : m_cpu.get();
    auto ctx_rb    = make_ctx(m_rb, GGML_TYPE_F16);
    auto ctx_clean = make_ctx(m_rb, GGML_TYPE_F16);
    decode_entries(ctx_rb.get(), prefix);
    decode_entries(ctx_clean.get(), prefix);

    // Decode 6 speculative tokens (crosses pool boundary), then roll back last 4
    std::vector<mrope_entry> draft_bad;
    for (int i = 0; i < 6; ++i) {
        draft_bad.push_back({ (llama_token)(50 + i), text_pos(4 + i), {0}, false });
    }
    decode_entries(ctx_rb.get(), draft_bad);
    GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_rb.get()), 0, 6, -1));

    // Keep positions 4, 5 on clean context too, then decode 4 replacement tokens at 6..9 on both
    decode_entries(ctx_clean.get(), {
        { 50, text_pos(4), {0}, false },
        { 51, text_pos(5), {0}, false },
    });
    std::vector<mrope_entry> repl = {
        { 40, text_pos(6), {0}, false },
        { 41, text_pos(7), {0}, false },
        { 42, text_pos(8), {0}, false },
        { 43, text_pos(9), {0}, true  },
    };
    decode_entries(ctx_rb.get(), repl);
    decode_entries(ctx_clean.get(), repl);
    const double nmse_rb = calc_nmse(
        get_logits_vec(ctx_clean.get(), 3, d.n_vocab),
        get_logits_vec(ctx_rb.get(), 3, d.n_vocab));
    printf("  rollback across pool boundary NMSE = %.3e\n", nmse_rb);
    GGML_ASSERT(nmse_rb < 1e-5);

    if (m_gpu) {
        auto ctx_cpu_f16 = make_ctx(m_cpu.get(), GGML_TYPE_F16);
        auto ctx_gpu_f16 = make_ctx(m_gpu.get(), GGML_TYPE_F16);
        auto ctx_gpu_q8  = make_ctx(m_gpu.get(), GGML_TYPE_Q8_0);
        auto ctx_cpu_t4  = make_ctx(m_cpu.get(), GGML_TYPE_TURBO4_0);
        auto ctx_gpu_t4  = make_ctx(m_gpu.get(), GGML_TYPE_TURBO4_0);

        decode_entries(ctx_cpu_f16.get(), prefix);
        decode_entries(ctx_gpu_f16.get(), prefix);
        decode_entries(ctx_gpu_q8.get(),  prefix);
        decode_entries(ctx_cpu_t4.get(),  prefix);
        decode_entries(ctx_gpu_t4.get(),  prefix);

        const auto lc_f16 = get_logits_vec(ctx_cpu_f16.get(), (int32_t) prefix.size() - 1, d.n_vocab);
        const auto lg_f16 = get_logits_vec(ctx_gpu_f16.get(), (int32_t) prefix.size() - 1, d.n_vocab);
        const auto lg_q8  = get_logits_vec(ctx_gpu_q8.get(),  (int32_t) prefix.size() - 1, d.n_vocab);
        const auto lc_t4  = get_logits_vec(ctx_cpu_t4.get(),  (int32_t) prefix.size() - 1, d.n_vocab);
        const auto lg_t4  = get_logits_vec(ctx_gpu_t4.get(),  (int32_t) prefix.size() - 1, d.n_vocab);

        const double nmse_f16 = calc_nmse(lc_f16, lg_f16);
        const double nmse_q8  = calc_nmse(lg_f16, lg_q8);
        const double nmse_t4_cg = calc_nmse(lc_t4, lg_t4);
        const double nmse_t4_f16 = calc_nmse(lc_f16, lg_t4);
        printf("  CPU vs GPU F16 NMSE = %.3e | GPU Q8_0 vs F16 = %.3e | CPU vs GPU Turbo4 = %.3e | Turbo4 vs F16 = %.3e\n",
                nmse_f16, nmse_q8, nmse_t4_cg, nmse_t4_f16);
        GGML_ASSERT(nmse_f16 < 1e-5);
        GGML_ASSERT(nmse_q8 < 1e-3);
        GGML_ASSERT(nmse_t4_cg < 1e-4);
        GGML_ASSERT(nmse_t4_f16 < 5e-2);
    }
    printf("  [PASS] test_rollback_and_cpu_metal_parity\n");
}

// Test 4: Ling3 DSpark negative target validations + multi-batch pinned image > n_swa +
// multi-slot draft_ling_mla (heterogeneous n_max, p_min > 0, blocks_per_batch=1, Q8_0 k_rotated).
static void test_dspark_validation_and_runtime(const std::vector<ggml_backend_dev_t> & devs, const char * dev_name) {
    printf("[TEST 4] Ling3 DSpark target validation + row-SWA image + multi-slot runtime (%s)...\n", dev_name);
    ling33_dims d;
    auto g_tgt = make_ling33_gguf(d);
    auto m_tgt = load_model(g_tgt.get(), devs);

    llama_context_params cp_tgt = llama_context_default_params();
    cp_tgt.n_ctx           = 256;
    cp_tgt.n_batch         = 64;
    cp_tgt.n_ubatch        = 32;
    cp_tgt.n_seq_max       = 2;
    cp_tgt.kv_unified      = true;
    cp_tgt.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp_tgt.n_threads       = 4;
    cp_tgt.n_threads_batch = 4;
    llama_context_ptr ctx_tgt(llama_init_from_model(m_tgt.get(), cp_tgt));
    GGML_ASSERT(ctx_tgt != nullptr);

    const scoped_temp_file f_dft(write_ling33_dspark_file(d, "ok", /* n_swa */ 20, /* block_size */ 5, /* target_layers */ { 1, 2 }));
    auto m_dft = load_model_file(f_dft.path, devs);

    // Negative 1: missing ctx_other -> must fail
    {
        llama_context_params cp = cp_tgt;
        cp.ctx_other = nullptr;
        llama_context * bad = llama_init_from_model(m_dft.get(), cp);
        GGML_ASSERT(bad == nullptr);
    }

    // Negative 2: non-BailingMoE3 target -> must fail
    {
        auto g_llama = make_llama_gguf(d.n_vocab, d.n_embd);
        auto m_llama = load_model(g_llama.get(), devs);
        llama_context_ptr ctx_llama(llama_init_from_model(m_llama.get(), cp_tgt));
        GGML_ASSERT(ctx_llama != nullptr);

        llama_context_params cp = cp_tgt;
        cp.ctx_other = ctx_llama.get();
        llama_context * bad = llama_init_from_model(m_dft.get(), cp);
        GGML_ASSERT(bad == nullptr);
    }

    // Negative 3: vocab mismatch -> must fail
    {
        ling33_dims d_bad = d;
        d_bad.n_vocab = d.n_vocab + 16;
        const scoped_temp_file f_bad(write_ling33_dspark_file(d_bad, "badvocab"));
        auto m_bad = load_model_file(f_bad.path, devs);
        llama_context_params cp = cp_tgt;
        cp.ctx_other = ctx_tgt.get();
        llama_context * bad = llama_init_from_model(m_bad.get(), cp);
        GGML_ASSERT(bad == nullptr);
    }

    // Negative 4: M-RoPE section mismatch -> must fail
    {
        ling33_dims d_bad = d;
        d_bad.mrope_sections = { 4, 14, 14, 0 };
        const scoped_temp_file f_bad(write_ling33_dspark_file(d_bad, "badmrope"));
        auto m_bad = load_model_file(f_bad.path, devs);
        llama_context_params cp = cp_tgt;
        cp.ctx_other = ctx_tgt.get();
        llama_context * bad = llama_init_from_model(m_bad.get(), cp);
        GGML_ASSERT(bad == nullptr);
    }

    // Negative 5: out-of-range target layer id -> must fail
    {
        const scoped_temp_file f_bad(write_ling33_dspark_file(d, "badlayer", 20, 5, { 1, 5 }));
        auto m_bad = load_model_file(f_bad.path, devs);
        llama_context_params cp = cp_tgt;
        cp.ctx_other = ctx_tgt.get();
        llama_context * bad = llama_init_from_model(m_bad.get(), cp);
        GGML_ASSERT(bad == nullptr);
    }
    printf("  all 5 negative target validation checks rejected cleanly\n");

    // Runtime test: F16, p_min > 0, Q8_0 (k_rotated == true, blocks_per_batch == 1), and Turbo4 draft KV
    struct rt_case {
        const char * label;
        ggml_type    dft_kv;
        uint32_t     dft_ubatch;
        float        p_min;
        bool         swa_full;
    };
    const std::vector<rt_case> cases = {
        { "F16 ub=16 p_min=0.0",     GGML_TYPE_F16,      16, 0.0f, true  },
        { "F16 ub=16 p_min=0.5",     GGML_TYPE_F16,      16, 0.5f, false },
        { "Q8_0 ub=5 p_min=0.0",     GGML_TYPE_Q8_0,      5, 0.0f, false },
        { "Turbo4 ub=16 p_min=0.0",  GGML_TYPE_TURBO4_0, 16, 0.0f, false },
    };

    for (const auto & tc : cases) {
        llama_memory_clear(llama_get_memory(ctx_tgt.get()), true);

        llama_context_params cp_dft = llama_context_default_params();
        cp_dft.n_ctx                 = 256;
        cp_dft.n_batch               = 32;
        cp_dft.n_ubatch              = tc.dft_ubatch;
        cp_dft.n_seq_max             = 2;
        cp_dft.kv_unified            = true;
        cp_dft.swa_full              = tc.swa_full;
        cp_dft.type_k                = tc.dft_kv;
        cp_dft.type_v                = tc.dft_kv;
        cp_dft.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp_dft.n_threads             = 4;
        cp_dft.n_threads_batch       = 4;
        cp_dft.ctx_other             = ctx_tgt.get();
        cp_dft.n_outputs_max         = 2 * 6;
        cp_dft.n_outputs_max_per_seq = 6;

        llama_context_ptr ctx_dft(llama_init_from_model(m_dft.get(), cp_dft));
        GGML_ASSERT(ctx_dft != nullptr);

        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sparams.draft.ctx_tgt = ctx_tgt.get();
        sparams.draft.ctx_dft = ctx_dft.get();
        sparams.draft.n_max   = 5;
        sparams.draft.n_min   = 0;
        sparams.draft.p_min   = tc.p_min;

        common_speculative_ptr spec(common_speculative_init(sparams, 2));
        GGML_ASSERT(spec != nullptr);

        // Inject a 28-token image at SINGLE temporal position pos=1 (EXCEEDS n_swa=20!)
        // split across TWO separate target batches of 14 tokens each, on BOTH seq 0 and seq 1!
        // This tests row-based SWA eviction inside a single pinned temporal position and
        // multi-batch image injection via common_speculative_process.
        std::vector<float> img_embd(14 * d.n_embd, 0.05f);
        for (size_t k = 0; k < img_embd.size(); ++k) {
            img_embd[k] = g_pool[k % 1024];
        }

        // Token 0 (pos=0) for both seqs
        {
            common_batch cb(ctx_tgt.get());
            cb.add(1, 0, 0, false);
            cb.add(2, 0, 1, false);
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, cb.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), cb));
        }

        // Two batches of 14 image embeddings each (28 total at pos_0=1, nx=7, ny=4 -> negative x and y!)
        for (int half = 0; half < 2; ++half) {
            for (llama_seq_id sid = 0; sid < 2; ++sid) {
                common_batch cb(ctx_tgt.get());
                for (int j = 0; j < 14; ++j) {
                    const int i = half * 14 + j;
                    auto p = ling3vl_img_pos(1, 7, 4, i);
                    cb.add_embd({ img_embd.data() + (size_t) j * d.n_embd, 1, d.n_embd }, p.data(), sid, false);
                }
                GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, cb.get()) == 0);
                GGML_ASSERT(common_speculative_process(spec.get(), cb));
            }
        }

        // Trailing text tokens at pos=2, 3 (newline + prompt) for both seqs
        {
            common_batch cb(ctx_tgt.get());
            cb.add(3, 2, 0, false);
            cb.add(4, 3, 0, true);
            cb.add(5, 2, 1, false);
            cb.add(6, 3, 1, true);
            GGML_ASSERT(llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, cb.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), cb));
        }

        // Draft simultaneously for both slots with heterogeneous n_max (slot 0: 2 < block_size, slot 1: 5)
        llama_tokens p0 = { 1, 3, 4 };
        llama_tokens p1 = { 2, 5, 6 };
        llama_tokens d0, d1;
        auto & dp0 = common_speculative_get_draft_params(spec.get(), 0);
        dp0.drafting = true;
        dp0.n_max    = 2;
        dp0.pos0     = 4;
        dp0.id_last  = 4;
        dp0.prompt   = &p0;
        dp0.result   = &d0;

        auto & dp1 = common_speculative_get_draft_params(spec.get(), 1);
        dp1.drafting = true;
        dp1.n_max    = 5;
        dp1.pos0     = 4;
        dp1.id_last  = 6;
        dp1.prompt   = &p1;
        dp1.result   = &d1;

        common_speculative_draft(spec.get());
        if (tc.p_min == 0.0f) {
            GGML_ASSERT(d0.size() == 2);
            GGML_ASSERT(d1.size() == 5);
        } else {
            GGML_ASSERT(d0.size() <= 2);
            GGML_ASSERT(d1.size() <= 5);
        }
        printf("  DSpark [%s]: drafted slot0=%zu slot1=%zu OK\n", tc.label, d0.size(), d1.size());
    }

    // Compact SWA ring-eviction test inside a single pinned image:
    // swa_full = false with n_swa = 20 -> size_swa = 256 cells, while target has n_ctx = 512.
    // Inject a 300-token single pinned image (nx=20, ny=15, all at pos_0=1) in 10 chunks of 30,
    // forcing llama_kv_cache::find_slot to wrap around and evict earlier rows at the SAME pos_0=1!
    {
        llama_context_params cp_big = cp_tgt;
        cp_big.n_ctx     = 512;
        cp_big.n_seq_max = 1;
        cp_big.n_batch   = 64;
        cp_big.n_ubatch  = 32;
        llama_context_ptr ctx_big(llama_init_from_model(m_tgt.get(), cp_big));
        GGML_ASSERT(ctx_big != nullptr);

        llama_context_params cp_dft = llama_context_default_params();
        cp_dft.n_ctx                 = 512;
        cp_dft.n_batch               = 64;
        cp_dft.n_ubatch              = 32;
        cp_dft.n_seq_max             = 1;
        cp_dft.kv_unified            = true;
        cp_dft.swa_full              = false; // compact SWA ring: 256 cells < 300 image rows!
        cp_dft.type_k                = GGML_TYPE_F16;
        cp_dft.type_v                = GGML_TYPE_F16;
        cp_dft.flash_attn_type       = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp_dft.n_threads             = 4;
        cp_dft.n_threads_batch       = 4;
        cp_dft.ctx_other             = ctx_big.get();
        cp_dft.n_outputs_max         = 6;
        cp_dft.n_outputs_max_per_seq = 6;

        llama_context_ptr ctx_dft(llama_init_from_model(m_dft.get(), cp_dft));
        GGML_ASSERT(ctx_dft != nullptr);

        common_params_speculative sparams;
        sparams.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK };
        sparams.draft.ctx_tgt = ctx_big.get();
        sparams.draft.ctx_dft = ctx_dft.get();
        sparams.draft.n_max   = 5;
        sparams.draft.n_min   = 0;
        sparams.draft.p_min   = 0.0f;

        common_speculative_ptr spec(common_speculative_init(sparams, 1));
        GGML_ASSERT(spec != nullptr);

        {
            common_batch cb(ctx_big.get());
            cb.add(1, 0, 0, false);
            GGML_ASSERT(llama_process(ctx_big.get(), LLAMA_PROCESS_TYPE_DECODE, cb.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), cb));
        }

        std::vector<float> chunk_embd(30 * d.n_embd);
        for (size_t k = 0; k < chunk_embd.size(); ++k) {
            chunk_embd[k] = g_pool[(k + 17) % 2048];
        }
        for (int chunk = 0; chunk < 10; ++chunk) {
            common_batch cb(ctx_big.get());
            for (int j = 0; j < 30; ++j) {
                const int i = chunk * 30 + j;
                auto p = ling3vl_img_pos(1, 20, 15, i);
                cb.add_embd({ chunk_embd.data() + (size_t) j * d.n_embd, 1, d.n_embd }, p.data(), 0, false);
            }
            GGML_ASSERT(llama_process(ctx_big.get(), LLAMA_PROCESS_TYPE_DECODE, cb.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), cb));
        }

        {
            common_batch cb(ctx_big.get());
            cb.add(3, 2, 0, false);
            cb.add(4, 3, 0, true);
            GGML_ASSERT(llama_process(ctx_big.get(), LLAMA_PROCESS_TYPE_DECODE, cb.get()) == 0);
            GGML_ASSERT(common_speculative_process(spec.get(), cb));
        }

        llama_tokens prompt = { 1, 3, 4 };
        llama_tokens drafted;
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 5;
        dp.pos0     = 4;
        dp.id_last  = 4;
        dp.prompt   = &prompt;
        dp.result   = &drafted;
        common_speculative_draft(spec.get());
        GGML_ASSERT(drafted.size() == 5);
        printf("  DSpark compact SWA wrap-around eviction (300 pinned img rows > 256 ring): drafted=%zu OK\n", drafted.size());
    }

    printf("  [PASS] test_dspark_validation_and_runtime (%s)\n", dev_name);
}

// Test 5: common_fit_params (--fit on) with Ling3 DSpark extra model measures extra memory
// cleanly via temporary no_alloc ctx_other instead of failing with "dflash requires ctx_other".
static void test_fit_with_dspark(const std::vector<ggml_backend_dev_t> & devs, const char * dev_name) {
    printf("[TEST 5] common_fit_params with Ling3 DSpark extra model (%s)...\n", dev_name);
    ling33_dims d;
    const scoped_temp_file f_main(write_ling33_main_file(d, "fit"));
    const scoped_temp_file f_dft(write_ling33_dspark_file(d, "fit", /* n_swa */ 20, /* block_size */ 5, /* target_layers */ { 1, 2 }));

    std::vector<ggml_backend_dev_t> dev_list = devs;
    dev_list.push_back(nullptr);

    llama_model_params mparams = llama_model_default_params();
    mparams.devices    = dev_list.data();
    mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 256;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 32;
    cparams.n_seq_max       = 2;
    cparams.kv_unified      = true;
    cparams.swa_full        = false;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_model_params mparams_dft = mparams;
    llama_context_params cparams_dft = cparams;
    cparams_dft.ctx_other = nullptr;
    cparams_dft.n_outputs_max = 12;
    cparams_dft.n_outputs_max_per_seq = 6;

    const common_fit_extra_model extra = {
        /*.paths_model  =*/ { f_dft.path },
        /*.mparams      =*/ &mparams_dft,
        /*.cparams      =*/ &cparams_dft,
        /*.shares_model =*/ false,
    };

    std::vector<float> tensor_split(llama_max_devices(), 0.0f);
    std::vector<llama_model_tensor_buft_override> tbos(llama_max_tensor_buft_overrides(), { nullptr, nullptr });
    std::vector<size_t> margins(llama_max_devices(), 64ull * 1024 * 1024);

    g_captured_logs.clear();
    g_capture_logs = true;
    const common_params_fit_status status = common_fit_params(
            { f_main.path }, &mparams, &cparams,
            tensor_split.data(), tbos.data(), margins.data(),
            /* n_ctx_min */ 128, &extra, GGML_LOG_LEVEL_WARN,
            /* fit_target_explicit */ true, /* n_ubatch_explicit */ true);
    g_capture_logs = false;

    GGML_ASSERT(status == COMMON_PARAMS_FIT_STATUS_SUCCESS);
    GGML_ASSERT(cparams_dft.ctx_other == nullptr);
    GGML_ASSERT(g_captured_logs.find("requires ctx_other") == std::string::npos);
    GGML_ASSERT(g_captured_logs.find("failed to measure the memory of the extra model") == std::string::npos);

    // Negative check: mismatched DSpark vocab triggers Ling target validation via no_alloc ctx_other
    // (proving ctx_other was actually wired into extra measurement) while fit still succeeds gracefully.
    {
        ling33_dims d_bad = d;
        d_bad.n_vocab = d.n_vocab + 16;
        const scoped_temp_file f_bad(write_ling33_dspark_file(d_bad, "fit-badvocab"));
        const common_fit_extra_model extra_bad = {
            /*.paths_model  =*/ { f_bad.path },
            /*.mparams      =*/ &mparams_dft,
            /*.cparams      =*/ &cparams_dft,
            /*.shares_model =*/ false,
        };
        g_captured_logs.clear();
        g_capture_logs = true;
        const common_params_fit_status status_bad = common_fit_params(
                { f_main.path }, &mparams, &cparams,
                tensor_split.data(), tbos.data(), margins.data(),
                /* n_ctx_min */ 128, &extra_bad, GGML_LOG_LEVEL_WARN,
                /* fit_target_explicit */ true, /* n_ubatch_explicit */ true);
        g_capture_logs = false;
        GGML_ASSERT(status_bad == COMMON_PARAMS_FIT_STATUS_SUCCESS);
        GGML_ASSERT(g_captured_logs.find("requires ctx_other") == std::string::npos);
        GGML_ASSERT(g_captured_logs.find("Ling DSpark requires a BailingMoE3 target") != std::string::npos);
    }

    printf("  common_fit_params status=SUCCESS, extra DSpark measured cleanly (0 ctx_other warnings)\n");
    printf("  [PASS] test_fit_with_dspark (%s)\n", dev_name);
}

// Test 6: 4-die TP4 (-sm tensor) parity vs CPU ground truth for Ling-3.3-flash CSA + KDA + M-RoPE,
// covering full-GPU TP4, partial-CPU MoE (-ncmoe / tensor override), rs_replay=true rollback,
// and past-indexer_top_k sparse selection.
static void test_tp4_meta_parity(const std::vector<ggml_backend_dev_t> & all_gpu_devs) {
    if (all_gpu_devs.size() < 2) {
        printf("[TEST 6] TP4 Meta parity skipped (need >= 2 GPU devices, found %zu)\n", all_gpu_devs.size());
        return;
    }
    printf("[TEST 6] Ling-3.3-flash -sm tensor (%zu-die Meta) parity vs CPU...\n", all_gpu_devs.size());

    ling33_dims d;
    d.n_head       = 8; // >= 2 heads/die across 4 dies
    d.head_dim_kda = 128;
    d.n_embd       = 256;
    d.n_ff         = 256;
    d.n_ff_exp     = 256;
    d.n_ff_shexp   = 256;
    d.n_expert     = 8;
    d.n_expert_used = 2;
    d.n_layer      = 2; // layer 0: KDA dense, layer 1: CSA MLA MoE
    d.idx_top_k    = 12;
    const scoped_temp_file f_main(write_ling33_main_file(d, "tp4-main"));

    const std::vector<ggml_backend_dev_t> cpu_devs = {
        ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)
    };
    llama_model_params mp_cpu = llama_model_default_params();
    mp_cpu.n_gpu_layers = 0;
    std::vector<ggml_backend_dev_t> cpu_devs_z = { cpu_devs[0], nullptr };
    mp_cpu.devices = cpu_devs_z.data();
    llama_model_ptr m_cpu(llama_model_load_from_file(f_main.path.c_str(), mp_cpu));
    GGML_ASSERT(m_cpu != nullptr);

    std::vector<ggml_backend_dev_t> tp_devs = all_gpu_devs;
    tp_devs.push_back(nullptr);

    auto load_tp = [&](bool partial_cpu_moe) {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        mp.split_mode   = LLAMA_SPLIT_MODE_TENSOR;
        mp.devices      = tp_devs.data();
        static const llama_model_tensor_buft_override ovs[2] = {
            { "blk\\.1\\.ffn_.*_exps\\.weight", ggml_backend_cpu_buffer_type() },
            { nullptr, nullptr },
        };
        if (partial_cpu_moe) {
            mp.tensor_buft_overrides = ovs;
        }
        llama_model_ptr m(llama_model_load_from_file(f_main.path.c_str(), mp));
        GGML_ASSERT(m != nullptr);
        return m;
    };

    auto m_tp_full    = load_tp(false);
    auto m_tp_partial = load_tp(true);

    auto make_ctx = [&](llama_model * m, bool rs_replay) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = d.n_ctx;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_seq_max       = 2;
        cp.kv_unified      = true;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.n_rs_seq        = rs_replay ? 8 : 0;
        cp.type_k          = GGML_TYPE_F16;
        cp.type_v          = GGML_TYPE_F16;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        llama_context_ptr c(llama_init_from_model(m, cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    // 20-token prefix (past idx_top_k=12) + 4 single-token decode steps (including KDA state evolution)
    std::vector<mrope_entry> prefix;
    for (int i = 0; i < 20; ++i) {
        prefix.push_back({ 10 + (i % 100), text_pos(i), {0}, i == 19 });
    }

    for (bool rs_replay : { false, true }) {
        auto c_cpu  = make_ctx(m_cpu.get(), rs_replay);
        auto c_full = make_ctx(m_tp_full.get(), rs_replay);
        auto c_part = make_ctx(m_tp_partial.get(), rs_replay);

        decode_entries(c_cpu.get(),  prefix);
        decode_entries(c_full.get(), prefix);
        decode_entries(c_part.get(), prefix);

        const auto lc_pp = get_logits_vec(c_cpu.get(),  19, d.n_vocab);
        const auto lf_pp = get_logits_vec(c_full.get(), 19, d.n_vocab);
        const auto lp_pp = get_logits_vec(c_part.get(), 19, d.n_vocab);
        const double nmse_full_pp = calc_nmse(lc_pp, lf_pp);
        const double nmse_part_pp = calc_nmse(lc_pp, lp_pp);

        for (int step = 0; step < 4; ++step) {
            std::vector<mrope_entry> tok = { { 40 + step, text_pos(20 + step), {0}, true } };
            decode_entries(c_cpu.get(),  tok);
            decode_entries(c_full.get(), tok);
            decode_entries(c_part.get(), tok);
        }
        const auto lc_tg = get_logits_vec(c_cpu.get(),  0, d.n_vocab);
        const auto lf_tg = get_logits_vec(c_full.get(), 0, d.n_vocab);
        const auto lp_tg = get_logits_vec(c_part.get(), 0, d.n_vocab);
        const double nmse_full_tg = calc_nmse(lc_tg, lf_tg);
        const double nmse_part_tg = calc_nmse(lc_tg, lp_tg);

        printf("  rs_replay=%d: full TP4 pp NMSE=%.3e tg NMSE=%.3e | partial-CPU-MoE TP4 pp NMSE=%.3e tg NMSE=%.3e\n",
                (int) rs_replay, nmse_full_pp, nmse_full_tg, nmse_part_pp, nmse_part_tg);
        GGML_ASSERT(nmse_full_pp < 1e-4);
        GGML_ASSERT(nmse_full_tg < 1e-4);
        GGML_ASSERT(nmse_part_pp < 1e-4);
        GGML_ASSERT(nmse_part_tg < 1e-4);
    }

    printf("  [PASS] test_tp4_meta_parity\n");
}

// Test 7: Opt 4 (KDA graph fusion) + Opt 5A (C3 below-bound skip) + Opt 5B (direct src[8] sparse FA)
// Verifies reversible toggles, exact log/dispatch activation (c3_stats skip_below vs sparse_ref),
// multi-token image non-contiguous guard, and parity vs CPU on 1-die Metal and 4-die TP4 Meta.
static void test_opt4_opt5_parity_and_guards(const std::vector<ggml_backend_dev_t> & all_gpu_devs) {
    if (all_gpu_devs.empty()) {
        printf("[TEST 7] opt4/opt5 parity & guards: SKIP (no GPU)\n");
        return;
    }
    printf("[TEST 7] opt4 (KDA fusion) + opt5A (C3 skip) + opt5B (direct src[8] sparse FA)...\n");

    struct scoped_env {
        std::string key;
        bool had = false;
        std::string prev;
        scoped_env(const char * k, const char * v) : key(k) {
            if (const char * p = std::getenv(k)) { had = true; prev = p; }
            if (v) { setenv(k, v, 1); } else { unsetenv(k); }
        }
        ~scoped_env() {
            if (had) { setenv(key.c_str(), prev.c_str(), 1); } else { unsetenv(key.c_str()); }
        }
    };

    ling33_dims d;
    d.n_layer   = 2;
    d.n_head    = 8;
    d.idx_top_k = 12; // 3 pools of 4
    d.n_ctx     = 256;
    const scoped_temp_file f_main(write_ling33_main_file(d, "opt45", GGML_TYPE_F16));
    const scoped_temp_file f_q8(write_ling33_main_file(d, "opt45q8", GGML_TYPE_Q8_0));
    const scoped_temp_file f_q5k(write_ling33_main_file(d, "opt45q5k", GGML_TYPE_Q5_K));

    const std::vector<ggml_backend_dev_t> cpu_devs = {
        ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)
    };
    const std::vector<ggml_backend_dev_t> gpu1_devs = { all_gpu_devs[0] };

    auto m_cpu  = load_model_file(f_main.path, cpu_devs);
    auto m_gpu1 = load_model_file(f_main.path, gpu1_devs);

    auto make_ctx = [&](llama_model * m, bool unified = false, ggml_type kv_type = GGML_TYPE_F16) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx           = d.n_ctx;
        cp.n_batch         = 64;
        cp.n_ubatch        = 64;
        cp.n_seq_max       = unified ? 2 : 1;
        cp.kv_unified      = unified;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.type_k          = kv_type;
        cp.type_v          = kv_type;
        cp.n_threads       = 4;
        cp.n_threads_batch = 4;
        llama_context_ptr c(llama_init_from_model(m, cp));
        GGML_ASSERT(c != nullptr);
        return c;
    };

    // 7a. Opt 5A C3 below-bound skip: 10 contiguous text tokens (2 pools <= top_pools=3)
    std::vector<mrope_entry> short_text;
    for (int i = 0; i < 10; ++i) {
        short_text.push_back({ 10 + i, text_pos(i), {0}, i == 9 });
    }
    {
        scoped_env e_stats("TOSH_C3_STATS", "1");
        scoped_env e_c3_on("TOSH_BAILINGMOE3_C3_DISABLE", nullptr);
        g_captured_logs.clear();
        g_capture_logs = true;
        auto c_on = make_ctx(m_gpu1.get());
        decode_entries(c_on.get(), short_text);
        g_capture_logs = false;
        const std::string logs_on = g_captured_logs;
        GGML_ASSERT(logs_on.find("model=bailingmoe3") != std::string::npos);
        GGML_ASSERT(logs_on.find("path=skip_below") != std::string::npos);
        const auto l_c3_on = get_logits_vec(c_on.get(), 9, d.n_vocab);

        scoped_env e_c3_off("TOSH_BAILINGMOE3_C3_DISABLE", "1");
        g_captured_logs.clear();
        g_capture_logs = true;
        auto c_off = make_ctx(m_gpu1.get());
        decode_entries(c_off.get(), short_text);
        g_capture_logs = false;
        const std::string logs_off = g_captured_logs;
        GGML_ASSERT(logs_off.find("reason=bailingmoe3_c3_disabled") != std::string::npos);
        GGML_ASSERT(logs_off.find("path=sparse_ref") != std::string::npos);
        const auto l_c3_off = get_logits_vec(c_off.get(), 9, d.n_vocab);

        auto c_cpu = make_ctx(m_cpu.get());
        decode_entries(c_cpu.get(), short_text);
        const auto l_cpu = get_logits_vec(c_cpu.get(), 9, d.n_vocab);

        const double nmse_on_off = calc_nmse(l_c3_off, l_c3_on);
        const double nmse_on_cpu = calc_nmse(l_cpu, l_c3_on);
        printf("  7a C3 below-bound skip: ON vs OFF NMSE=%.3e | ON vs CPU NMSE=%.3e\n", nmse_on_off, nmse_on_cpu);
        GGML_ASSERT(nmse_on_off < 1e-5);
        GGML_ASSERT(nmse_on_cpu < 1e-5);
    }

    // 7b. Opt 5A guard: multi-token image sequence below idx_top_k MUST NOT skip (sq.contiguous == false)
    {
        std::vector<mrope_entry> short_img;
        short_img.push_back({ 1, text_pos(0), {0}, true });
        for (int i = 0; i < 6; ++i) {
            short_img.push_back({ (llama_token) (10 + i), ling3vl_img_pos(1, 3, 2, i), {0}, true });
        }
        short_img.push_back({ 2, text_pos(2), {0}, true });

        scoped_env e_stats("TOSH_C3_STATS", "1");
        scoped_env e_c3_on("TOSH_BAILINGMOE3_C3_DISABLE", nullptr);
        g_captured_logs.clear();
        g_capture_logs = true;
        auto c_img = make_ctx(m_gpu1.get());
        decode_entries(c_img.get(), short_img);
        g_capture_logs = false;
        const std::string logs_img = g_captured_logs;
        GGML_ASSERT(logs_img.find("path=skip_below") == std::string::npos);
        GGML_ASSERT(logs_img.find("path=sparse_ref") != std::string::npos);

        auto c_cpu = make_ctx(m_cpu.get());
        decode_entries(c_cpu.get(), short_img);
        double nmse_img_max = 0.0;
        for (int32_t ti = 0; ti < (int32_t) short_img.size(); ++ti) {
            nmse_img_max = std::max(nmse_img_max, calc_nmse(
                    get_logits_vec(c_cpu.get(), ti, d.n_vocab),
                    get_logits_vec(c_img.get(), ti, d.n_vocab)));
        }
        printf("  7b C3 image non-contiguous guard: path=sparse_ref verified, max_NMSE(all %zu tok)=%.3e\n",
                short_img.size(), nmse_img_max);
        GGML_ASSERT(nmse_img_max < 1e-5);
    }

    // 7c. Opt 4 (KDA fusion, Q8_0 4-way MUL_MAT_MULTI + raw_mode=2 + l2q/l2k + CONVOLVE_SILU_DEC + NORM_MUL_GATED)
    //     + Opt 5B (direct src[8] sparse FA past idx_top_k=12): 24 prefill + T=4 verify chunk + 4 decode steps.
    // Requesting logits on all 24 prefill tokens specifically verifies early tokens (0..11) where
    // nv < n_top_pool and dead future pools MUST be masked to the n_kv sentinel (no future leak / tail dup).
    std::vector<mrope_entry> long_text;
    for (int i = 0; i < 24; ++i) {
        long_text.push_back({ 10 + (i % 50), text_pos(i), {0}, true });
    }
    std::vector<mrope_entry> chunk4_text;
    for (int i = 0; i < 4; ++i) {
        chunk4_text.push_back({ 20 + i, text_pos(24 + i), {0}, true });
    }
    struct seq_out {
        std::vector<float> pp;
        std::vector<float> t4;
        std::vector<float> tg;
    };
    auto run_seq = [&](llama_model * m, ggml_type kv_type = GGML_TYPE_F16) {
        auto c = make_ctx(m, false, kv_type);
        decode_entries(c.get(), long_text);
        seq_out out;
        out.pp.reserve(24 * d.n_vocab);
        for (int32_t ti = 0; ti < 24; ++ti) {
            auto v = get_logits_vec(c.get(), ti, d.n_vocab);
            out.pp.insert(out.pp.end(), v.begin(), v.end());
        }
        decode_entries(c.get(), chunk4_text);
        out.t4.reserve(4 * d.n_vocab);
        for (int32_t ti = 0; ti < 4; ++ti) {
            auto v = get_logits_vec(c.get(), ti, d.n_vocab);
            out.t4.insert(out.t4.end(), v.begin(), v.end());
        }
        for (int step = 0; step < 4; ++step) {
            decode_entries(c.get(), { { 30 + step, text_pos(28 + step), {0}, true } });
        }
        out.tg = get_logits_vec(c.get(), 0, d.n_vocab);
        return out;
    };

    const auto cpu_res = run_seq(m_cpu.get());
    seq_out gpu_on, gpu_nokda, gpu_noraw, gpu_nosp;
    {
        scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
        scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", nullptr);
        scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
        gpu_on = run_seq(m_gpu1.get());
    }
    {
        scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", "1");
        scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
        scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
        gpu_nokda = run_seq(m_gpu1.get());
    }
    {
        scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
        scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
        scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
        gpu_noraw = run_seq(m_gpu1.get());
    }
    {
        scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
        scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", nullptr);
        scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", "1");
        gpu_nosp = run_seq(m_gpu1.get());
    }

    const double nmse_cpu_pp   = calc_nmse(cpu_res.pp,   gpu_on.pp);
    const double nmse_cpu_t4   = calc_nmse(cpu_res.t4,   gpu_on.t4);
    const double nmse_cpu_tg   = calc_nmse(cpu_res.tg,   gpu_on.tg);
    const double nmse_kda_pp   = calc_nmse(gpu_nokda.pp, gpu_on.pp);
    const double nmse_kda_t4   = calc_nmse(gpu_nokda.t4, gpu_on.t4);
    const double nmse_kda_tg   = calc_nmse(gpu_nokda.tg, gpu_on.tg);
    const double nmse_raw_t4   = calc_nmse(gpu_noraw.t4, gpu_on.t4);
    const double nmse_raw_tg   = calc_nmse(gpu_noraw.tg, gpu_on.tg);
    const double nmse_sp_pp    = calc_nmse(gpu_nosp.pp,  gpu_on.pp);
    const double nmse_sp_tg    = calc_nmse(gpu_nosp.tg,  gpu_on.tg);
    printf("  7c 1-die Metal (F16): vs CPU pp=%.3e t4=%.3e tg=%.3e | KDA ON/OFF pp=%.3e t4=%.3e tg=%.3e | raw2 t4=%.3e tg=%.3e | src[8] pp=%.3e tg=%.3e\n",
            nmse_cpu_pp, nmse_cpu_t4, nmse_cpu_tg, nmse_kda_pp, nmse_kda_t4, nmse_kda_tg, nmse_raw_t4, nmse_raw_tg, nmse_sp_pp, nmse_sp_tg);
    GGML_ASSERT(nmse_cpu_pp < 1e-5 && nmse_cpu_t4 < 1e-5 && nmse_cpu_tg < 1e-5);
    GGML_ASSERT(nmse_kda_pp < 1e-5 && nmse_kda_t4 < 1e-5 && nmse_kda_tg < 1e-5);
    GGML_ASSERT(nmse_raw_t4 < 1e-5 && nmse_raw_tg < 1e-5);
    GGML_ASSERT(nmse_sp_pp  < 1e-5 && nmse_sp_tg  < 1e-5);

    // 7c-q8. 1-die Metal with Q8_0 KDA projections (exercises Q8_0 4-way MUL_MAT_MULTI + raw_mode=2 + l2q/l2k)
    {
        auto m_gpu1_q8 = load_model_file(f_q8.path, gpu1_devs);
        seq_out q8_on, q8_nokda, q8_noraw;
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", nullptr);
            q8_on = run_seq(m_gpu1_q8.get());
        }
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", "1");
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
            q8_nokda = run_seq(m_gpu1_q8.get());
        }
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
            q8_noraw = run_seq(m_gpu1_q8.get());
        }
        const double q8_kda_pp = calc_nmse(q8_nokda.pp, q8_on.pp);
        const double q8_kda_t4 = calc_nmse(q8_nokda.t4, q8_on.t4);
        const double q8_kda_tg = calc_nmse(q8_nokda.tg, q8_on.tg);
        const double q8_raw_t4 = calc_nmse(q8_noraw.t4, q8_on.t4);
        const double q8_raw_tg = calc_nmse(q8_noraw.tg, q8_on.tg);
        printf("  7c-q8 1-die Metal (Q8_0 KDA): KDA ON/OFF pp=%.3e t4=%.3e tg=%.3e | raw2 t4=%.3e tg=%.3e\n",
                q8_kda_pp, q8_kda_t4, q8_kda_tg, q8_raw_t4, q8_raw_tg);
        GGML_ASSERT(q8_kda_pp < 1e-5 && q8_kda_t4 < 1e-5 && q8_kda_tg < 1e-5);
        GGML_ASSERT(q8_raw_t4 < 1e-5 && q8_raw_tg < 1e-5);
    }

    // 7c-t4. 1-die Metal F16 weights + Turbo4 KV direct src[8] vs CPU Turbo4 and vs GPU TOP_K_MASK
    {
        const auto cpu_t4 = run_seq(m_cpu.get(), GGML_TYPE_TURBO4_0);
        seq_out gpu_t4_on, gpu_t4_off;
        {
            scoped_env e2("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", nullptr);
            gpu_t4_on = run_seq(m_gpu1.get(), GGML_TYPE_TURBO4_0);
        }
        {
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", "1");
            gpu_t4_off = run_seq(m_gpu1.get(), GGML_TYPE_TURBO4_0);
        }
        const double t4_cpu_pp = calc_nmse(cpu_t4.pp,    gpu_t4_on.pp);
        const double t4_cpu_t4 = calc_nmse(cpu_t4.t4,    gpu_t4_on.t4);
        const double t4_cpu_tg = calc_nmse(cpu_t4.tg,    gpu_t4_on.tg);
        const double t4_sp_pp  = calc_nmse(gpu_t4_off.pp, gpu_t4_on.pp);
        const double t4_sp_t4  = calc_nmse(gpu_t4_off.t4, gpu_t4_on.t4);
        const double t4_sp_tg  = calc_nmse(gpu_t4_off.tg, gpu_t4_on.tg);
        printf("  7c-t4 1-die Metal (F16 + Turbo4 src[8]): vs CPU pp=%.3e t4=%.3e tg=%.3e | src[8] ON/OFF pp=%.3e t4=%.3e tg=%.3e\n",
                t4_cpu_pp, t4_cpu_t4, t4_cpu_tg, t4_sp_pp, t4_sp_t4, t4_sp_tg);
        GGML_ASSERT(t4_cpu_pp < 1e-5 && t4_cpu_t4 < 1e-5 && t4_cpu_tg < 1e-5);
        GGML_ASSERT(t4_sp_pp  < 1e-5 && t4_sp_t4  < 1e-5 && t4_sp_tg  < 1e-5);
    }

    // 7c-q5k. 1-die Metal with Q5_K KDA projections (exercises Q5_K 4-way MUL_MAT_MULTI + Turbo4 direct src[8])
    {
        auto m_gpu1_q5k = load_model_file(f_q5k.path, gpu1_devs);
        seq_out q5k_on, q5k_nomulti, q5k_t4_on, q5k_t4_off;
        {
            scoped_env e1("TOSH_MV_MULTI_Q5K_DISABLE", nullptr);
            scoped_env e2("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", nullptr);
            q5k_on    = run_seq(m_gpu1_q5k.get(), GGML_TYPE_F16);
            q5k_t4_on = run_seq(m_gpu1_q5k.get(), GGML_TYPE_TURBO4_0);
        }
        {
            scoped_env e1("TOSH_MV_MULTI_Q5K_DISABLE", "1");
            q5k_nomulti = run_seq(m_gpu1_q5k.get(), GGML_TYPE_F16);
        }
        {
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", "1");
            q5k_t4_off = run_seq(m_gpu1_q5k.get(), GGML_TYPE_TURBO4_0);
        }
        const double q5k_m_tg  = calc_nmse(q5k_nomulti.tg, q5k_on.tg);
        const double t4_sp_pp  = calc_nmse(q5k_t4_off.pp,  q5k_t4_on.pp);
        const double t4_sp_t4  = calc_nmse(q5k_t4_off.t4,  q5k_t4_on.t4);
        const double t4_sp_tg  = calc_nmse(q5k_t4_off.tg,  q5k_t4_on.tg);
        printf("  7c-q5k 1-die Metal (Q5_K KDA + Turbo4 src[8]): MUL_MAT_MULTI tg=%.3e | Turbo4 src[8] ON/OFF pp=%.3e t4=%.3e tg=%.3e\n",
                q5k_m_tg, t4_sp_pp, t4_sp_t4, t4_sp_tg);
        GGML_ASSERT(q5k_m_tg < 1e-5);
        GGML_ASSERT(t4_sp_pp < 1e-5 && t4_sp_t4 < 1e-5 && t4_sp_tg < 1e-5);
    }

    // 7d. 4-die TP4 Meta parity for Opt 4 (F16 + Q8_0 KDA ON/OFF, raw_mode=2 ON/OFF, T=24/4/1) and direct src[8] ON/OFF vs CPU
    if (all_gpu_devs.size() >= 2) {
        std::vector<ggml_backend_dev_t> tp_devs = all_gpu_devs;
        tp_devs.push_back(nullptr);
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        mp.split_mode   = LLAMA_SPLIT_MODE_TENSOR;
        mp.devices      = tp_devs.data();
        llama_model_ptr m_tp(llama_model_load_from_file(f_main.path.c_str(), mp));
        GGML_ASSERT(m_tp != nullptr);

        seq_out tp_on, tp_nokda, tp_noraw, tp_nosp;
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", nullptr);
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
            tp_on = run_seq(m_tp.get());
        }
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", "1");
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
            tp_nokda = run_seq(m_tp.get());
        }
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
            tp_noraw = run_seq(m_tp.get());
        }
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", nullptr);
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", "1");
            tp_nosp = run_seq(m_tp.get());
        }
        const double tp_cpu_pp = calc_nmse(cpu_res.pp,  tp_on.pp);
        const double tp_cpu_t4 = calc_nmse(cpu_res.t4,  tp_on.t4);
        const double tp_cpu_tg = calc_nmse(cpu_res.tg,  tp_on.tg);
        const double tp_kda_pp = calc_nmse(tp_nokda.pp, tp_on.pp);
        const double tp_kda_t4 = calc_nmse(tp_nokda.t4, tp_on.t4);
        const double tp_kda_tg = calc_nmse(tp_nokda.tg, tp_on.tg);
        const double tp_raw_t4 = calc_nmse(tp_noraw.t4, tp_on.t4);
        const double tp_raw_tg = calc_nmse(tp_noraw.tg, tp_on.tg);
        const double tp_sp_pp  = calc_nmse(tp_nosp.pp,  tp_on.pp);
        const double tp_sp_tg  = calc_nmse(tp_nosp.tg,  tp_on.tg);
        printf("  7d %zu-die TP Meta (F16): vs CPU pp=%.3e t4=%.3e tg=%.3e | KDA ON/OFF pp=%.3e t4=%.3e tg=%.3e | raw2 t4=%.3e tg=%.3e | src[8] pp=%.3e tg=%.3e\n",
                all_gpu_devs.size(), tp_cpu_pp, tp_cpu_t4, tp_cpu_tg, tp_kda_pp, tp_kda_t4, tp_kda_tg, tp_raw_t4, tp_raw_tg, tp_sp_pp, tp_sp_tg);
        GGML_ASSERT(tp_cpu_pp < 1e-4 && tp_cpu_t4 < 1e-4 && tp_cpu_tg < 1e-4);
        GGML_ASSERT(tp_kda_pp < 1e-5 && tp_kda_t4 < 1e-5 && tp_kda_tg < 1e-5);
        GGML_ASSERT(tp_raw_t4 < 1e-5 && tp_raw_tg < 1e-5);
        GGML_ASSERT(tp_sp_pp  < 1e-5 && tp_sp_tg  < 1e-5);

        llama_model_ptr m_tp_q8(llama_model_load_from_file(f_q8.path.c_str(), mp));
        GGML_ASSERT(m_tp_q8 != nullptr);
        seq_out tpq8_on, tpq8_nokda, tpq8_noraw;
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", nullptr);
            tpq8_on = run_seq(m_tp_q8.get());
        }
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", "1");
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
            tpq8_nokda = run_seq(m_tp_q8.get());
        }
        {
            scoped_env e1("TOSH_BAILINGMOE3_KDA_OPT_DISABLE", nullptr);
            scoped_env e2("TOSH_KDA_RAW_GATE_DISABLE", "1");
            tpq8_noraw = run_seq(m_tp_q8.get());
        }
        const double tpq8_kda_pp = calc_nmse(tpq8_nokda.pp, tpq8_on.pp);
        const double tpq8_kda_t4 = calc_nmse(tpq8_nokda.t4, tpq8_on.t4);
        const double tpq8_kda_tg = calc_nmse(tpq8_nokda.tg, tpq8_on.tg);
        const double tpq8_raw_t4 = calc_nmse(tpq8_noraw.t4, tpq8_on.t4);
        const double tpq8_raw_tg = calc_nmse(tpq8_noraw.tg, tpq8_on.tg);
        printf("  7d-q8 %zu-die TP Meta (Q8_0 KDA): KDA ON/OFF pp=%.3e t4=%.3e tg=%.3e | raw2 t4=%.3e tg=%.3e\n",
                all_gpu_devs.size(), tpq8_kda_pp, tpq8_kda_t4, tpq8_kda_tg, tpq8_raw_t4, tpq8_raw_tg);
        GGML_ASSERT(tpq8_kda_pp < 1e-5 && tpq8_kda_t4 < 1e-5 && tpq8_kda_tg < 1e-5);
        GGML_ASSERT(tpq8_raw_t4 < 1e-5 && tpq8_raw_tg < 1e-5);

        // 7d-q5k. 4-die TP4 Meta with Q5_K KDA (4-way MUL_MAT_MULTI) + Turbo4 KV direct src[8]
        llama_model_ptr m_tp_q5k(llama_model_load_from_file(f_q5k.path.c_str(), mp));
        GGML_ASSERT(m_tp_q5k != nullptr);
        seq_out tpq5k_on, tpq5k_nomulti, tpq5k_t4_on, tpq5k_t4_off;
        {
            scoped_env e1("TOSH_MV_MULTI_Q5K_DISABLE", nullptr);
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", nullptr);
            tpq5k_on    = run_seq(m_tp_q5k.get(), GGML_TYPE_F16);
            tpq5k_t4_on = run_seq(m_tp_q5k.get(), GGML_TYPE_TURBO4_0);
        }
        {
            scoped_env e1("TOSH_MV_MULTI_Q5K_DISABLE", "1");
            tpq5k_nomulti = run_seq(m_tp_q5k.get(), GGML_TYPE_F16);
        }
        {
            scoped_env e3("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", "1");
            tpq5k_t4_off = run_seq(m_tp_q5k.get(), GGML_TYPE_TURBO4_0);
        }
        const double tp_q5k_tg = calc_nmse(tpq5k_nomulti.tg, tpq5k_on.tg);
        const double tp_t4_pp  = calc_nmse(tpq5k_t4_off.pp,  tpq5k_t4_on.pp);
        const double tp_t4_t4  = calc_nmse(tpq5k_t4_off.t4,  tpq5k_t4_on.t4);
        const double tp_t4_tg  = calc_nmse(tpq5k_t4_off.tg,  tpq5k_t4_on.tg);
        printf("  7d-q5k %zu-die TP Meta (Q5_K KDA + Turbo4 src[8]): MUL_MAT_MULTI tg=%.3e | Turbo4 src[8] ON/OFF pp=%.3e t4=%.3e tg=%.3e\n",
                all_gpu_devs.size(), tp_q5k_tg, tp_t4_pp, tp_t4_t4, tp_t4_tg);
        GGML_ASSERT(tp_q5k_tg < 1e-5);
        GGML_ASSERT(tp_t4_pp  < 1e-5 && tp_t4_t4 < 1e-5 && tp_t4_tg < 1e-5);
    }

    // 7e. Non-unified multi-stream (-np 2, kv_unified=false, n_stream=2) parity for direct src[8] past idx_top_k=12 (F16 + Turbo4)
    for (ggml_type kv_t : { GGML_TYPE_F16, GGML_TYPE_TURBO4_0 }) {
        auto make_ctx_ns2 = [&](llama_model * m, bool unified) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx           = d.n_ctx;
            cp.n_batch         = 64;
            cp.n_ubatch        = 64;
            cp.n_seq_max       = 2;
            cp.kv_unified      = unified;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            cp.type_k          = kv_t;
            cp.type_v          = kv_t;
            cp.n_threads       = 4;
            cp.n_threads_batch = 4;
            llama_context_ptr c(llama_init_from_model(m, cp));
            GGML_ASSERT(c != nullptr);
            return c;
        };

        std::vector<mrope_entry> batch_ns2;
        for (int s = 0; s < 2; ++s) {
            for (int i = 0; i < 16; ++i) {
                batch_ns2.push_back({ 10 + ((i + s * 17) % 50), text_pos(i), { s }, i == 15 });
            }
        }
        auto run_ns2 = [&](llama_model * m, bool unified) {
            auto c = make_ctx_ns2(m, unified);
            decode_entries(c.get(), batch_ns2);
            auto l0 = get_logits_vec(c.get(), 15, d.n_vocab);
            auto l1 = get_logits_vec(c.get(), 31, d.n_vocab);
            for (int step = 0; step < 2; ++step) {
                decode_entries(c.get(), {
                    { 30 + step, text_pos(16 + step), { 0 }, true },
                    { 40 + step, text_pos(16 + step), { 1 }, true },
                });
            }
            auto t0 = get_logits_vec(c.get(), 0, d.n_vocab);
            auto t1 = get_logits_vec(c.get(), 1, d.n_vocab);
            l0.insert(l0.end(), l1.begin(), l1.end());
            t0.insert(t0.end(), t1.begin(), t1.end());
            return std::make_pair(l0, t0);
        };

        for (bool unified : { false, true }) {
            if (kv_t == GGML_TYPE_F16 && unified) {
                continue;
            }
            const auto [ns2_cpu_pp, ns2_cpu_tg] = run_ns2(m_cpu.get(), unified);
            std::pair<std::vector<float>, std::vector<float>> ns2_on, ns2_off;
            {
                scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", nullptr);
                scoped_env e4("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", nullptr);
                ns2_on = run_ns2(m_gpu1.get(), unified);
            }
            {
                scoped_env e3("TOSH_FA_PREFILL_SPARSE_DISABLE", kv_t == GGML_TYPE_F16 ? "1" : nullptr);
                scoped_env e4("TOSH_FA_PREFILL_SPARSE_TURBO4_DISABLE", kv_t == GGML_TYPE_TURBO4_0 ? "1" : nullptr);
                ns2_off = run_ns2(m_gpu1.get(), unified);
            }
            const double ns2_cpu_p = calc_nmse(ns2_cpu_pp, ns2_on.first);
            const double ns2_cpu_t = calc_nmse(ns2_cpu_tg, ns2_on.second);
            const double ns2_sp_p  = calc_nmse(ns2_off.first,  ns2_on.first);
            const double ns2_sp_t  = calc_nmse(ns2_off.second, ns2_on.second);
            printf("  7e %s n_stream=%d %s src[8]: vs CPU pp=%.3e tg=%.3e | src[8] ON/OFF pp=%.3e tg=%.3e\n",
                    unified ? "unified" : "non-unified", unified ? 1 : 2, ggml_type_name(kv_t),
                    ns2_cpu_p, ns2_cpu_t, ns2_sp_p, ns2_sp_t);
            GGML_ASSERT(ns2_cpu_p < 1e-5 && ns2_cpu_t < 1e-5);
            GGML_ASSERT(ns2_sp_p  < 1e-5 && ns2_sp_t  < 1e-5);
        }
    }

    printf("  [PASS] test_opt4_opt5_parity_and_guards\n");
}

int main() {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (g_capture_logs && text != nullptr) {
            g_captured_logs += text;
        }
        if (level >= GGML_LOG_LEVEL_WARN) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();
    init_pool(42, 0.1f);

    const std::vector<ggml_backend_dev_t> cpu_devs = {
        ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)
    };
    std::vector<ggml_backend_dev_t> gpu_devs;
    std::vector<ggml_backend_dev_t> all_gpu_devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            all_gpu_devs.push_back(dev);
            if (gpu_devs.empty()) {
                gpu_devs.push_back(dev);
            }
        }
    }

    test_overlapping_and_recovery(cpu_devs, "CPU");
    test_image_multi_ubatch_and_state_roundtrip(cpu_devs, "CPU");
    test_rollback_and_cpu_metal_parity(gpu_devs);
    test_dspark_validation_and_runtime(cpu_devs, "CPU");
    test_fit_with_dspark(cpu_devs, "CPU");

    if (!gpu_devs.empty()) {
        test_overlapping_and_recovery(gpu_devs, "Metal");
        test_image_multi_ubatch_and_state_roundtrip(gpu_devs, "Metal");
        test_dspark_validation_and_runtime(gpu_devs, "Metal");
        test_fit_with_dspark(gpu_devs, "Metal");
    }
    test_tp4_meta_parity(all_gpu_devs);
    test_opt4_opt5_parity_and_guards(all_gpu_devs);

    llama_backend_free();
    printf("ALL test-ling33 CHECKS PASSED!\n");
    return 0;
}
