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
    w.f32v(LLM_KV_SWIGLU_CLAMP_EXP, std::vector<float>{ 0.0f, 10.0f });
    w.f32v(LLM_KV_SWIGLU_CLAMP_SHEXP, std::vector<float>{ 0.0f, 10.0f });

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

static std::string write_ling33_main_file(const ling33_dims & d, const char * tag) {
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
        { "blk.0.attn_q.weight",        GGML_TYPE_F16, { embd, d_inner } },
        { "blk.0.attn_k.weight",        GGML_TYPE_F16, { embd, d_inner } },
        { "blk.0.attn_v.weight",        GGML_TYPE_F16, { embd, d_inner } },
        { "blk.0.ssm_f_a.weight",       GGML_TYPE_F16, { embd, d_inner } },
        { "blk.0.ssm_beta.weight",      GGML_TYPE_F16, { embd, heads } },
        { "blk.0.ssm_a",                GGML_TYPE_F32, { 1, heads } },
        { "blk.0.ssm_dt.bias",          GGML_TYPE_F32, { d_inner } },
        { "blk.0.ssm_g_a.weight",       GGML_TYPE_F16, { embd, d_inner } },
        { "blk.0.ssm_norm.weight",      GGML_TYPE_F32, { head_kda } },
        { "blk.0.attn_output.weight",   GGML_TYPE_F16, { d_inner, embd } },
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
        } else if (td.ne.size() == 3) {
            t = ggml_new_tensor_3d(ctx_data.get(), td.type, td.ne[0], td.ne[1], td.ne[2]);
        } else {
            t = ggml_new_tensor_4d(ctx_data.get(), td.type, td.ne[0], td.ne[1], td.ne[2], td.ne[3]);
        }
        ggml_set_name(t, td.name.c_str());
        const size_t n = ggml_nelements(t);
        const size_t start = std::hash<std::string>{}(td.name) % g_pool.size();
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
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu_devs.push_back(dev);
            break;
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

    llama_backend_free();
    printf("ALL test-ling33 CHECKS PASSED!\n");
    return 0;
}
