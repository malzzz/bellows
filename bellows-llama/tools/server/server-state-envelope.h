#pragma once

#include "llama.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bellows_state {

static constexpr char     ENVELOPE_MAGIC[8]   = { 'B', 'L', 'L', 'W', 'S', 'T', '0', '1' };
static constexpr uint32_t ENVELOPE_VERSION    = 1;
static constexpr size_t   MAX_IDENT_LEN       = 256;
static constexpr size_t   MAX_TOKENS_CAP      = 16u * 1024u * 1024u;
static constexpr size_t   MAX_GGUF_HDR_HASH   = 64u * 1024u;

using sha256_digest = std::array<uint8_t, 32>;

enum envelope_flags : uint32_t {
    FLAG_NONE          = 0u,
    FLAG_HAS_DRAFT     = 1u << 0,
    FLAG_HAS_SPEC      = 1u << 1,
    FLAG_HAS_Y0        = 1u << 2,
    FLAG_FINISHED      = 1u << 3,
    FLAG_COMPACT       = 1u << 4,
    FLAG_PARTIAL_ONLY  = 1u << 5,
    FLAG_RECURRENT     = 1u << 6,
    FLAG_HYBRID        = 1u << 7,
    FLAG_KV_UNIFIED    = 1u << 8,
    FLAG_HAS_RNG_STATE = 1u << 9,
    FLAG_KNOWN_MASK    = (1u << 10) - 1u,
};

enum class stop_reason_code : uint32_t {
    none          = 0,
    eos           = 1,
    word          = 2,
    limit_token   = 3,
    limit_context = 4,
    cancelled     = 5,
    thermal_stop  = 6,
};

inline bool valid_stop_reason(uint32_t raw) {
    return raw <= (uint32_t) stop_reason_code::thermal_stop;
}

// Self-contained FIPS 180-4 SHA-256 (zero external dependencies).
struct sha256_ctx {
    uint32_t state[8];
    uint64_t bit_len;
    uint8_t  buf[64];
    size_t   buf_len;

    sha256_ctx() { reset(); }

    void reset() {
        state[0] = 0x6a09e667u;
        state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u;
        state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu;
        state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu;
        state[7] = 0x5be0cd19u;
        bit_len  = 0;
        buf_len  = 0;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4 + 0] << 24) |
                   ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] << 8)  |
                   ((uint32_t) block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19)  ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void * data, size_t len) {
        const auto * p = static_cast<const uint8_t *>(data);
        while (len > 0) {
            if (buf_len == 0 && len >= 64) {
                transform(p);
                bit_len += 512;
                p += 64;
                len -= 64;
            } else {
                const size_t take = std::min(len, 64 - buf_len);
                std::memcpy(buf + buf_len, p, take);
                buf_len += take;
                p += take;
                len -= take;
                if (buf_len == 64) {
                    transform(buf);
                    bit_len += 512;
                    buf_len = 0;
                }
            }
        }
    }

    void update_u32_le(uint32_t v) {
        uint8_t b[4] = {
            (uint8_t) (v & 0xffu),
            (uint8_t) ((v >> 8) & 0xffu),
            (uint8_t) ((v >> 16) & 0xffu),
            (uint8_t) ((v >> 24) & 0xffu),
        };
        update(b, 4);
    }

    void update_i32_le(int32_t v) {
        update_u32_le(static_cast<uint32_t>(v));
    }

    void update_u64_le(uint64_t v) {
        uint8_t b[8] = {
            (uint8_t) (v & 0xffu),
            (uint8_t) ((v >> 8) & 0xffu),
            (uint8_t) ((v >> 16) & 0xffu),
            (uint8_t) ((v >> 24) & 0xffu),
            (uint8_t) ((v >> 32) & 0xffu),
            (uint8_t) ((v >> 40) & 0xffu),
            (uint8_t) ((v >> 48) & 0xffu),
            (uint8_t) ((v >> 56) & 0xffu),
        };
        update(b, 8);
    }

    void update_str(const std::string & s) {
        update_u32_le((uint32_t) s.size());
        if (!s.empty()) {
            update(s.data(), s.size());
        }
    }

    sha256_digest finish() {
        const uint64_t total_bits = bit_len + (uint64_t) buf_len * 8u;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            transform(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = (uint8_t) ((total_bits >> (56 - i * 8)) & 0xffu);
        }
        transform(buf);

        sha256_digest out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = (uint8_t) ((state[i] >> 24) & 0xffu);
            out[i * 4 + 1] = (uint8_t) ((state[i] >> 16) & 0xffu);
            out[i * 4 + 2] = (uint8_t) ((state[i] >> 8) & 0xffu);
            out[i * 4 + 3] = (uint8_t) (state[i] & 0xffu);
        }
        return out;
    }
};

inline sha256_digest sha256_bytes(const void * data, size_t len) {
    sha256_ctx ctx;
    if (len > 0) {
        ctx.update(data, len);
    }
    return ctx.finish();
}

inline sha256_digest zero_digest() {
    return sha256_digest{};
}

inline bool is_zero_digest(const sha256_digest & d) {
    for (uint8_t b : d) {
        if (b != 0) {
            return false;
        }
    }
    return true;
}

inline std::string digest_to_hex(const sha256_digest & d) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        out[i * 2 + 0] = hex[(d[i] >> 4) & 0x0fu];
        out[i * 2 + 1] = hex[d[i] & 0x0fu];
    }
    return out;
}

inline bool digest_from_hex(const std::string & s, sha256_digest & out) {
    if (s.size() != 64) {
        return false;
    }
    auto nibble = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < 32; ++i) {
        const int hi = nibble(s[i * 2]);
        const int lo = nibble(s[i * 2 + 1]);
        if (hi < 0 || lo < 0) {
            return false;
        }
        out[i] = (uint8_t) ((hi << 4) | lo);
    }
    return true;
}

inline sha256_digest compute_token_digest(const llama_token * tokens, size_t count) {
    sha256_ctx ctx;
    ctx.update_u64_le((uint64_t) count);
    for (size_t i = 0; i < count; ++i) {
        ctx.update_i32_le((int32_t) tokens[i]);
    }
    return ctx.finish();
}

inline sha256_digest compute_token_digest(const std::vector<llama_token> & tokens, size_t count) {
    return compute_token_digest(tokens.data(), std::min(count, tokens.size()));
}

inline sha256_digest compute_tokenizer_digest(const llama_vocab * vocab) {
    if (!vocab) {
        return zero_digest();
    }
    sha256_ctx ctx;
    const std::string tag = "bellows-s1-vocab-v1";
    ctx.update_str(tag);
    ctx.update_i32_le((int32_t) llama_vocab_type(vocab));
    const int32_t n_tokens = llama_vocab_n_tokens(vocab);
    ctx.update_i32_le(n_tokens);
    ctx.update_i32_le(llama_vocab_bos(vocab));
    ctx.update_i32_le(llama_vocab_eos(vocab));
    ctx.update_i32_le(llama_vocab_eot(vocab));
    ctx.update_i32_le(llama_vocab_sep(vocab));
    ctx.update_i32_le(llama_vocab_nl(vocab));
    ctx.update_i32_le(llama_vocab_pad(vocab));
    ctx.update_i32_le(llama_vocab_mask(vocab));
    ctx.update_u32_le(llama_vocab_get_add_bos(vocab) ? 1u : 0u);
    ctx.update_u32_le(llama_vocab_get_add_eos(vocab) ? 1u : 0u);
    ctx.update_u32_le(llama_vocab_get_add_sep(vocab) ? 1u : 0u);

    for (int32_t id = 0; id < n_tokens; ++id) {
        const char * text = llama_vocab_get_text(vocab, id);
        const size_t tlen = text ? std::strlen(text) : 0;
        ctx.update_u32_le((uint32_t) tlen);
        if (tlen > 0) {
            ctx.update(text, tlen);
        }
        const float score = llama_vocab_get_score(vocab, id);
        uint32_t score_bits = 0;
        std::memcpy(&score_bits, &score, sizeof(score_bits));
        ctx.update_u32_le(score_bits);
        ctx.update_i32_le((int32_t) llama_vocab_get_attr(vocab, id));
    }
    return ctx.finish();
}

inline sha256_digest compute_model_fingerprint(const llama_model * model, const std::string & model_path = "") {
    if (!model) {
        return zero_digest();
    }
    sha256_ctx ctx;
    const std::string tag = "bellows-s1-model-v1";
    ctx.update_str(tag);

    char arch_buf[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
        ctx.update_str(std::string(arch_buf));
    } else {
        ctx.update_str("");
    }
    ctx.update_i32_le((int32_t) llama_model_ftype(model));
    ctx.update_u64_le(llama_model_n_params(model));
    ctx.update_u64_le(llama_model_size(model));
    ctx.update_i32_le(llama_model_n_layer(model));
    ctx.update_i32_le(llama_model_n_embd(model));
    ctx.update_i32_le(llama_model_n_head(model));
    ctx.update_i32_le(llama_model_n_head_kv(model));
    ctx.update_i32_le(llama_model_n_swa(model));
    ctx.update_i32_le(llama_model_n_ctx_train(model));
    ctx.update_u32_le(llama_model_is_hybrid(model) ? 1u : 0u);
    ctx.update_u32_le(llama_model_is_recurrent(model) ? 1u : 0u);

    const int32_t meta_n = llama_model_meta_count(model);
    std::vector<std::pair<std::string, std::string>> kvs;
    if (meta_n > 0) {
        kvs.reserve((size_t) meta_n);
        std::vector<char> kbuf(512);
        std::vector<char> vbuf(2048);
        for (int32_t i = 0; i < meta_n; ++i) {
            const int32_t klen = llama_model_meta_key_by_index(model, i, kbuf.data(), kbuf.size());
            if (klen < 0) {
                continue;
            }
            if ((size_t) klen >= kbuf.size()) {
                kbuf.resize((size_t) klen + 1);
                llama_model_meta_key_by_index(model, i, kbuf.data(), kbuf.size());
            }
            const int32_t vlen = llama_model_meta_val_str_by_index(model, i, vbuf.data(), vbuf.size());
            std::string val;
            if (vlen >= 0) {
                if ((size_t) vlen >= vbuf.size()) {
                    vbuf.resize((size_t) vlen + 1);
                    llama_model_meta_val_str_by_index(model, i, vbuf.data(), vbuf.size());
                }
                val.assign(vbuf.data(), (size_t) vlen);
            }
            kvs.emplace_back(std::string(kbuf.data(), (size_t) klen), std::move(val));
        }
        std::sort(kvs.begin(), kvs.end());
    }
    ctx.update_u32_le((uint32_t) kvs.size());
    for (const auto & kv : kvs) {
        ctx.update_str(kv.first);
        ctx.update_str(kv.second);
    }

    if (!model_path.empty()) {
        std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
        if (ifs) {
            const std::streamoff fsz = ifs.tellg();
            if (fsz >= 4) {
                ifs.seekg(0);
                const size_t read_n = (size_t) std::min<uint64_t>((uint64_t) fsz, MAX_GGUF_HDR_HASH);
                std::vector<uint8_t> hdr(read_n);
                if (ifs.read(reinterpret_cast<char *>(hdr.data()), (std::streamsize) read_n)) {
                    ctx.update_u64_le((uint64_t) fsz);
                    ctx.update(hdr.data(), hdr.size());
                }
            }
        }
    }

    return ctx.finish();
}

struct layout_geometry {
    std::string arch;
    std::string backend_kind;
    uint32_t    n_layer         = 0;
    uint32_t    n_embd          = 0;
    uint32_t    n_head          = 0;
    uint32_t    n_head_kv       = 0;
    uint32_t    n_embd_k_gqa    = 0;
    uint32_t    n_embd_v_gqa    = 0;
    uint32_t    n_ctx_train     = 0;
    uint32_t    n_ctx_slot      = 0;
    int32_t     type_k          = 0;
    int32_t     type_v          = 0;
    uint32_t    n_swa           = 0;
    uint32_t    n_rs_seq        = 0;
    uint32_t    n_state_cells   = 0;
    uint32_t    source_tp_width = 1;
    uint32_t    state_flags     = 0;
};

struct transfer_receipt {
    uint64_t      session_id            = 0;
    uint64_t      branch_id             = 0;
    uint32_t      n_prompt_tokens       = 0;
    uint32_t      n_decoded_tokens      = 0;
    int32_t       pos_next              = 0;
    int32_t       y0                    = -1;
    uint32_t      stop_reason           = 0;
    uint32_t      rng_seed              = 0;
    uint64_t      rng_step              = 0;
    sha256_digest sampler_config_sha256 = zero_digest();
};

struct envelope_header {
    uint32_t         version                = ENVELOPE_VERSION;
    uint32_t         flags                  = FLAG_NONE;
    sha256_digest    checkpoint_sha256      = zero_digest();
    sha256_digest    tokenizer_sha256       = zero_digest();
    sha256_digest    prompt_token_digest    = zero_digest();
    sha256_digest    all_tokens_digest      = zero_digest();
    sha256_digest    parent_envelope_sha256 = zero_digest();
    layout_geometry  geometry;
    transfer_receipt receipt;
    sha256_digest    payload_sha256         = zero_digest();
};

struct envelope {
    envelope_header          header;
    std::vector<llama_token> tokens;
    std::vector<uint8_t>     target_state;
    std::vector<uint8_t>     draft_state;
    std::vector<uint8_t>     spec_state;
    std::vector<uint8_t>     rng_state;
};

struct expected_target {
    sha256_digest   checkpoint_sha256 = zero_digest();
    sha256_digest   tokenizer_sha256  = zero_digest();
    layout_geometry geometry;
    bool            is_recurrent      = false;
    bool            is_hybrid         = false;
    bool            kv_unified        = true;
    bool            has_draft         = false;
    int32_t         n_vocab           = 0;
};

struct restore_policy {
    bool          require_same_backend        = true;
    bool          require_same_tp_width       = false;
    bool          allow_compact               = false;
    bool          allow_partial_only          = false;
    bool          allow_drop_draft            = false;
    bool          allow_finished              = true;
    bool          has_expected_prompt_digest  = false;
    sha256_digest expected_prompt_digest      = zero_digest();
    bool          has_expected_rng_seed       = false;
    uint32_t      expected_rng_seed           = 0;
    bool          has_expected_sampler_config = false;
    sha256_digest expected_sampler_config     = zero_digest();
};

namespace detail {

inline void push_u32_le(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back((uint8_t) (v & 0xffu));
    out.push_back((uint8_t) ((v >> 8) & 0xffu));
    out.push_back((uint8_t) ((v >> 16) & 0xffu));
    out.push_back((uint8_t) ((v >> 24) & 0xffu));
}

inline void push_i32_le(std::vector<uint8_t> & out, int32_t v) {
    push_u32_le(out, static_cast<uint32_t>(v));
}

inline void push_u64_le(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        out.push_back((uint8_t) ((v >> (i * 8)) & 0xffu));
    }
}

inline void push_bytes(std::vector<uint8_t> & out, const void * p, size_t n) {
    if (n > 0) {
        const auto * b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + n);
    }
}

inline void push_str(std::vector<uint8_t> & out, const std::string & s) {
    push_u32_le(out, (uint32_t) s.size());
    push_bytes(out, s.data(), s.size());
}

inline void push_blob(std::vector<uint8_t> & out, const std::vector<uint8_t> & blob) {
    push_u64_le(out, (uint64_t) blob.size());
    push_bytes(out, blob.data(), blob.size());
}

struct reader {
    const uint8_t * data;
    size_t          size;
    size_t          pos = 0;

    size_t remaining() const { return size - pos; }

    bool read_exact(void * dst, size_t n) {
        if (n > remaining()) {
            return false;
        }
        if (n > 0) {
            std::memcpy(dst, data + pos, n);
            pos += n;
        }
        return true;
    }

    bool read_u32_le(uint32_t & v) {
        uint8_t b[4];
        if (!read_exact(b, 4)) {
            return false;
        }
        v = ((uint32_t) b[0]) |
            ((uint32_t) b[1] << 8) |
            ((uint32_t) b[2] << 16) |
            ((uint32_t) b[3] << 24);
        return true;
    }

    bool read_i32_le(int32_t & v) {
        uint32_t u = 0;
        if (!read_u32_le(u)) {
            return false;
        }
        v = static_cast<int32_t>(u);
        return true;
    }

    bool read_u64_le(uint64_t & v) {
        uint8_t b[8];
        if (!read_exact(b, 8)) {
            return false;
        }
        v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= ((uint64_t) b[i]) << (i * 8);
        }
        return true;
    }

    bool read_str(std::string & s, size_t max_len) {
        uint32_t len = 0;
        if (!read_u32_le(len) || len > max_len || len > remaining()) {
            return false;
        }
        s.assign(reinterpret_cast<const char *>(data + pos), len);
        pos += len;
        return true;
    }

    bool read_blob(std::vector<uint8_t> & blob) {
        uint64_t len = 0;
        if (!read_u64_le(len) || len > remaining()) {
            return false;
        }
        blob.resize((size_t) len);
        if (len > 0) {
            std::memcpy(blob.data(), data + pos, (size_t) len);
            pos += (size_t) len;
        }
        return true;
    }
};

inline bool is_printable_ascii(const std::string & s) {
    if (s.empty() || s.size() > MAX_IDENT_LEN) {
        return false;
    }
    for (unsigned char c : s) {
        if (c < 0x20 || c > 0x7e) {
            return false;
        }
    }
    return true;
}

inline size_t payload_encoded_size(const envelope & env) {
    return 8u + env.tokens.size() * 4u
        + 32u + env.target_state.size() + env.draft_state.size() + env.spec_state.size() + env.rng_state.size();
}

inline sha256_digest hash_payload(const envelope & env) {
    sha256_ctx ctx;
    ctx.update_u64_le((uint64_t) env.tokens.size());
    for (llama_token tok : env.tokens) {
        ctx.update_i32_le((int32_t) tok);
    }
    auto update_blob = [&ctx](const std::vector<uint8_t> & blob) {
        ctx.update_u64_le((uint64_t) blob.size());
        if (!blob.empty()) {
            ctx.update(blob.data(), blob.size());
        }
    };
    update_blob(env.target_state);
    update_blob(env.draft_state);
    update_blob(env.spec_state);
    update_blob(env.rng_state);
    return ctx.finish();
}

inline void append_payload(std::vector<uint8_t> & out, const envelope & env) {
    push_u64_le(out, (uint64_t) env.tokens.size());
    for (llama_token tok : env.tokens) {
        push_i32_le(out, (int32_t) tok);
    }
    push_blob(out, env.target_state);
    push_blob(out, env.draft_state);
    push_blob(out, env.spec_state);
    push_blob(out, env.rng_state);
}

inline bool is_dist_sampler_name(const char * name) {
    if (!name) {
        return false;
    }
    return std::strcmp(name, "dist") == 0 ||
           std::strcmp(name, "+dist") == 0 ||
           std::strcmp(name, "-dist") == 0;
}

inline llama_sampler * find_dist_sampler(llama_sampler * smpl) {
    if (!smpl) {
        return nullptr;
    }
    const char * name = llama_sampler_name(smpl);
    if (is_dist_sampler_name(name)) {
        return smpl;
    }
    if (name && std::strcmp(name, "chain") == 0) {
        const int32_t n = llama_sampler_chain_n(smpl);
        for (int32_t i = n - 1; i >= 0; --i) {
            llama_sampler * child = llama_sampler_chain_get(smpl, i);
            if (child && is_dist_sampler_name(llama_sampler_name(child))) {
                return child;
            }
        }
    }
    return nullptr;
}

} // namespace detail

// Validate structural invariants independent of destination model/context.
inline bool validate_self_consistent(const envelope & env, std::string & err, bool verify_payload_hash = true) {
    const auto & h = env.header;
    if (h.version != ENVELOPE_VERSION) {
        err = "unsupported S1 envelope version";
        return false;
    }
    if ((h.flags & ~FLAG_KNOWN_MASK) != 0u) {
        err = "unknown S1 envelope flag bits set";
        return false;
    }
    if (env.tokens.size() > MAX_TOKENS_CAP) {
        err = "S1 token count exceeds MAX_TOKENS_CAP";
        return false;
    }
    static constexpr uint32_t STATE_FLAGS_HOST_ALLOWED =
        (uint32_t) LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY | (uint32_t) LLAMA_STATE_SEQ_FLAGS_COMPACT;
    if ((h.geometry.state_flags & ~STATE_FLAGS_HOST_ALLOWED) != 0u) {
        err = "S1 state_flags contains unsupported or device-only bits";
        return false;
    }
    if (!detail::is_printable_ascii(h.geometry.arch)) {
        err = "invalid or empty S1 arch identifier";
        return false;
    }
    if (!detail::is_printable_ascii(h.geometry.backend_kind)) {
        err = "invalid or empty S1 backend_kind identifier";
        return false;
    }
    if (h.geometry.n_layer == 0 || h.geometry.n_embd == 0 || h.geometry.n_head == 0) {
        err = "invalid zero geometry dimension in S1 envelope";
        return false;
    }
    if (h.geometry.source_tp_width == 0) {
        err = "invalid zero source_tp_width in S1 envelope";
        return false;
    }
    if (is_zero_digest(h.checkpoint_sha256)) {
        err = "missing checkpoint_sha256 in S1 envelope";
        return false;
    }
    if (is_zero_digest(h.tokenizer_sha256)) {
        err = "missing tokenizer_sha256 in S1 envelope";
        return false;
    }

    const bool flag_compact = (h.flags & FLAG_COMPACT) != 0u;
    const bool sf_compact   = (h.geometry.state_flags & LLAMA_STATE_SEQ_FLAGS_COMPACT) != 0u;
    if (flag_compact != sf_compact) {
        err = "S1 FLAG_COMPACT disagrees with state_flags";
        return false;
    }
    const bool flag_partial = (h.flags & FLAG_PARTIAL_ONLY) != 0u;
    const bool sf_partial   = (h.geometry.state_flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0u;
    if (flag_partial != sf_partial) {
        err = "S1 FLAG_PARTIAL_ONLY disagrees with state_flags";
        return false;
    }

    const bool has_draft = (h.flags & FLAG_HAS_DRAFT) != 0u;
    if (has_draft != !env.draft_state.empty()) {
        err = "S1 FLAG_HAS_DRAFT disagrees with draft_state payload";
        return false;
    }
    const bool has_spec = (h.flags & FLAG_HAS_SPEC) != 0u;
    if (has_spec != !env.spec_state.empty()) {
        err = "S1 FLAG_HAS_SPEC disagrees with spec_state payload";
        return false;
    }
    const bool has_rng = (h.flags & FLAG_HAS_RNG_STATE) != 0u;
    if (has_rng != !env.rng_state.empty()) {
        err = "S1 FLAG_HAS_RNG_STATE disagrees with rng_state payload";
        return false;
    }
    if (!env.tokens.empty() && env.target_state.empty()) {
        err = "S1 envelope has tokens but empty target_state";
        return false;
    }

    const auto & r = h.receipt;
    if (r.n_prompt_tokens > env.tokens.size()) {
        err = "S1 receipt n_prompt_tokens exceeds materialized token count";
        return false;
    }
    if (r.pos_next < 0 || (size_t) r.pos_next != env.tokens.size()) {
        err = "S1 receipt pos_next does not match materialized token count";
        return false;
    }
    const size_t n_decoded_in_kv = env.tokens.size() - r.n_prompt_tokens;
    const bool has_y0 = (h.flags & FLAG_HAS_Y0) != 0u;
    if (has_y0) {
        if (r.y0 < 0) {
            err = "S1 receipt FLAG_HAS_Y0 set with negative y0";
            return false;
        }
        if ((size_t) r.n_decoded_tokens != n_decoded_in_kv + 1) {
            err = "S1 receipt n_decoded_tokens mismatch with y0 pending token";
            return false;
        }
    } else {
        if (r.y0 != -1) {
            err = "S1 receipt y0 must be -1 when FLAG_HAS_Y0 is unset";
            return false;
        }
        if ((size_t) r.n_decoded_tokens != n_decoded_in_kv) {
            err = "S1 receipt n_decoded_tokens mismatch without y0";
            return false;
        }
    }

    if (!valid_stop_reason(r.stop_reason)) {
        err = "S1 receipt stop_reason out of range";
        return false;
    }
    const bool finished = (h.flags & FLAG_FINISHED) != 0u;
    if (finished && r.stop_reason == (uint32_t) stop_reason_code::none) {
        err = "S1 receipt FLAG_FINISHED set with stop_reason=none";
        return false;
    }
    if (!finished && r.stop_reason != (uint32_t) stop_reason_code::none) {
        err = "S1 receipt stop_reason set without FLAG_FINISHED";
        return false;
    }

    const sha256_digest expected_prompt = compute_token_digest(env.tokens, r.n_prompt_tokens);
    if (h.prompt_token_digest != expected_prompt) {
        err = "S1 prompt_token_digest mismatch";
        return false;
    }
    const sha256_digest expected_all = compute_token_digest(env.tokens, env.tokens.size());
    if (h.all_tokens_digest != expected_all) {
        err = "S1 all_tokens_digest mismatch";
        return false;
    }
    if (verify_payload_hash) {
        if (h.payload_sha256 != detail::hash_payload(env)) {
            err = "S1 payload_sha256 mismatch";
            return false;
        }
    }

    return true;
}

// Canonical serializer: computes digests, checks self-consistency, and emits BLLWST01 bytes.
inline bool serialize(envelope & env, std::vector<uint8_t> & out, std::string & err) {
    env.header.version             = ENVELOPE_VERSION;
    env.header.prompt_token_digest = compute_token_digest(env.tokens, env.header.receipt.n_prompt_tokens);
    env.header.all_tokens_digest   = compute_token_digest(env.tokens, env.tokens.size());
    env.header.payload_sha256      = detail::hash_payload(env);

    if (!validate_self_consistent(env, err, /*verify_payload_hash=*/false)) {
        return false;
    }

    out.clear();
    out.reserve(512 + detail::payload_encoded_size(env));
    const auto & h = env.header;
    detail::push_bytes(out, ENVELOPE_MAGIC, 8);
    detail::push_u32_le(out, h.version);
    detail::push_u32_le(out, h.flags);
    detail::push_bytes(out, h.checkpoint_sha256.data(), 32);
    detail::push_bytes(out, h.tokenizer_sha256.data(), 32);
    detail::push_bytes(out, h.prompt_token_digest.data(), 32);
    detail::push_bytes(out, h.all_tokens_digest.data(), 32);
    detail::push_bytes(out, h.parent_envelope_sha256.data(), 32);
    detail::push_str(out, h.geometry.arch);
    detail::push_str(out, h.geometry.backend_kind);
    detail::push_u32_le(out, h.geometry.n_layer);
    detail::push_u32_le(out, h.geometry.n_embd);
    detail::push_u32_le(out, h.geometry.n_head);
    detail::push_u32_le(out, h.geometry.n_head_kv);
    detail::push_u32_le(out, h.geometry.n_embd_k_gqa);
    detail::push_u32_le(out, h.geometry.n_embd_v_gqa);
    detail::push_u32_le(out, h.geometry.n_ctx_train);
    detail::push_u32_le(out, h.geometry.n_ctx_slot);
    detail::push_i32_le(out, h.geometry.type_k);
    detail::push_i32_le(out, h.geometry.type_v);
    detail::push_u32_le(out, h.geometry.n_swa);
    detail::push_u32_le(out, h.geometry.n_rs_seq);
    detail::push_u32_le(out, h.geometry.n_state_cells);
    detail::push_u32_le(out, h.geometry.source_tp_width);
    detail::push_u32_le(out, h.geometry.state_flags);
    detail::push_u64_le(out, h.receipt.session_id);
    detail::push_u64_le(out, h.receipt.branch_id);
    detail::push_u32_le(out, h.receipt.n_prompt_tokens);
    detail::push_u32_le(out, h.receipt.n_decoded_tokens);
    detail::push_i32_le(out, h.receipt.pos_next);
    detail::push_i32_le(out, h.receipt.y0);
    detail::push_u32_le(out, h.receipt.stop_reason);
    detail::push_u32_le(out, h.receipt.rng_seed);
    detail::push_u64_le(out, h.receipt.rng_step);
    detail::push_bytes(out, h.receipt.sampler_config_sha256.data(), 32);
    detail::push_bytes(out, h.payload_sha256.data(), 32);
    detail::append_payload(out, env);
    return true;
}

// Fail-closed deserializer: verifies magic, version, flags, bounds, trailing bytes, payload SHA-256, and digests.
inline bool deserialize(const uint8_t * data, size_t size, envelope & out, std::string & err) {
    out = {};
    if (!data && size > 0) {
        err = "null buffer passed to S1 deserialize";
        return false;
    }
    detail::reader rd { data, size, 0 };

    char magic[8];
    if (!rd.read_exact(magic, 8) || std::memcmp(magic, ENVELOPE_MAGIC, 8) != 0) {
        err = "invalid S1 envelope magic";
        return false;
    }

    auto & h = out.header;
    if (!rd.read_u32_le(h.version)) {
        err = "truncated S1 envelope version";
        return false;
    }
    if (h.version != ENVELOPE_VERSION) {
        err = "unsupported S1 envelope version";
        return false;
    }
    if (!rd.read_u32_le(h.flags)) {
        err = "truncated S1 envelope flags";
        return false;
    }
    if ((h.flags & ~FLAG_KNOWN_MASK) != 0u) {
        err = "unknown S1 envelope flag bits set";
        return false;
    }

    if (!rd.read_exact(h.checkpoint_sha256.data(), 32) ||
        !rd.read_exact(h.tokenizer_sha256.data(), 32) ||
        !rd.read_exact(h.prompt_token_digest.data(), 32) ||
        !rd.read_exact(h.all_tokens_digest.data(), 32) ||
        !rd.read_exact(h.parent_envelope_sha256.data(), 32)) {
        err = "truncated S1 envelope digests";
        return false;
    }

    if (!rd.read_str(h.geometry.arch, MAX_IDENT_LEN) ||
        !rd.read_str(h.geometry.backend_kind, MAX_IDENT_LEN) ||
        !rd.read_u32_le(h.geometry.n_layer) ||
        !rd.read_u32_le(h.geometry.n_embd) ||
        !rd.read_u32_le(h.geometry.n_head) ||
        !rd.read_u32_le(h.geometry.n_head_kv) ||
        !rd.read_u32_le(h.geometry.n_embd_k_gqa) ||
        !rd.read_u32_le(h.geometry.n_embd_v_gqa) ||
        !rd.read_u32_le(h.geometry.n_ctx_train) ||
        !rd.read_u32_le(h.geometry.n_ctx_slot) ||
        !rd.read_i32_le(h.geometry.type_k) ||
        !rd.read_i32_le(h.geometry.type_v) ||
        !rd.read_u32_le(h.geometry.n_swa) ||
        !rd.read_u32_le(h.geometry.n_rs_seq) ||
        !rd.read_u32_le(h.geometry.n_state_cells) ||
        !rd.read_u32_le(h.geometry.source_tp_width) ||
        !rd.read_u32_le(h.geometry.state_flags)) {
        err = "truncated S1 envelope layout geometry";
        return false;
    }

    if (!rd.read_u64_le(h.receipt.session_id) ||
        !rd.read_u64_le(h.receipt.branch_id) ||
        !rd.read_u32_le(h.receipt.n_prompt_tokens) ||
        !rd.read_u32_le(h.receipt.n_decoded_tokens) ||
        !rd.read_i32_le(h.receipt.pos_next) ||
        !rd.read_i32_le(h.receipt.y0) ||
        !rd.read_u32_le(h.receipt.stop_reason) ||
        !rd.read_u32_le(h.receipt.rng_seed) ||
        !rd.read_u64_le(h.receipt.rng_step) ||
        !rd.read_exact(h.receipt.sampler_config_sha256.data(), 32) ||
        !rd.read_exact(h.payload_sha256.data(), 32)) {
        err = "truncated S1 envelope receipt or payload digest";
        return false;
    }

    const size_t payload_offset = rd.pos;
    const size_t payload_size   = rd.remaining();
    const sha256_digest actual_payload_sha = sha256_bytes(data + payload_offset, payload_size);
    if (actual_payload_sha != h.payload_sha256) {
        err = "S1 payload_sha256 verification failed";
        return false;
    }

    uint64_t n_tokens = 0;
    if (!rd.read_u64_le(n_tokens) || n_tokens > MAX_TOKENS_CAP || n_tokens > rd.remaining() / 4u) {
        err = "invalid or truncated S1 token array";
        return false;
    }
    out.tokens.resize((size_t) n_tokens);
    for (uint64_t i = 0; i < n_tokens; ++i) {
        int32_t tok = 0;
        if (!rd.read_i32_le(tok)) {
            err = "truncated S1 token element";
            return false;
        }
        out.tokens[(size_t) i] = (llama_token) tok;
    }

    if (!rd.read_blob(out.target_state) ||
        !rd.read_blob(out.draft_state) ||
        !rd.read_blob(out.spec_state) ||
        !rd.read_blob(out.rng_state)) {
        err = "truncated S1 state blob";
        return false;
    }
    if (rd.remaining() != 0) {
        err = "unexpected trailing bytes in S1 envelope";
        return false;
    }

    // payload_sha256 was already verified over the exact wire payload bytes above.
    return validate_self_consistent(out, err, /*verify_payload_hash=*/false);
}

inline bool deserialize(const std::vector<uint8_t> & bytes, envelope & out, std::string & err) {
    return deserialize(bytes.data(), bytes.size(), out, err);
}

// Fail-closed destination validation before touching GPU KV/recurrent state.
inline bool validate_envelope(const envelope & env, const expected_target & target,
                              const restore_policy & policy, std::string & err,
                              bool verify_payload_hash = true) {
    if (!validate_self_consistent(env, err, verify_payload_hash)) {
        return false;
    }
    const auto & h = env.header;
    const auto & g = h.geometry;
    const auto & t = target.geometry;

    if (h.checkpoint_sha256 != target.checkpoint_sha256) {
        err = "S1 checkpoint_sha256 mismatch";
        return false;
    }
    if (h.tokenizer_sha256 != target.tokenizer_sha256) {
        err = "S1 tokenizer_sha256 mismatch";
        return false;
    }
    if (g.arch != t.arch) {
        err = "S1 architecture mismatch";
        return false;
    }
    if (g.n_layer != t.n_layer || g.n_embd != t.n_embd ||
        g.n_head != t.n_head || g.n_head_kv != t.n_head_kv ||
        g.n_embd_k_gqa != t.n_embd_k_gqa || g.n_embd_v_gqa != t.n_embd_v_gqa) {
        err = "S1 model geometry mismatch";
        return false;
    }
    if (g.type_k != t.type_k || g.type_v != t.type_v || g.n_swa != t.n_swa) {
        err = "S1 KV cache type or SWA layout mismatch";
        return false;
    }
    const bool env_recurrent = (h.flags & FLAG_RECURRENT) != 0u;
    const bool env_hybrid    = (h.flags & FLAG_HYBRID) != 0u;
    if (env_recurrent != target.is_recurrent || env_hybrid != target.is_hybrid) {
        err = "S1 memory family (recurrent/hybrid) mismatch";
        return false;
    }
    if ((target.is_recurrent || target.is_hybrid) && g.n_rs_seq != t.n_rs_seq) {
        err = "S1 recurrent rollback layout (n_rs_seq) mismatch";
        return false;
    }
    if (t.n_ctx_slot > 0 && env.tokens.size() > t.n_ctx_slot) {
        err = "S1 state token count exceeds destination slot context";
        return false;
    }
    if (t.n_ctx_slot > 0 && g.n_state_cells > t.n_ctx_slot) {
        err = "S1 state cell count exceeds destination slot context";
        return false;
    }
    if (policy.require_same_backend && g.backend_kind != t.backend_kind) {
        err = "S1 backend_kind mismatch under same-backend restore policy";
        return false;
    }
    if (policy.require_same_tp_width && g.source_tp_width != t.source_tp_width) {
        err = "S1 TP width mismatch under same-TP restore policy";
        return false;
    }
    if (!policy.allow_compact && (h.flags & FLAG_COMPACT) != 0u) {
        err = "S1 compact state rejected under exact restore policy";
        return false;
    }
    if (!policy.allow_partial_only && (h.flags & FLAG_PARTIAL_ONLY) != 0u) {
        err = "S1 partial-only state rejected under full restore policy";
        return false;
    }
    if (!policy.allow_finished && (h.flags & FLAG_FINISHED) != 0u) {
        err = "S1 finished envelope rejected by restore policy";
        return false;
    }
    if ((h.flags & (FLAG_HAS_DRAFT | FLAG_HAS_SPEC)) != 0u && !target.has_draft && !policy.allow_drop_draft) {
        err = "S1 envelope includes draft or spec state but destination has no draft context";
        return false;
    }
    if (policy.has_expected_prompt_digest && h.prompt_token_digest != policy.expected_prompt_digest) {
        err = "S1 prompt_token_digest does not match caller expectation";
        return false;
    }
    if (policy.has_expected_rng_seed && h.receipt.rng_seed != policy.expected_rng_seed) {
        err = "S1 receipt rng_seed does not match caller expectation";
        return false;
    }
    if (policy.has_expected_sampler_config &&
        h.receipt.sampler_config_sha256 != policy.expected_sampler_config) {
        err = "S1 receipt sampler_config_sha256 mismatch";
        return false;
    }
    if (target.n_vocab > 0) {
        for (llama_token tok : env.tokens) {
            if (tok < 0 || tok >= target.n_vocab) {
                err = "S1 token ID out of destination vocabulary range";
                return false;
            }
        }
        if ((h.flags & FLAG_HAS_Y0) != 0u && h.receipt.y0 >= target.n_vocab) {
            err = "S1 receipt y0 out of destination vocabulary range";
            return false;
        }
    }
    return true;
}

inline uint32_t read_meta_u32(const llama_model * model, const std::string & key, uint32_t fallback) {
    char buf[64] = {};
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) > 0) {
        char * end = nullptr;
        const unsigned long v = std::strtoul(buf, &end, 10);
        if (end != buf && *end == '\0' && v <= UINT32_MAX) {
            return (uint32_t) v;
        }
    }
    return fallback;
}

inline expected_target expected_target_from_context(
        const llama_context * ctx_tgt,
        const llama_context * ctx_dft,
        const std::string   & model_path,
        int32_t               type_k,
        int32_t               type_v,
        bool                  kv_unified,
        uint32_t              tp_width,
        const std::string   & backend_kind) {
    expected_target tgt;
    if (!ctx_tgt) {
        return tgt;
    }
    const llama_model * model = llama_get_model(ctx_tgt);
    const llama_vocab * vocab = model ? llama_model_get_vocab(model) : nullptr;
    if (!model) {
        return tgt;
    }

    char arch_buf[128] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
        tgt.geometry.arch = arch_buf;
    } else {
        tgt.geometry.arch = "unknown";
    }
    tgt.geometry.backend_kind    = backend_kind.empty() ? "unknown" : backend_kind;
    tgt.checkpoint_sha256        = compute_model_fingerprint(model, model_path);
    tgt.tokenizer_sha256         = compute_tokenizer_digest(vocab);
    tgt.geometry.n_layer         = (uint32_t) std::max<int32_t>(0, llama_model_n_layer(model));
    tgt.geometry.n_embd          = (uint32_t) std::max<int32_t>(0, llama_model_n_embd(model));
    tgt.geometry.n_head          = (uint32_t) std::max<int32_t>(0, llama_model_n_head(model));
    tgt.geometry.n_head_kv       = (uint32_t) std::max<int32_t>(0, llama_model_n_head_kv(model));
    const uint32_t default_hd    = tgt.geometry.n_head > 0 ? (tgt.geometry.n_embd / tgt.geometry.n_head) : 0;
    const uint32_t hd_k          = read_meta_u32(model, tgt.geometry.arch + ".attention.key_length", default_hd);
    const uint32_t hd_v          = read_meta_u32(model, tgt.geometry.arch + ".attention.value_length", default_hd);
    tgt.geometry.n_embd_k_gqa    = hd_k * tgt.geometry.n_head_kv;
    tgt.geometry.n_embd_v_gqa    = hd_v * tgt.geometry.n_head_kv;
    tgt.geometry.n_ctx_train     = (uint32_t) std::max<int32_t>(0, llama_model_n_ctx_train(model));
    tgt.geometry.n_ctx_slot      = llama_n_ctx_seq(ctx_tgt);
    tgt.geometry.type_k          = type_k;
    tgt.geometry.type_v          = type_v;
    tgt.geometry.n_swa           = (uint32_t) std::max<int32_t>(0, llama_model_n_swa(model));
    tgt.geometry.n_rs_seq        = llama_n_rs_seq(ctx_tgt);
    tgt.geometry.source_tp_width = std::max<uint32_t>(1, tp_width);
    tgt.is_recurrent             = llama_model_is_recurrent(model);
    tgt.is_hybrid                = llama_model_is_hybrid(model);
    tgt.kv_unified               = kv_unified;
    tgt.has_draft                = (ctx_dft != nullptr);
    tgt.n_vocab                  = vocab ? llama_vocab_n_tokens(vocab) : 0;
    return tgt;
}

// Align a freshly constructed llama_sampler_init_dist(seed) or chain containing dist to rng_step draws bit-for-bit.
inline bool align_dist_sampler_rng(llama_sampler * smpl, uint32_t expected_seed,
                                   uint64_t rng_step, std::string & err) {
    if (!smpl) {
        err = "null sampler passed to align_dist_sampler_rng";
        return false;
    }
    if (rng_step > MAX_TOKENS_CAP) {
        err = "rng_step exceeds MAX_TOKENS_CAP during RNG alignment";
        return false;
    }
    llama_sampler * dist_smpl = detail::find_dist_sampler(smpl);
    if (!dist_smpl) {
        err = "sampler does not contain a dist sampler for RNG alignment";
        return false;
    }
    const uint32_t actual_seed = llama_sampler_get_seed(dist_smpl);
    if (actual_seed != expected_seed) {
        err = "sampler seed mismatch during RNG alignment";
        return false;
    }
    llama_token_data unit = { 0, 0.0f, 1.0f };
    for (uint64_t i = 0; i < rng_step; ++i) {
        unit.logit = 0.0f;
        unit.p     = 1.0f;
        llama_token_data_array arr = { &unit, 1, -1, true };
        llama_sampler_apply(dist_smpl, &arr);
    }
    return true;
}

// Capture a single sequence's state via llama_state_seq_get_data_ext into a validated S1 envelope.
inline bool capture_seq_envelope(
        llama_context                  * ctx_tgt,
        llama_context                  * ctx_dft,
        llama_seq_id                     seq_id,
        const std::vector<llama_token> & tokens,
        const expected_target          & target,
        const transfer_receipt         & receipt,
        bool                             has_y0,
        bool                             finished,
        llama_state_seq_flags            flags,
        const std::vector<uint8_t>     & spec_state,
        const std::vector<uint8_t>     & rng_state,
        const sha256_digest            & parent_envelope_sha256,
        envelope                       & out,
        std::string                    & err) {
    out = {};
    if (!ctx_tgt) {
        err = "null target context in capture_seq_envelope";
        return false;
    }
    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0u) {
        err = "ON_DEVICE state flag is not valid for host S1 envelopes";
        return false;
    }

    const size_t sz_tgt = llama_state_seq_get_size_ext(ctx_tgt, seq_id, flags);
    if (sz_tgt == 0 && !tokens.empty()) {
        err = "llama_state_seq_get_size_ext returned 0 for non-empty sequence";
        return false;
    }
    out.target_state.resize(sz_tgt);
    if (sz_tgt > 0) {
        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, out.target_state.data(), sz_tgt, seq_id, flags);
        if (n_tgt != sz_tgt) {
            err = "llama_state_seq_get_data_ext short write for target state";
            return false;
        }
    }

    if (ctx_dft != nullptr) {
        const size_t sz_dft = llama_state_seq_get_size_ext(ctx_dft, seq_id, flags);
        if (sz_dft > 0) {
            out.draft_state.resize(sz_dft);
            const size_t n_dft = llama_state_seq_get_data_ext(ctx_dft, out.draft_state.data(), sz_dft, seq_id, flags);
            if (n_dft != sz_dft) {
                err = "llama_state_seq_get_data_ext short write for draft state";
                return false;
            }
        }
    }

    out.tokens     = tokens;
    out.spec_state = spec_state;
    out.rng_state  = rng_state;

    auto & h = out.header;
    h.version                = ENVELOPE_VERSION;
    h.flags                  = FLAG_NONE;
    if (!out.draft_state.empty())                        h.flags |= FLAG_HAS_DRAFT;
    if (!out.spec_state.empty())                         h.flags |= FLAG_HAS_SPEC;
    if (has_y0)                                          h.flags |= FLAG_HAS_Y0;
    if (finished)                                        h.flags |= FLAG_FINISHED;
    if ((flags & LLAMA_STATE_SEQ_FLAGS_COMPACT) != 0u)   h.flags |= FLAG_COMPACT;
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)!=0) h.flags |= FLAG_PARTIAL_ONLY;
    if (target.is_recurrent)                             h.flags |= FLAG_RECURRENT;
    if (target.is_hybrid)                                h.flags |= FLAG_HYBRID;
    if (target.kv_unified)                               h.flags |= FLAG_KV_UNIFIED;
    if (!out.rng_state.empty())                          h.flags |= FLAG_HAS_RNG_STATE;

    h.checkpoint_sha256      = target.checkpoint_sha256;
    h.tokenizer_sha256       = target.tokenizer_sha256;
    h.parent_envelope_sha256 = parent_envelope_sha256;
    h.geometry               = target.geometry;
    h.geometry.state_flags   = flags;

    llama_memory_t mem = llama_get_memory(ctx_tgt);
    if (mem) {
        const llama_pos pmax = llama_memory_seq_pos_max(mem, seq_id);
        h.geometry.n_state_cells = pmax >= 0 ? (uint32_t) (pmax + 1) : 0u;
    } else {
        h.geometry.n_state_cells = (uint32_t) tokens.size();
    }

    h.receipt             = receipt;
    h.prompt_token_digest = compute_token_digest(out.tokens, h.receipt.n_prompt_tokens);
    h.all_tokens_digest   = compute_token_digest(out.tokens, out.tokens.size());
    h.payload_sha256      = detail::hash_payload(out);

    return validate_self_consistent(out, err, /*verify_payload_hash=*/false);
}

// Fail-closed restore: validates everything BEFORE mutating dest_seq_id, and rolls back on error.
// When dst_mutated != nullptr, sets *dst_mutated = true iff dest_seq_id GPU memory was touched.
inline bool restore_seq_envelope(
        llama_context         * ctx_tgt,
        llama_context         * ctx_dft,
        llama_seq_id            dest_seq_id,
        const envelope        & env,
        const expected_target & target,
        const restore_policy  & policy,
        std::string           & err,
        bool                    verify_payload_hash = true,
        bool                  * dst_mutated = nullptr) {
    if (dst_mutated) {
        *dst_mutated = false;
    }
    if (!ctx_tgt) {
        err = "null target context in restore_seq_envelope";
        return false;
    }
    if (!validate_envelope(env, target, policy, err, verify_payload_hash)) {
        return false;
    }

    if (dst_mutated) {
        *dst_mutated = true;
    }
    llama_memory_t mem_tgt = llama_get_memory(ctx_tgt);
    if (mem_tgt) {
        llama_memory_seq_rm(mem_tgt, dest_seq_id, -1, -1);
    }
    if (ctx_dft) {
        llama_memory_t mem_dft = llama_get_memory(ctx_dft);
        if (mem_dft) {
            llama_memory_seq_rm(mem_dft, dest_seq_id, -1, -1);
        }
    }

    const llama_state_seq_flags flags = env.header.geometry.state_flags;
    if (!env.target_state.empty()) {
        const size_t n = llama_state_seq_set_data_ext(
            ctx_tgt, env.target_state.data(), env.target_state.size(), dest_seq_id, flags);
        if (n != env.target_state.size()) {
            if (mem_tgt) {
                llama_memory_seq_rm(mem_tgt, dest_seq_id, -1, -1);
            }
            err = "llama_state_seq_set_data_ext failed for target state";
            return false;
        }
    }

    if (!env.draft_state.empty() && ctx_dft != nullptr) {
        const size_t n = llama_state_seq_set_data_ext(
            ctx_dft, env.draft_state.data(), env.draft_state.size(), dest_seq_id, flags);
        if (n != env.draft_state.size()) {
            if (mem_tgt) {
                llama_memory_seq_rm(mem_tgt, dest_seq_id, -1, -1);
            }
            llama_memory_t mem_dft = llama_get_memory(ctx_dft);
            if (mem_dft) {
                llama_memory_seq_rm(mem_dft, dest_seq_id, -1, -1);
            }
            err = "llama_state_seq_set_data_ext failed for draft state";
            return false;
        }
    }

    return true;
}

// Create a branched envelope referencing parent_bytes's SHA-256 lineage with a new branch_id.
inline bool make_branch_envelope(const envelope & parent, const std::vector<uint8_t> & parent_bytes,
                                 uint64_t new_branch_id, envelope & out, std::string & err) {
    out = parent;
    out.header.parent_envelope_sha256 = sha256_bytes(parent_bytes.data(), parent_bytes.size());
    out.header.receipt.branch_id      = new_branch_id;
    out.header.payload_sha256         = detail::hash_payload(out);
    return validate_self_consistent(out, err, /*verify_payload_hash=*/false);
}

// Bounded host-RAM store for suspended S1 envelopes with deterministic LRU eviction.
struct ram_envelope_store {
    struct entry {
        std::string          id;
        sha256_digest        envelope_sha256;
        std::vector<uint8_t> bytes;
    };

    size_t max_bytes  = 2048ull * 1024ull * 1024ull;
    size_t used_bytes = 0;

    std::list<entry> lru;
    std::unordered_map<std::string, std::list<entry>::iterator> index;

    bool put_with_sha(const std::string & id, std::vector<uint8_t> && bytes,
                      const sha256_digest & sha, std::string & err) {
        if (!detail::is_printable_ascii(id)) {
            err = "invalid S1 RAM envelope id";
            return false;
        }
        if (max_bytes == 0 || bytes.size() > max_bytes) {
            err = "S1 envelope exceeds host RAM store budget";
            return false;
        }
        erase(id);
        while (!lru.empty() && bytes.size() > max_bytes - used_bytes) {
            const auto & victim = lru.back();
            used_bytes -= victim.bytes.size();
            index.erase(victim.id);
            lru.pop_back();
        }
        used_bytes += bytes.size();
        lru.push_front(entry { id, sha, std::move(bytes) });
        index[id] = lru.begin();
        return true;
    }

    bool put(const std::string & id, std::vector<uint8_t> bytes, sha256_digest & out_sha, std::string & err) {
        out_sha = sha256_bytes(bytes.data(), bytes.size());
        return put_with_sha(id, std::move(bytes), out_sha, err);
    }

    const entry * get(const std::string & id) {
        auto it = index.find(id);
        if (it == index.end()) {
            return nullptr;
        }
        lru.splice(lru.begin(), lru, it->second);
        return &(*it->second);
    }

    bool erase(const std::string & id) {
        auto it = index.find(id);
        if (it == index.end()) {
            return false;
        }
        used_bytes -= it->second->bytes.size();
        lru.erase(it->second);
        index.erase(it);
        return true;
    }

    size_t count() const { return index.size(); }
};

} // namespace bellows_state
