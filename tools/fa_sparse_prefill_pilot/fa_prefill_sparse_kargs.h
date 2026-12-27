#ifndef FA_PREFILL_SPARSE_KARGS_H
#define FA_PREFILL_SPARSE_KARGS_H

#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

// Shared host/device argument block for wave64 sparse-index-list prefill FA.
// All 64-bit byte strides are placed first for identical alignment on host and Metal.
typedef struct {
    uint64_t nb01;          // Q stride per query token (bytes)
    uint64_t nb02;          // Q stride per query head (bytes)
    uint64_t nb03;          // Q stride per batch stream (bytes)
    uint64_t nb11;          // K stride per KV row (bytes)
    uint64_t nb12;          // K stride per KV head (bytes)
    uint64_t nb13;          // K stride per KV stream (bytes)
    uint64_t nb21;          // V stride per KV row (bytes)
    uint64_t nb22;          // V stride per KV head (bytes)
    uint64_t nb23;          // V stride per KV stream (bytes)
    uint64_t nb31;          // base mask stride per query row (bytes)
    uint64_t nb32;          // base mask stride per mask head (bytes)
    uint64_t nb33;          // base mask stride per mask stream (bytes)
    uint64_t nbk1;          // indexer_top_k stride per query token (bytes)
    uint64_t nbk2;          // indexer_top_k stride per stream (bytes)

    int32_t  ne01;          // n_batch (query tokens per stream)
    int32_t  ne02;          // n_head_q
    int32_t  ne03;          // n_stream
    int32_t  ne11;          // n_kv (cache length)
    int32_t  ne12;          // n_head_kv
    int32_t  ne13;          // n_kv_stream
    int32_t  ne31;          // base mask rows
    int32_t  ne32;          // base mask heads
    int32_t  ne33;          // base mask streams
    int32_t  n_top_k;       // sparse index list length per query (e.g., 2048)
    int32_t  ne1;           // dst ne1 (= n_head_q)
    int32_t  ne2;           // dst ne2 (= n_batch)
    int32_t  ne3;           // dst ne3 (= n_stream)
    int32_t  gqa;           // ne02 / ne12
    int32_t  n_kv_batch_div;// ne03 / ne13
    int32_t  n_q_tiles;     // (gqa + BQ - 1) / BQ
    int32_t  nwg;           // split-KV partitions (>= 1, <= 128)
    int32_t  has_mask;      // 1 = consult base F16 mask[q, idx] (supports multi-slot/bias); 0 = causal_q_base only
    int32_t  causal_q_base; // >= 0: enforce idx <= causal_q_base + iq1 when has_mask == 0; < 0: no causal cutoff
    int32_t  has_sinks;     // 1 = apply sinks[iq2]

    float    scale;         // attention scale (1 / sqrt(DK))
    float    logit_softcap; // 0 if disabled
} fa_prefill_sparse_kargs;

typedef struct {
    int64_t nrows;          // ne1 * ne2 * ne3
    int32_t nwg;            // split-KV partitions (2..128)
    int32_t dv;             // value head dim (256)
} fa_prefill_sparse_reduce_kargs;

#endif // FA_PREFILL_SPARSE_KARGS_H
