"""Deterministic, strictly split workloads for C15-A (agent stages) and C15-B (loop passes)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class PromptSpec:
    req_id: int
    session_id: int
    split: str          # "verify", "train", "test", "missing_label"
    stage: str          # known-at-arrival stage label ("" for missing_label)
    domain: str         # "code", "prose", "plan", "debug"
    prompt: str
    n_predict: int
    note: str = ""


def build_inkling_c15b_workload(n_predict: int = 64) -> List[PromptSpec]:
    """Build C15-B workload for Inkling-2-Mini: identical prefixes + 12 train + 12 held-out (code/prose)."""
    specs: List[PromptSpec] = []
    req = 1

    verify_code = (
        "Below is a C++20 lock-free ring buffer header for single-producer single-consumer telemetry. "
        "Continue implementing pop_batch() with acquire-release memory ordering and wrap-around handling.\n\n"
        "```cpp\n"
        "#include <atomic>\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "#include <cstring>\n\n"
        "template <typename T, size_t Capacity>\n"
        "class SpscRing {\n"
        "    static_assert((Capacity & (Capacity - 1)) == 0, \"power of two required\");\n"
        "    alignas(64) std::atomic<size_t> head_{0};\n"
        "    alignas(64) std::atomic<size_t> tail_{0};\n"
        "    T buf_[Capacity];\n"
        "public:\n"
        "    size_t push_batch(const T * src, size_t n) {\n"
        "        const size_t h = head_.load(std::memory_order_relaxed);\n"
        "        const size_t t = tail_.load(std::memory_order_acquire);\n"
        "        const size_t avail = Capacity - (h - t);\n"
        "        const size_t take = n < avail ? n : avail;\n"
        "        const size_t idx = h & (Capacity - 1);\n"
        "        const size_t first = (Capacity - idx) < take ? (Capacity - idx) : take;\n"
        "        std::memcpy(buf_ + idx, src, first * sizeof(T));\n"
        "        if (take > first) std::memcpy(buf_, src + first, (take - first) * sizeof(T));\n"
        "        head_.store(h + take, std::memory_order_release);\n"
        "        return take;\n"
        "    }\n"
        "    size_t pop_batch(T * dst, size_t n) {\n"
    )
    verify_prose = (
        "In the autumn of 1894, coastal hydrographers surveyed the northern estuary after three weeks "
        "of unusually low spring tides exposed submerged timber pilings from an abandoned saltworks. "
        "Their field notes documented sediment strata, channel shift along the eastern shoal, and "
        "the way freshwater runoff from the upland peat marshes altered brackish salinity gradients "
        "between ebb and flood tides. When the chief surveyor compiled the final Admiralty report, "
        "she emphasized three structural lessons for future harbor maintenance:\n\n1."
    )

    for rep in range(2):
        specs.append(PromptSpec(req, 1, "verify", "verify_code", "code", verify_code, 32, f"repeat={rep}"))
        req += 1
    for rep in range(2):
        specs.append(PromptSpec(req, 2, "verify", "verify_prose", "prose", verify_prose, 32, f"repeat={rep}"))
        req += 1

    train_code_prompts = [
        (
            "Implement an iterative Rust radix sort for u64 keys using 8-bit passes and a reusable scratch buffer. "
            "Include histogram prefix sums and early skip for constant bytes.\n\n"
            "```rust\n"
            "pub fn radix_sort_u64(keys: &mut [u64], scratch: &mut [u64]) {\n"
            "    assert_eq!(keys.len(), scratch.len());\n"
            "    if keys.len() <= 1 { return; }\n"
            "    let mut counts = [[0usize; 256]; 8];\n"
            "    for &v in keys.iter() {\n"
            "        for pass in 0..8 {\n"
            "            counts[pass][((v >> (pass * 8)) & 0xff) as usize] += 1;\n"
            "        }\n"
            "    }\n"
            "    let mut src_is_keys = true;\n"
        ),
        (
            "Complete the Python async token-bucket rate limiter with monotonic clock refill, burst cap, "
            "and fair FIFO waiter wakeup.\n\n"
            "```python\n"
            "import asyncio\n"
            "import time\n"
            "from collections import deque\n\n"
            "class AsyncTokenBucket:\n"
            "    def __init__(self, rate_per_sec: float, capacity: float) -> None:\n"
            "        self.rate = float(rate_per_sec)\n"
            "        self.capacity = float(capacity)\n"
            "        self.tokens = float(capacity)\n"
            "        self.last_refill = time.monotonic()\n"
            "        self.waiters: deque[tuple[float, asyncio.Future[None]]] = deque()\n\n"
            "    def _refill(self) -> None:\n"
            "        now = time.monotonic()\n"
            "        elapsed = max(0.0, now - self.last_refill)\n"
            "        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n"
            "        self.last_refill = now\n\n"
            "    async def acquire(self, cost: float = 1.0) -> None:\n"
        ),
        (
            "Write a PostgreSQL query and PL/pgSQL trigger to maintain a materialized rollup table of "
            "hourly sensor percentiles and anomaly counts without full table scans.\n\n"
            "```sql\n"
            "CREATE TABLE sensor_events (\n"
            "    sensor_id   BIGINT NOT NULL,\n"
            "    recorded_at TIMESTAMPTZ NOT NULL,\n"
            "    temp_c      DOUBLE PRECISION NOT NULL,\n"
            "    pressure_pa DOUBLE PRECISION NOT NULL,\n"
            "    flags       INTEGER NOT NULL DEFAULT 0\n"
            ");\n"
            "CREATE TABLE sensor_hourly_rollup (\n"
            "    sensor_id   BIGINT NOT NULL,\n"
            "    bucket_hour TIMESTAMPTZ NOT NULL,\n"
            "    sample_cnt  BIGINT NOT NULL,\n"
            "    temp_sum    DOUBLE PRECISION NOT NULL,\n"
            "    temp_min    DOUBLE PRECISION NOT NULL,\n"
            "    temp_max    DOUBLE PRECISION NOT NULL,\n"
            "    PRIMARY KEY (sensor_id, bucket_hour)\n"
            ");\n"
            "-- Upsert function triggered after batch insert:\n"
            "CREATE OR REPLACE FUNCTION refresh_sensor_rollup()\n"
        ),
        (
            "Finish this Go consistent-hashing ring with bounded load balancing and virtual nodes "
            "using FNV-1a hashing and binary search over sorted ring positions.\n\n"
            "```go\n"
            "package balancer\n\n"
            "import (\n"
            "    \"fmt\"\n"
            "    \"hash/fnv\"\n"
            "    \"sort\"\n"
            "    \"sync\"\n"
            ")\n\n"
            "type vnode struct {\n"
            "    hash uint32\n"
            "    node string\n"
            "}\n\n"
            "type Ring struct {\n"
            "    mu       sync.RWMutex\n"
            "    replicas int\n"
            "    ring     []vnode\n"
            "    loads    map[string]int64\n"
            "    total    int64\n"
            "}\n\n"
            "func (r *Ring) Pick(key string, capFactor float64) (string, error) {\n"
        ),
        (
            "Extend this Metal compute kernel for wave64 block-level FP32 row RMS normalization with "
            "simd_sum reduction and vectorized float4 memory access.\n\n"
            "```metal\n"
            "#include <metal_stdlib>\n"
            "using namespace metal;\n\n"
            "struct RmsParams {\n"
            "    uint n_cols;\n"
            "    float eps;\n"
            "};\n\n"
            "kernel void rms_norm_w64_f32(\n"
            "    device const float4 * x [[buffer(0)]],\n"
            "    device const float4 * w [[buffer(1)]],\n"
            "    device float4 * y [[buffer(2)]],\n"
            "    constant RmsParams & p [[buffer(3)]],\n"
            "    uint row [[threadgroup_position_in_grid]],\n"
            "    uint tid [[thread_index_in_threadgroup]],\n"
            "    uint tpg [[threads_per_threadgroup]]) {\n"
            "    const uint n4 = p.n_cols >> 2;\n"
            "    const uint base = row * n4;\n"
            "    float sum_sq = 0.0f;\n"
        ),
        (
            "Implement the C++ Fenwick tree (Binary Indexed Tree) supporting range-add and point-query "
            "plus lower_bound prefix search for order statistics.\n\n"
            "```cpp\n"
            "#include <cstdint>\n"
            "#include <vector>\n\n"
            "class FenwickTree {\n"
            "    std::vector<int64_t> bit_;\n"
            "public:\n"
            "    explicit FenwickTree(size_t n) : bit_(n + 1, 0) {}\n"
            "    void add(size_t idx, int64_t delta) {\n"
            "        for (size_t i = idx + 1; i < bit_.size(); i += i & (~i + 1)) {\n"
            "            bit_[i] += delta;\n"
            "        }\n"
            "    }\n"
            "    int64_t prefix_sum(size_t idx) const {\n"
            "        int64_t s = 0;\n"
            "        for (size_t i = idx + 1; i > 0; i -= i & (~i + 1)) {\n"
            "            s += bit_[i];\n"
            "        }\n"
            "        return s;\n"
            "    }\n"
            "    size_t lower_bound(int64_t target) const {\n"
        ),
    ]

    train_prose_prompts = [
        (
            "Write a clear historical essay explaining how nineteenth-century submarine telegraph cables "
            "transformed maritime trade, commodity arbitrage, and diplomatic correspondence. "
            "Discuss the engineering challenges of gutta-percha insulation, signal dispersion across "
            "transatlantic distances, and how mirror galvanometers rescued early commercial viability.\n\n"
            "The laying of the first durable transatlantic cable in 1866 changed"
        ),
        (
            "Explain to an educated general reader how circadian rhythms are synchronized across "
            "peripheral organs by the suprachiasmatic nucleus, why blue-wavelength retinal ganglion "
            "cells dominate phase shifting, and how meal timing interacts with liver clock genes "
            "during shift work and rapid eastbound travel.\n\n"
            "Biological timekeeping operates as a hierarchy rather than a single pendulum."
        ),
        (
            "Draft an architectural critique comparing nineteenth-century cast-iron market halls with "
            "contemporary mass-timber civic pavilions. Focus on daylighting, acoustic reverberation "
            "in large public spans, thermal mass, and how structural honesty shapes pedestrian flow.\n\n"
            "Large civic roofs have always negotiated a tension between structural thrift and"
        ),
        (
            "Write an analytical overview of why consensus protocols in geo-distributed databases face "
            "a fundamental latency floor set by speed-of-light propagation and quorum intersection, "
            "contrasting leader-based Raft leases with leaderless EPaxos fast paths under regional failures.\n\n"
            "Distributed agreement is bounded not by processor speed but by geography."
        ),
        (
            "Describe the geological processes that formed the Columbia River Basalt Group, explaining "
            "fissure eruptions, columnar jointing during conductive cooling, and how later Ice Age "
            "Missoula outburst floods carved the Channeled Scablands across eastern Washington.\n\n"
            "Between seventeen and six million years ago, repeated mantle-fed fissures opened"
        ),
        (
            "Summarize the economic mechanisms behind central bank liquidity facilities during banking "
            "panics, contrasting Bagehot's classic lending-at-a-penalty-rate doctrine with modern "
            "collateralized standing repo facilities and moral-hazard safeguards.\n\n"
            "Financial crises test the boundary between temporary illiquidity and underlying insolvency."
        ),
    ]

    test_code_prompts = [
        (
            "Implement a strongly typed TypeScript LRU cache with per-entry TTL expiration, byte-size "
            "eviction budget, and O(1) doubly-linked list promotion without relying on Map insertion hacks.\n\n"
            "```typescript\n"
            "interface Node<K, V> {\n"
            "  key: K;\n"
            "  value: V;\n"
            "  bytes: number;\n"
            "  expiresAt: number;\n"
            "  prev: Node<K, V> | null;\n"
            "  next: Node<K, V> | null;\n"
            "}\n\n"
            "export class ByteTtlLru<K, V> {\n"
            "  private readonly map = new Map<K, Node<K, V>>();\n"
            "  private head: Node<K, V> | null = null;\n"
            "  private tail: Node<K, V> | null = null;\n"
            "  private usedBytes = 0;\n"
            "  constructor(private readonly maxBytes: number) {}\n\n"
            "  get(key: K, nowMs = Date.now()): V | undefined {\n"
        ),
        (
            "Complete this Haskell parser combinator module for arithmetic expressions with operator "
            "precedence climbing, left-associative subtraction, and precise source-span error messages.\n\n"
            "```haskell\n"
            "module ExprParser (Expr(..), ParseError(..), parseExpr) where\n\n"
            "import Data.Char (isDigit, isSpace)\n\n"
            "data Expr\n"
            "  = Lit Int\n"
            "  | Neg Expr\n"
            "  | Add Expr Expr\n"
            "  | Sub Expr Expr\n"
            "  | Mul Expr Expr\n"
            "  | Div Expr Expr\n"
            "  deriving (Eq, Show)\n\n"
            "data ParseError = ParseError { errOffset :: Int, errMsg :: String } deriving (Eq, Show)\n\n"
            "newtype Parser a = Parser { runParser :: Int -> String -> Either ParseError (a, Int, String) }\n\n"
            "instance Functor Parser where\n"
        ),
        (
            "Write a POSIX-safe Bash deployment script for atomic blue-green symlink swaps with "
            "flock locking, SHA-256 artifact verification, healthcheck retries, and automatic rollback.\n\n"
            "```bash\n"
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n\n"
            "RELEASE_DIR=\"${1:?release directory required}\"\n"
            "EXPECTED_SHA=\"${2:?expected sha256 required}\"\n"
            "CURRENT_LINK=\"/srv/app/current\"\n"
            "LOCK_FILE=\"/var/lock/app-deploy.lock\"\n"
            "HEALTH_URL=\"http://127.0.0.1:8080/healthz\"\n\n"
            "exec 9>\"$LOCK_FILE\"\n"
            "flock -n 9 || { echo \"deploy lock held\" >&2; exit 1; }\n\n"
            "rollback() {\n"
        ),
        (
            "Complete this C99 AVX2 256-bit SIMD horizontal int8 dot-product kernel with tail loop "
            "handling and 32-byte aligned accumulation without using any 512-bit ZMM registers.\n\n"
            "```c\n"
            "#include <immintrin.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n\n"
            "int32_t dot_i8_avx2(const int8_t * a, const int8_t * b, size_t n) {\n"
            "    __m256i acc0 = _mm256_setzero_si256();\n"
            "    __m256i acc1 = _mm256_setzero_si256();\n"
            "    size_t i = 0;\n"
            "    for (; i + 32 <= n; i += 32) {\n"
            "        __m128i a_lo = _mm_loadu_si128((const __m128i *)(a + i));\n"
            "        __m128i b_lo = _mm_loadu_si128((const __m128i *)(b + i));\n"
            "        __m256i a16_lo = _mm256_cvtepi8_epi16(a_lo);\n"
            "        __m256i b16_lo = _mm256_cvtepi8_epi16(b_lo);\n"
            "        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a16_lo, b16_lo));\n"
        ),
        (
            "Implement a synthesizable SystemVerilog AXI-Stream skid buffer with zero bubble cycles, "
            "full backpressure isolation on valid/ready handshakes, and synchronous active-low reset.\n\n"
            "```systemverilog\n"
            "module axis_skid_buffer #(\n"
            "    parameter int DATA_W = 64\n"
            ") (\n"
            "    input  logic              clk,\n"
            "    input  logic              rst_n,\n"
            "    input  logic [DATA_W-1:0] s_tdata,\n"
            "    input  logic              s_tvalid,\n"
            "    output logic              s_tready,\n"
            "    output logic [DATA_W-1:0] m_tdata,\n"
            "    output logic              m_tvalid,\n"
            "    input  logic              m_tready\n"
            ");\n"
            "    logic [DATA_W-1:0] skid_data;\n"
            "    logic              skid_valid;\n"
        ),
        (
            "Finish this Swift structured-concurrency actor managing a bounded pool of Metal command "
            "encoders with cancellation-aware checkout and automatic resource reclamation.\n\n"
            "```swift\n"
            "import Foundation\n\n"
            "public actor ResourcePool<Item: Sendable> {\n"
            "    private var available: [Item]\n"
            "    private var waiters: [CheckedContinuation<Item, Error>] = []\n"
            "    private var closed = false\n\n"
            "    public init(items: [Item]) {\n"
            "        self.available = items\n"
            "    }\n\n"
            "    public func acquire() async throws -> Item {\n"
        ),
    ]

    test_prose_prompts = [
        (
            "Write a detailed botanical essay on how desert succulents evolved Crassulacean Acid "
            "Metabolism to decouple nocturnal carbon fixation from daytime photosynthetic light "
            "reactions, reducing transpirational water loss under extreme vapor-pressure deficits.\n\n"
            "Survival in arid basins demands strict economy at every stomatal opening."
        ),
        (
            "Analyze how late-eighteenth-century string quartets shifted voice leading away from "
            "figured-bass continuo accompaniment toward democratic four-part motivic interplay, "
            "citing structural balance in sonata-allegro development sections.\n\n"
            "When the keyboard continuo fell silent in Viennese chamber music, the cello"
        ),
        (
            "Explain the thermodynamic and structural trade-offs between open-cycle gas-generator "
            "rocket engines and full-flow staged-combustion cycles, focusing on turbine inlet "
            "temperatures, seal metallurgy between oxidizer-rich and fuel-rich preburners, and specific impulse.\n\n"
            "Every kilogram of propellant routed around the main combustion chamber carries an efficiency tax."
        ),
        (
            "Discuss the legal principles courts apply when weighing trade-secret protection against "
            "employee mobility in software engineering, distinguishing confidential algorithmic assets "
            "from general professional skill and inevitable-disclosure doctrines.\n\n"
            "Courts have long struggled to draw a bright line between proprietary knowledge and"
        ),
        (
            "Describe how dendrochronology and radiocarbon wiggle-matching work together to anchor "
            "Bronze Age Mediterranean archaeological strata, explaining why volcanic ash horizons and "
            "solar proton spikes provide independent calendar tie-points.\n\n"
            "Absolute chronology transforms isolated excavation trenches into a connected history."
        ),
        (
            "Trace the transition from mechanical rotor cipher machines in the 1940s to public-key "
            "cryptography in the 1970s, emphasizing why key distribution scaled quadratically in "
            "symmetric networks and how trapdoor one-way functions reframed trust.\n\n"
            "Before asymmetric mathematics entered open literature, secure communication remained"
        ),
    ]

    sid = 10
    for p in train_code_prompts:
        specs.append(PromptSpec(req, sid, "train", "code", "code", p, n_predict))
        req += 1
        sid += 1
    for p in train_prose_prompts:
        specs.append(PromptSpec(req, sid, "train", "prose", "prose", p, n_predict))
        req += 1
        sid += 1

    sid = 30
    for p in test_code_prompts:
        specs.append(PromptSpec(req, sid, "test", "code", "code", p, n_predict))
        req += 1
        sid += 1
    for p in test_prose_prompts:
        specs.append(PromptSpec(req, sid, "test", "prose", "prose", p, n_predict))
        req += 1
        sid += 1

    return specs


def _make_agent_session_prompts(project: str, spec: dict, order: List[str], n_predict: int, session_id: int, split: str, start_req: int) -> List[PromptSpec]:
    """Create 4 distinct known-at-arrival workflow stage turns for one engineering session."""
    stage_templates = {
        "plan": (
            "plan",
            (
                f"ROLE: Agent Workflow Stage = PLAN (Architecture & Task Decomposition)\n"
                f"PROJECT: {project}\n"
                f"OBJECTIVE: {spec['goal']}\n"
                f"CONSTRAINTS: {spec['constraints']}\n"
                f"Produce a concise, numbered execution plan with concrete milestones, acceptance checks, "
                f"risk mitigations, and JSON task schema (id, owner, depends_on, verify_cmd).\n\n"
                f"### Execution Plan\n1."
            ),
        ),
        "code_edit": (
            "code",
            (
                f"ROLE: Agent Workflow Stage = CODE_EDIT (Implementation Patch)\n"
                f"PROJECT: {project}\n"
                f"LANGUAGE: {spec['lang']}\n"
                f"Implement the core module function below with strict bounds checks, zero undefined behavior, "
                f"and deterministic error handling.\n\n"
                f"```{spec['lang_tag']}\n{spec['code_stub']}\n"
            ),
        ),
        "debug_log": (
            "debug",
            (
                f"ROLE: Agent Workflow Stage = DEBUG_LOG (Incident & Trace Triage)\n"
                f"PROJECT: {project}\n"
                f"Analyze the failing diagnostic log and register/counter dump below. Identify the exact root cause, "
                f"which invariant broke first, and the minimal patch to verify.\n\n"
                f"```log\n{spec['log_dump']}\n```\n\n"
                f"### Root Cause Analysis\n- First broken invariant:"
            ),
        ),
        "prose_doc": (
            "prose",
            (
                f"ROLE: Agent Workflow Stage = PROSE_DOC (Design Narrative & User Documentation)\n"
                f"PROJECT: {project}\n"
                f"Write a clear, natural-language architectural summary and operator guide explaining "
                f"{spec['doc_topic']}. Avoid raw code blocks; emphasize operational trade-offs, "
                f"failure modes, and capacity planning guidance for readers.\n\n"
                f"## Overview\n"
            ),
        ),
    }
    out: List[PromptSpec] = []
    req_id = start_req
    for st in order:
        domain, text = stage_templates[st]
        out.append(PromptSpec(req_id, session_id, split, st, domain, text, n_predict, note=project))
        req_id += 1
    return out


def build_glm_c15ab_workload(n_predict: int = 32) -> List[PromptSpec]:
    """Build unified C15-A + C15-B + 2x2 factorial workload for GLM-5.4.

    16 complete multi-turn agent sessions (8 train sessions 100..107, 8 completely unseen held-out
    test sessions 200..207), 4 workflow stages per session (plan, code_edit, debug_log, prose_doc),
    varied stage transition orders, plus 2x2 identical-prefix verification requests and 4 unlabeled
    held-out requests (stage='') to test missing-label fallback.
    """
    specs: List[PromptSpec] = []
    req = 1

    verify_code = (
        "Implement a C++ binary search helper returning the first index where sorted keys[i] >= target, "
        "handling empty arrays and duplicate ranges cleanly.\n\n"
        "```cpp\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        "size_t lower_bound_u64(const uint64_t * keys, size_t n, uint64_t target) {\n"
        "    size_t lo = 0, hi = n;\n"
    )
    verify_prose = (
        "Explain why coastal fog forms along eastern boundary ocean currents such as the California "
        "and Benguela currents, describing upwelling of cold subsurface water, marine layer inversions, "
        "and inland afternoon dissipation.\n\n"
        "Along subtropical western continental margins, equatorward winds drive"
    )
    for rep in range(2):
        specs.append(PromptSpec(req, 1, "verify", "verify_code", "code", verify_code, 24, f"repeat={rep}"))
        req += 1
    for rep in range(2):
        specs.append(PromptSpec(req, 2, "verify", "verify_prose", "prose", verify_prose, 24, f"repeat={rep}"))
        req += 1

    train_projects = [
        (
            "Distributed Raft KV Store",
            {
                "goal": "Add linearizable ReadIndex reads without disk fsync on follower relays.",
                "constraints": "Keep Raft term safety, bound stale lease drift < 50 ms, zero extra leader lock contention.",
                "lang": "Rust",
                "lang_tag": "rust",
                "code_stub": (
                    "pub struct ReadIndexState {\n"
                    "    commit_index: u64,\n"
                    "    term: u64,\n"
                    "    pending: Vec<(u64, u64)>, // (req_id, read_idx)\n"
                    "}\n"
                    "impl ReadIndexState {\n"
                    "    pub fn register_read(&mut self, req_id: u64, quorum_acked: bool) -> Option<u64> {"
                ),
                "log_dump": (
                    "2026-11-04T14:22:01.412Z ERROR raft::read_index term=41 commit=184022 applied=183990\n"
                    "  peer=node-3 heartbeat_ack_ms=612.4 lease_expired=true\n"
                    "  ASSERT_FAIL linearizable_read: client_req=99412 returned value_ver=183988 < barrier=184022\n"
                    "  stack: raft::node::step_read -> state_machine::get_raw -> kv_mem::lookup\n"
                    "  counters: leader_changes=2 snapshot_in_flight=0 pending_reads=14"
                ),
                "doc_topic": "how ReadIndex quorums provide linearizable reads while avoiding write-ahead log appends",
            },
        ),
        (
            "Realtime Audio DSP Mixer",
            {
                "goal": "Eliminate audio callback priority inversions and dropouts at 96 kHz / 64-frame buffers.",
                "constraints": "Zero heap allocation on audio thread, bounded SIMD biquad cascade, < 400 us deadline.",
                "lang": "C++20",
                "lang_tag": "cpp",
                "code_stub": (
                    "struct BiquadState { float b0, b1, b2, a1, a2, z1, z2; };\n"
                    "void process_biquad_block(BiquadState & s, float * buf, size_t n_frames) {\n"
                    "    float z1 = s.z1, z2 = s.z2;"
                ),
                "log_dump": (
                    "08:11:44.009 WARN audio_io callback_overrun frames=64 budget_us=666.7 actual_us=1412.3\n"
                    "  xrun_count=7 cpu_core=4 freq_mhz=2900 page_faults_minor=12\n"
                    "  trace: dsp_mix_bus -> std::vector::push_back (malloc_zone_malloc) -> mutex_wait 884us\n"
                    "  denormal_events=41202 flush_to_zero=0"
                ),
                "doc_topic": "real-time audio buffer budgeting, lock-free parameter automation, and denormal prevention",
            },
        ),
        (
            "Copy-on-Write B-Tree Storage Engine",
            {
                "goal": "Implement crash-safe shadow paging with 16 KiB pages and CRC32C checksums.",
                "constraints": "Atomic superblock root swap, zero torn pages, concurrent snapshot readers.",
                "lang": "C",
                "lang_tag": "c",
                "code_stub": (
                    "typedef struct { uint32_t magic; uint32_t n_keys; uint64_t lsn; uint32_t crc; } PageHdr;\n"
                    "int btree_leaf_insert(uint8_t * page, size_t page_sz, uint64_t key, uint64_t val) {\n"
                    "    PageHdr * hdr = (PageHdr *)page;"
                ),
                "log_dump": (
                    "ERROR pager::verify_page page_id=40918 expected_crc=0x8f12c904 actual_crc=0x33a10b72\n"
                    "  superblock_gen=812 active_root=40910 prev_root=40884 fsync_barrier=false\n"
                    "  freelist_overlap: page 40918 freed at gen=811 reused at gen=811 before commit_sync\n"
                    "  snapshot_readers_active=3 min_reader_gen=809"
                ),
                "doc_topic": "copy-on-write page reclamation, snapshot epoch pinning, and superblock double-buffering",
            },
        ),
        (
            "QUIC Multiplexed Transport",
            {
                "goal": "Add stream-level flow control credit auto-tuning over lossy 100 ms RTT links.",
                "constraints": "Honor MAX_STREAM_DATA frames, prevent head-of-line starvation across 32 streams.",
                "lang": "Go",
                "lang_tag": "go",
                "code_stub": (
                    "type StreamWindow struct {\n"
                    "    maxData, consumed, rttMs uint64\n"
                    "    bwBytesPerMs float64\n"
                    "}\n"
                    "func (w *StreamWindow) MaybeEmitMaxData(nowMs uint64) (uint64, bool) {"
                ),
                "log_dump": (
                    "WARN quic::conn cid=7a91f0 stream=12 state=BLOCKED_REMOTE\n"
                    "  cwnd=48120 bytes_in_flight=47980 pacing_rate_mbps=42.1 srtt_ms=114.8\n"
                    "  recv_max_data=65536 delivered=65536 app_read_offset=65536 window_update_sent=0\n"
                    "  ack_eliciting_retransmits=9 pto_count=4"
                ),
                "doc_topic": "decoupling connection congestion windows from per-stream receive buffers in QUIC",
            },
        ),
        (
            "SSA Compiler Register Allocator",
            {
                "goal": "Implement linear-scan live-interval splitting with loop-depth spill weights.",
                "constraints": "Respect callee-saved ABI registers, minimize reload moves inside hot loops.",
                "lang": "C++",
                "lang_tag": "cpp",
                "code_stub": (
                    "struct LiveInterval { uint32_t vreg, start, end; float spill_weight; int phys_reg; };\n"
                    "int choose_spill_victim(const std::vector<LiveInterval> & active, float cur_weight) {\n"
                    "    int best = -1;"
                ),
                "log_dump": (
                    "ICE regalloc::verify fn=matmul_tile_k64 bb=14 inst=208\n"
                    "  vreg %47 assigned phys=r12 clobbered across call @inst=204 (caller-saved mask mismatch)\n"
                    "  active_set_size=15 free_regs=0 spill_slots_used=9\n"
                    "  live_interval %47=[188, 240] weight=124.5 loop_depth=2"
                ),
                "doc_topic": "live-range splitting heuristics and ABI register pressure trade-offs in JIT backends",
            },
        ),
        (
            "Time-Series Gorilla Compression DB",
            {
                "goal": "Pack delta-of-delta timestamps and XOR floats into 2-hour immutable chunks.",
                "constraints": "Sub-2-byte average per point, branch-lean bit reader, safe out-of-order ingestion.",
                "lang": "Python",
                "lang_tag": "python",
                "code_stub": (
                    "class BitWriter:\n"
                    "    def __init__(self) -> None:\n"
                    "        self.buf = bytearray()\n"
                    "        self.cur = 0\n"
                    "        self.nbits = 0\n"
                    "    def write_bits(self, val: int, width: int) -> None:"
                ),
                "log_dump": (
                    "ERROR tsdb::decode_chunk series_id=551902 chunk_id=8821 pos_bit=14209\n"
                    "  timestamp_delta_of_delta=-4294967296 overflow in 32-bit signed zigzag decode\n"
                    "  prev_ts=1761004800000 cur_ts=1761004799500 out_of_order=true\n"
                    "  xor_leading_zeros=31 trailing_zeros=34 (sum 65 > 64)"
                ),
                "doc_topic": "delta-of-delta timestamp encoding, chunk compaction windows, and out-of-order buffers",
            },
        ),
        (
            "GPU Signed-Distance Ray Marcher",
            {
                "goal": "Add hierarchical BVH tile culling and adaptive step relaxation in Metal.",
                "constraints": "Preserve wave64 occupancy >= 512 threads, avoid divergent recursion in threadgroups.",
                "lang": "Metal",
                "lang_tag": "metal",
                "code_stub": (
                    "struct Ray { float3 orig; float3 dir; float tmin; float tmax; };\n"
                    "float march_sdf(Ray r, constant float4 * spheres, uint n_spheres) {\n"
                    "    float t = r.tmin;"
                ),
                "log_dump": (
                    "METAL_PERF_WARN kernel=raymarch_tile_w64 th_max=256 (VGPR spill=48 bytes/thread)\n"
                    "  frame_ms=34.8 target_ms=16.6 active_lanes_avg=19.4/64\n"
                    "  divergence_hotspot: step_loop max_iters=256 early_exit_spread=210\n"
                    "  bvh_stack_depth=32 lds_bytes=49152"
                ),
                "doc_topic": "balancing wave coherence, VGPR occupancy, and bounding-volume culling on discrete GPUs",
            },
        ),
        (
            "Low-Latency Limit Order Book",
            {
                "goal": "Implement price-time priority matching with intrusive doubly-linked price levels.",
                "constraints": "O(1) cancel by order_id, deterministic fill events, zero dynamic allocations per tick.",
                "lang": "C++20",
                "lang_tag": "cpp",
                "code_stub": (
                    "struct Order { uint64_t id; int64_t price; uint32_t qty; Order * prev; Order * next; };\n"
                    "struct PriceLevel { int64_t price; uint64_t total_qty; Order * head; Order * tail; };\n"
                    "uint32_t match_bid(PriceLevel & best_ask, uint32_t incoming_qty) {"
                ),
                "log_dump": (
                    "CRITICAL matcher::invariant_violation seq=9918442 symbol=XYZ\n"
                    "  crossed_book: best_bid=10425 >= best_ask=10420 after modify_order id=771204\n"
                    "  level_total_qty=450 sum_orders=300 delta=150 (phantom liquidity on cancel)\n"
                    "  p99_tick_ns=18400 p999_tick_ns=92100"
                ),
                "doc_topic": "price-time priority invariants, intrusive memory pools, and deterministic replay journals",
            },
        ),
    ]

    test_projects = [
        (
            "Embedded CAN Bus Telemetry Logger",
            {
                "goal": "Buffer 1 Mbps CAN-FD frames over DMA into ring flash sectors with zero dropped IDs.",
                "constraints": "48 KiB SRAM budget, power-loss safe framing, deterministic ISR latency < 15 us.",
                "lang": "C",
                "lang_tag": "c",
                "code_stub": (
                    "typedef struct { uint32_t arb_id; uint8_t dlc; uint8_t data[64]; uint32_t ts_us; } CanFrame;\n"
                    "int can_ring_enqueue_isr(CanFrame * ring, uint16_t mask, volatile uint16_t * wr, uint16_t rd, const CanFrame * f) {"
                ),
                "log_dump": (
                    "FAULT can_dma::rx_fifo_overflow bus=CAN1 bitrate=1000000 drops=19\n"
                    "  isr_lat_max_us=142.0 flash_erase_blocking_ms=38.4\n"
                    "  crc_err_frames=4 bus_off_count=1 tec=128 rec=96\n"
                    "  ring_high_water=255/256 last_arb_id=0x2F4"
                ),
                "doc_topic": "DMA ring buffering, flash wear leveling, and power-fail recovery for automotive telemetry",
            },
        ),
        (
            "Property Graph Join Planner",
            {
                "goal": "Estimate worst-case optimal multi-way join cardinalities for triangle and 4-clique patterns.",
                "constraints": "Sub-5 ms planning time, reuse degree histograms, avoid catastrophic cartesian plans.",
                "lang": "Rust",
                "lang_tag": "rust",
                "code_stub": (
                    "pub struct EdgeStats { pub src_ndv: f64, pub dst_ndv: f64, pub rows: f64 }\n"
                    "pub fn estimate_join_rows(left: &EdgeStats, right: &EdgeStats, shared_ndv: f64) -> f64 {"
                ),
                "log_dump": (
                    "WARN planner::exec_mismatch query_id=q_419 pattern=(a)-[:KNOWS]->(b)-[:WORKS]->(c)<-[:MANAGES]-(a)\n"
                    "  est_rows=1240 actual_rows=8419200 error_ratio=6789x\n"
                    "  chosen_op=HashJoin(build=c) spill_mib=1420 elapsed_ms=11840\n"
                    "  skew_key=org_id:42 freq=0.41 independence_assumption_violated=true"
                ),
                "doc_topic": "cardinality skew in cyclic graph joins and why worst-case optimal leapfrog tries help",
            },
        ),
        (
            "Content-Addressed Backup Daemon",
            {
                "goal": "Chunk files with FastCDC rolling hashes and upload deduplicated encrypted packs.",
                "constraints": "8 KiB avg chunk, bounded RAM index < 256 MiB, resumable partial uploads.",
                "lang": "Go",
                "lang_tag": "go",
                "code_stub": (
                    "const ( minChunk = 2048; maxChunk = 65536; maskS = uint64(0x0003590703530000) )\n"
                    "func findCutPoint(data []byte, gear *[256]uint64) int {\n"
                    "    if len(data) <= minChunk { return len(data) }"
                ),
                "log_dump": (
                    "ERROR backup::verify_pack pack=9f2e11c4 blob_idx=312\n"
                    "  aead_open_failed: tag mismatch on offset=4194304 len=18432\n"
                    "  dedup_index_hits=91402 orphan_blobs=17 pack_refcount_drift=-2\n"
                    "  resume_checkpoint_offset=4190208 misaligned_boundary=4096"
                ),
                "doc_topic": "content-defined chunking boundaries, packfile garbage collection, and authenticated encryption",
            },
        ),
        (
            "WebRTC Delay-Based Congestion Controller",
            {
                "goal": "Smooth one-way delay gradients with a Kalman/trendline filter for 60 fps video.",
                "constraints": "React to queue buildup within 120 ms, avoid starving TCP Reno flows, smooth bitrate steps.",
                "lang": "C++20",
                "lang_tag": "cpp",
                "code_stub": (
                    "struct ArrivalSample { double arrival_ms; double send_ms; };\n"
                    "class TrendlineEstimator {\n"
                    "    double smoothed_delay_ = 0.0, threshold_ = 12.5;\n"
                    "public:\n"
                    "    int update(double recv_delta_ms, double send_delta_ms) {"
                ),
                "log_dump": (
                    "WARN webrtc::gcc state=OVERUSING trend=18.42 threshold=12.50\n"
                    "  target_kbps=4200 -> 1850 oscillation_cycles=11 in 60s\n"
                    "  pkt_loss_frac=0.002 rtt_min_ms=28 rtt_cur_ms=164 queue_delay_ms=136\n"
                    "  encoder_keyframe_burst_bytes=94000 pacing_queue_ms=89"
                ),
                "doc_topic": "delay-gradient congestion sensing, video keyframe pacing, and cross-traffic fairness",
            },
        ),
        (
            "Write-Ahead Log Crash Recovery Engine",
            {
                "goal": "Implement ARIES analysis, redo, and undo phases with compensation log records (CLRs).",
                "constraints": "Idempotent repeated crash recovery, bounded checkpoint truncation, exact LSN ordering.",
                "lang": "Rust",
                "lang_tag": "rust",
                "code_stub": (
                    "#[derive(Clone, Copy)] pub enum LogKind { Update, Commit, Abort, Clr }\n"
                    "pub struct LogRec { pub lsn: u64, pub txn_id: u64, pub prev_lsn: u64, pub undo_next: u64, pub kind: LogKind }\n"
                    "pub fn collect_undo_frontier(records: &[LogRec]) -> Vec<(u64, u64)> {"
                ),
                "log_dump": (
                    "PANIC wal::recovery_undo txn=4012 lsn=882014 page_id=712\n"
                    "  page_lsn=882099 > record_lsn=882014 during second crash replay (missing CLR undo_next)\n"
                    "  dirty_page_table_size=48 active_txns=3 checkpoint_lsn=881200\n"
                    "  redo_applied=814 undo_reverted=19"
                ),
                "doc_topic": "repeating history during WAL redo, compensation log records, and fuzzy checkpoint intervals",
            },
        ),
        (
            "6-DOF Robotic Arm Inverse Kinematics",
            {
                "goal": "Solve damped least-squares Jacobian IK with joint-limit projection at 500 Hz.",
                "constraints": "Handle wrist singularities without torque spikes, converge within 12 iterations.",
                "lang": "Python",
                "lang_tag": "python",
                "code_stub": (
                    "import numpy as np\n\n"
                    "def damped_ls_step(J: np.ndarray, err: np.ndarray, damping: float = 0.05) -> np.ndarray:\n"
                    "    \"\"\"Compute dq = J^T (J J^T + lambda^2 I)^-1 err with adaptive damping.\"\"\""
                ),
                "log_dump": (
                    "ERROR ik_solver::singularity_guard step=4412 cond_J=1.42e7 min_sigma=2.1e-5\n"
                    "  joint_vel_deg_s=[12.4, -8.1, 4.2, 640.8, 19.3, -638.5] limit=180.0\n"
                    "  pos_err_mm=0.84 orient_err_deg=14.2 damping_lambda=0.001 (too small)\n"
                    "  wrist_q5_rad=0.0003 near gimbal lock"
                ),
                "doc_topic": "damped least-squares regularization near kinematic singularities and smooth joint limits",
            },
        ),
        (
            "Recursive DNSSEC Resolver",
            {
                "goal": "Validate NSEC3 denial-of-existence proofs and cache negative TTLs safely.",
                "constraints": "Cap NSEC3 hash iterations <= 50, prevent amplification loops, isolate per-zone quotas.",
                "lang": "TypeScript",
                "lang_tag": "typescript",
                "code_stub": (
                    "export interface CacheEntry { rrset: string[]; expiresAtMs: number; validated: boolean; }\n"
                    "export function clampNegativeTtl(soaMinTtl: number, soaTtl: number, maxCapSec: number): number {"
                ),
                "log_dump": (
                    "WARN dnssec::validate qname=api.staging.example.net qtype=AAAA status=BOGUS\n"
                    "  nsec3_iterations=2500 cpu_ms=48.2 (exceeds RFC9276 cap)\n"
                    "  rrsig_inception=1760900000 rrsig_expiration=1760986400 now=1761001200\n"
                    "  upstream_ns=198.51.100.14 udp_fallback_tcp=true"
                ),
                "doc_topic": "DNSSEC chain validation, negative caching semantics, and CPU exhaustion defenses",
            },
        ),
        (
            "Container Overlay Filesystem Driver",
            {
                "goal": "Optimize copy-up for large sparse files and whiteout directory scans.",
                "constraints": "Preserve POSIX hardlink inode identity, avoid double page-cache copies on read-only layers.",
                "lang": "C",
                "lang_tag": "c",
                "code_stub": (
                    "struct OvlInode { uint64_t ino; int layer_idx; uint32_t flags; uint64_t size; };\n"
                    "int ovl_needs_copy_up(const struct OvlInode * ino, int open_flags) {"
                ),
                "log_dump": (
                    "WARN ovlfs::copy_up_stall pid=18422 file=/var/lib/db/data.bin size_mib=1024\n"
                    "  open_flags=O_RDWR write_bytes=4096 copied_bytes=1073741824 elapsed_ms=2840\n"
                    "  lower_dir_count=14 whiteout_entries=8420 readdir_ms=412\n"
                    "  inode_cache_evictions=19200 page_cache_dup_mib=1024"
                ),
                "doc_topic": "overlay copy-up amplification, whiteout directory merging, and layered image caching",
            },
        ),
    ]

    # Diverse stage orderings across sessions so every transition pair occurs naturally
    orders = [
        ["plan", "code_edit", "debug_log", "prose_doc"],
        ["debug_log", "plan", "code_edit", "prose_doc"],
        ["plan", "debug_log", "code_edit", "prose_doc"],
        ["code_edit", "debug_log", "plan", "prose_doc"],
        ["prose_doc", "plan", "code_edit", "debug_log"],
        ["plan", "code_edit", "prose_doc", "debug_log"],
        ["debug_log", "code_edit", "prose_doc", "plan"],
        ["code_edit", "prose_doc", "debug_log", "plan"],
    ]

    for idx, (proj, spec) in enumerate(train_projects):
        sess = _make_agent_session_prompts(proj, spec, orders[idx % len(orders)], n_predict, 100 + idx, "train", req)
        specs.extend(sess)
        req += len(sess)

    for idx, (proj, spec) in enumerate(test_projects):
        sess = _make_agent_session_prompts(proj, spec, orders[(idx + 3) % len(orders)], n_predict, 200 + idx, "test", req)
        specs.extend(sess)
        req += len(sess)

    # 4 held-out missing-label requests (stage == "") covering all 4 underlying workflows
    unlabeled_prompts = [
        (
            "plan",
            "ROLE: Architecture & Task Decomposition\nPROJECT: Satellite Downlink Scheduler\n"
            "OBJECTIVE: Schedule ground-station contact windows under antenna slew and power limits.\n"
            "Produce a numbered milestone plan with dependencies and JSON schema.\n\n### Execution Plan\n1.",
        ),
        (
            "code",
            "Implement a Python priority queue with O(log n) decrease-key support backed by an index map.\n\n"
            "```python\nclass IndexedMinHeap:\n    def __init__(self) -> None:\n"
            "        self.heap: list[tuple[float, str]] = []\n        self.pos: dict[str, int] = {}\n"
            "    def push_or_decrease(self, key: str, prio: float) -> None:\n",
        ),
        (
            "debug",
            "Analyze the failing diagnostic log below and identify the first broken invariant.\n\n"
            "```log\nERROR nvme_io::submit qid=4 sq_tail=1024 cq_head=1024 timeout_ms=5000\n"
            "  inflight_cmds=256 max_queue_depth=256 irq_coalesce_us=500\n"
            "  completion_stall: MSI-X vector 4 masked after hotplug reset\n```\n\n"
            "### Root Cause Analysis\n- First broken invariant:",
        ),
        (
            "prose",
            "Write a clear technical overview explaining how modern SSD controllers balance garbage "
            "collection write amplification against over-provisioning and trim commands.\n\n## Overview\n",
        ),
    ]
    for domain, text in unlabeled_prompts:
        specs.append(PromptSpec(req, 299, "missing_label", "", domain, text, n_predict, note=f"unlabeled_{domain}"))
        req += 1

    return specs
