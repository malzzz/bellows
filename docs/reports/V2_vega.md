# Bellows V2: Vega II Duo Peer Copies, 12-Direction macOS Matrix, and the 16 KiB Latency Gap

- **Date:** 2027-01-02
- **Experiment ID:** V2 (`Bellows V2 - Measure Vega peer copies and the 16 KiB latency gap`)
- **Repository & Base Revision:** `malzzz/bellows` at `ce39c0907a7095aa270576d927e59023d510e7f2` (`origin/main`, clean checkout at start; V2 harness `tools/vega_v2/`, versioned matrix `docs/reports/V2_vega_macos_copy_matrix.csv`, and this report currently uncommitted locally pending commit confirmation)
- **OS & Toolchain:** `macOS 26.6.2` (`Build 25G83`), `Apple clang version 21.0.0 (clang-2100.1.1.101)`, `MacOSX.sdk` (stock macOS Metal / `AMDRadeonX5000` stack; zero driver, boot, firmware, or clock modifications)
- **Hardware:** `MacPro7,1` (16-core Intel Xeon W-3245, `176.0 GiB` 4-channel DDR4, 4x AMD Radeon Pro Vega II Duo `gfx906`, `32.0 GiB` HBM2/die = `128 GiB` total)
- **Guard Telemetry:** `51/51` sequential `tools/bellows-gpu-run` executions completed with `status=ok`, `0` AppleSMC safety trips, peak chassis power **`562.21 W`** (`< 1120 W` stop), peak monitored temperature **`45.0 C`** (`< 82 C` stop), peak per-die VRAM delta **`1,280.34 MiB`** (`> 27 GiB` free on every die)
- **Versioned Harness & Matrix:** `tools/vega_v2/vega_v2_probe.mm`, `tools/vega_v2/run_v2.py`, `tools/vega_v2/analyze_v2.py`, `tools/vega_v2/test_v2.py`, `docs/reports/V2_vega_macos_copy_matrix.csv`; raw artifacts under git-ignored `runs/vega/V2/` (`v2_macos_copy_matrix.json`, `v2_macos_copy_matrix.csv`, `v4_handoff_trace.jsonl`, `v4_handoff_manifest.json`, `allreduce_abba.json`)
- **Disposition:** **Complete (Done).** Answers V2's decision question with causal isolation of the slowest verified component, supplies the versioned 12-direction macOS copy matrix for **L0**, delivers the replayable 16 KiB + 64 MiB trace handoff unblocking **V4**, and delivers intra-Duo vs cross-Duo payload costs for **C15-E** and **C15-F**.

---

## 1. Executive Summary & Decision Answer

**Decision question:** *Is the ~600 us small-transfer penalty reproducible on the supported Metal copy path, and what is the slowest verified component?*

**Answer (two-part finding, causally isolated across `165,015` strictly byte-verified transfers with `0` failures and `0` `MTL_DEBUG_LAYER=1` warnings):**

1. **Unidirectional 16 KiB supported remote-source peer blit is FAST at the median (NOT ~600 us).**
   On the confirmed headless Duo B pair (`MTL2 <-> MTL3`), a 100%-byte-checked 16 KiB remote-source blit into local `MTLStorageModePrivate` memory executes in **`69.7 - 80.9 us` wall p50 (`51.6 - 68.4 us` back-to-back)** without events (`peer_blit_nosig`) and **`88.4 - 100.4 us` wall p50 (`64.4 - 97.6 us` back-to-back)** with `MTLSharedEvent` producer-consumer handoff (`peer_blit_handoff`, across matrix `N=100` and V4 trace `N=300` runs). On the GPU itself, the 16 KiB Infinity Fabric blit takes only **`5.28 - 5.44 us` solo** and **`1.95 us/copy` (`8.41 - 8.42 GB/s`)** batched inside one command buffer, scaling to **`48.74 - 48.87 GB/s` one-way useful GPU bandwidth (`48.0 - 48.2 GB/s` wall)** at 64 MiB across all 4 intra-Duo directions. Simultaneously running both directions without events achieves **`83.76 GB/s` aggregate full-duplex wall p50** (`96.6 GB/s` per-die GPU-duration upper bound at `1,389 us`, though p95 wall collapses to `37.8 GB/s` under the kernel-submission cliff below). This narrows the historical unidirectional `~600 us` observation (`ggml-metal-context.m:4036-4042`) to its unsupported compute-shader remote-read path (excluded here per V2 controls).
   - **Tail caveat on unidirectional handoff:** Even unidirectionally, event-synchronized `peer_blit_handoff` hits a quantized **`~325 us`** spike inside `cb_dst.kernelEndTime - cb_dst.kernelStartTime` on `13.3%` (`40/300`) of iterations in the V4 trace (`wall p95 = 406.15 us`; `3->2: 410.81 us`, `0->1: 410.80 us`) versus `host_stage_event` at **`135.42 us` p50 / `177.60 us` p95** (`0/300` > 250 us).

2. **Bidirectional simultaneous supported remote-source peer blits (the real AllReduce exchange pattern) DO reproduce a severe `~530 - 2,109 us` small-transfer penalty (`p95 = 2,299 - 2,729 us`) - and it lives 100% inside `cb.kernelEndTime - cb.kernelStartTime`!**
   Controlled 11-arm single-variable isolation (verified under `MTL_DEBUG_LAYER=1` with `0` warnings, with `ev_done` genuinely omitted from all `no_evdone` arms) on both headless Duo B (`MTL2 <-> MTL3`) and display Duo A (`MTL0 <-> MTL1`) proves:
   - **NOT XGMI / GPU hardware:** `cb.GPUEndTime - cb.GPUStartTime` remains locked at **`5.28 - 5.60 us`** at 16 KiB and **`1,378 - 1,389 us`** at 64 MiB across every arm, even on `2.3 - 4.3 ms` wall iterations.
   - **NOT `MTLSharedEvent` synchronization:** Bidirectional event-only handshakes (`10_bidir_event_only_no_blit`, 4 CBs, zero remote views) complete in **`57.2 us` p50 / `79.6 us` p95** (`60.4 / 84.8 us` on Duo A) with zero spikes.
   - **NOT `ev_done` back-pressure:** Truly omitting both `ev_done` wait and `ev_done` signal (`4_bidir_blit_only_no_evdone`: `2,042.6 / 2,298.7 us` Duo B, `2,108.9 / 2,330.0 us` Duo A) reproduces the exact same cliff as `5_bidir_blit_only_with_evdone` (`2,041.5 / 2,319.3 us` Duo B, `2,037.0 / 2,335.9 us` Duo A).
   - **NOT host-staged blits + events:** Bidirectional host-staged blits (`11_bidir_host_stage_blit_only`, 4 CBs, zero remote views) complete in **`147.6 us` p50 / `187.9 us` p95** (`144.6 / 178.7 us` Duo A) with zero 2 ms spikes.
   - **IS `cb.kernelEndTime - cb.kernelStartTime` on concurrent `remoteView` command buffers:** Simultaneous bidirectional `remoteView` blits stall inside the macOS Metal / `IOAccelerator` kernel submission interval by **`~960 - 2,214 us`** on **both** Duos and at **both `16 KiB` (`2,037 - 2,109 us` p50 pure blit; `526 - 583 us` p50 / `2,585 - 2,729 us` p95 in full 2-die exchange)** and **`64 MiB` (`3,479 - 3,504 us` = `1,381 - 1,386 us` GPU + `~2,100 us` kernel stall)**. Even with **zero `MTLSharedEvent`s** (`9_bidir_peer_blit_no_events`), simultaneous bidirectional remote blits still hit `1,916 - 2,010 us` `kernel_us` stalls at p95 (`16 KiB` p95 `2,034 - 2,216 us`, max `2,378 - 2,401 us`; `64 MiB` p95 `3,552 us`). Serializing the two directions half-duplex (`8_bidir_blit_halfduplex_seq`) drops 16 KiB median wall **`12.7x`** (`2,042.6 -> 160.6 us`) while retaining the `~332 us`/dir tail.
   - **Attribution boundary:** The slowest verified component is unequivocally `cb.kernelEndTime - cb.kernelStartTime` during macOS kernel-side `remoteView` command-buffer scheduling. Without kernel DTrace or `AMDRadeonX5000` / `IOAccelerator` source inspection, the exact internal lock or timer backoff mechanism inside the kernel driver remains unresolved for V4/V6.

3. **Decode-size exchange vs Bellows One-Shot F16 at identical precision:**
   Both standalone checked 2-die exchanges (`max_abs_err = 0.0e+00`, identical F16-wire and F32-wire controls) and live `bellows-llama/build/bin/test-backend-allreduce` paired ABBA (`18/18` PASS, identical `nmse = 1.74e-08` F16 / `0.00e+00` F32, verified dispatch banners & counters on every arm) confirm **One-Shot F16 beats supported peer-blit F16 by `3.0x - 3.6x` across `16 KiB - 256 KiB`** (`106 - 134 us` vs `373 - 449 us` in `test-backend-allreduce` Duo B; `164 - 178 us` serial / `103 - 106 us` pipelined vs `526 - 583 us` serial / `247 - 483 us` pipelined standalone). Peer-blit F16 crosses over around **`1 MiB` (`262,144` F32 elements)** and dominates bulk prefill (`4 - 64 MiB`), reaching **`32.27 GB/s` busbw** on Duo B and **`10.10 GB/s` busbw** on 4-die TP4 Hierarchical 2x2.

---

## 2. Hardware Topology, Peer Eligibility, Clock Domains, & Timing Definitions

### 2.1 Live 4-Die Enumeration (`runs/vega/V2/topology.json`)

| Metal Index | `IORegistryEntryID` | PCI ID (`pcidebug`) | Display Role (`CGDirectDisplay`) | `MTLDevice.isHeadless` | `peerGroupID` == `XGMI_HiveID` | `peerIndex / Count` | `XGMI_HiveSize / Enabled` | `ATY,vram_base` | Budget / `maxBufferLength` |
|---|---|---|---|---|---|---:|---|---|---|
| `MTL0` | `0x0000000100000ca3` | `0x1000007a0` (`26:0:0`) | `headless` (Duo A) | `false`* | `4647982285908506405` (match) | `1 / 2` | `2 / true` | `0x88_0000_0000` | `32.0 GiB` / `3.50 GiB` |
| `MTL1` | `0x0000000100000ca7` | `0x1000007a4` (`29:0:0`) | **`DISPLAY`** (Duo A) | `false`* | `4647982285908506405` (match) | `0 / 2` | `2 / true` | `0x80_0000_0000` | `32.0 GiB` / `3.50 GiB` |
| `MTL2` | `0x0000000100000cac` | `0x1000006da` (`14:0:0`) | `headless` (Duo B) | `false`* | `9354473006829883129` (match) | `0 / 2` | `2 / true` | `0x80_0000_0000` | `32.0 GiB` / `3.50 GiB` |
| `MTL3` | `0x0000000100000caa` | `0x1000006d6` (`11:0:0`) | `headless` (Duo B) | `false`* | `9354473006829883129` (match) | `1 / 2` | `2 / true` | `0x88_0000_0000` | `32.0 GiB` / `3.50 GiB` |

*\*Important macOS trap: `MTLDevice.isHeadless` returns `false` for all 4 Vega II Duo dies on MacPro7,1 (`hasUnifiedMemory = false` on all 4). Display ownership MUST be identified via `CGDirectDisplayCopyCurrentMetalDevice(CGMainDisplayID())`, confirming Duo B (`MTL2`, `MTL3`) as the headless peer pair.*

### 2.2 All 12 Ordered Pairs: `newRemoteBufferViewForDevice:` Eligibility

Probed with `64 KiB` `MTLResourceStorageModePrivate` source buffers across all 12 ordered `(src, dst)` pairs (`runs/vega/V2/topology.json`):

| Topology Class | Ordered Pairs (Count) | `same_peer_group` & `same_xgmi_hive` | `newRemoteBufferViewForDevice:` Result | First View Creation (us) | V2 Path Policy |
|---|---|---|---|---:|---|
| `intra_duo_headless` (Duo B) | `2->3`, `3->2` (2) | `true` / `true` | **`available`** (`view != nil`, `remoteStorageBuffer == src`) | `6.64`, `6.05` | Peer blit eligible + host staging control |
| `intra_duo_display` (Duo A) | `0->1`, `1->0` (2) | `true` / `true` | **`available`** (`view != nil`, `remoteStorageBuffer == src`) | `14.74`, `8.46` | Peer blit eligible + host staging control |
| `cross_duo` | `0->2`, `0->3`, `1->2`, `1->3`, `2->0`, `2->1`, `3->0`, `3->1` (8) | `false` / `false` | **`unavailable`** (`nil` returned immediately) | `0.046 - 0.521` | Explicitly marked `unavailable`; cross-Duo host staging kept explicit (never labeled peer) |

### 2.3 Per-Device Clock Domains & Timing Definitions

All 4 dies report `supports_sample_timestamps = true`, `supports_timestamp_counter_set = true`, and `supports_blit_boundary_ts = true`. Sampling `[dev sampleTimestamps:&cpu gpuTimestamp:&gpu]` across a 2 - 3 ms interval in `runs/vega/V2/topology.json` revealed:
- Raw GPU timestamp counters are offset by `+26.24 to +27.62 s` relative to host `cpu_ts` and **differ across the 4 dies by up to `1.365 s`** (`MTL0: 216804.36 s`, `MTL1: 216805.09 s`, `MTL2: 216805.02 s`, `MTL3: 216803.73 s`).
- Short-window `gpu_delta / cpu_delta` ratio was `1.000135` (`MTL0`), `0.999996` (`MTL1`), `1.000027` (`MTL2`), and `1.000070` (`MTL3`).
- `MTLCommandBuffer.GPUStartTime` is converted by Metal into `CACurrentMediaTime()` host seconds (`cb_gpu_start_s - ca_media_time_s = 0.150 - 0.262 ms` for an empty CB).
- **Strict clock rule enforced throughout V2:** All wall and host-timeline intervals use one host monotonic clock (`mach_absolute_time()` scaled by `mach_timebase_info`). GPU and kernel intervals are computed strictly **within the same command buffer on a single device** and are **never subtracted across different devices**:
  - `wall_us`: Host monotonic time from pre-encode iteration start to `[cb_dst waitUntilCompleted]` return (payload generation, upload, poison, and verification run strictly outside the timer).
  - `encode_commit_us`: Host monotonic time from iteration start to final `[cb commit]` return (for `host_stage_cpu`/`host_stage_memcpy`, includes the intervening `[cb_src waitUntilCompleted]`).
  - `src_gpu_us` / `dst_gpu_us`: Same-device `(cb.GPUEndTime - cb.GPUStartTime) * 1e6`.
  - `src_kernel_us` / `dst_kernel_us`: Same-device `(cb.kernelEndTime - cb.kernelStartTime) * 1e6` (macOS `IOAccelerator` kernel submission/event-wait interval).
  - **One-way useful GB/s (SI `1e9` B/s):** `useful_bytes / (seconds * 1e9)`. Counts the logical payload size **once** even for 2-hop host staging (`src -> host -> dst`), matching L0 and V2 requirements.

### 2.4 Reconciling Prior Verified Measurements

- `skills/gfx906-metal-hardware/measured.md` reports `32.1 - 32.5 GB/s` intra-Duo AllReduce busbw and `5.48 GB/s` cross-Duo AllReduce alg/busbw (bidirectional F16-staged AllReduce), plus `880 - 892 GB/s` HBM2 bandwidth (read-only/compute). V2 reproduces both collectives verbatim (`32.27 GB/s` Duo B peer F16 AllReduce, `5.35 GB/s` cross-Duo host F16 AllReduce at 64 MiB) and fills the missing directed copy matrix: **one-way intra-Duo XGMI peer blit is `48.8 GB/s`** (`83.8 GB/s` full-duplex wall p50 / `96.6 GB/s` per-die GPU-duration upper bound without events, subject to p95 kernel stalls), **one-way same-device HBM2 blit is `372 - 385 GB/s`** (`744 - 770 GB/s` aggregate R+W), and **one-way host-staged copy is `5.76 GB/s` serial / `9.09 - 9.99 GB/s` pipelined** (consistent with C15-G's `9.65 - 10.26 GiB/s` = `10.38 - 11.02 GB/s` single-direction PCIe H2D).

---

## 3. Independent Payload Validation & Kill-the-Mutant Audit

Every timed transfer allocates `[4096 B HEAD_GUARD | payload_size | 4096 B TAIL_GUARD]` in `MTLResourceStorageModePrivate` memory (testing non-zero page-aligned offset `4096`). Before every iteration (outside timing), the harness writes a fresh deterministic payload keyed by `(src_reg, dst_reg, path_id, seq, slot)` onto `src_priv[slot]` (2-slot ring exercising slot reuse on every iteration) and writes a distinct `0xDEAD...BEEF` poison pattern plus fresh sequence-keyed head and tail guards onto `dst_priv[slot]`. After completion (outside timing), an independent shared readback verifies **100% of payload bytes** (header, every 64-bit word, trailer) and **100% of both 4 KiB guard regions**. Zero-byte control ops (`empty_cb_single`, `empty_blit_enc_single`, `event_same_dev`, `event_only_xdev`, `10_bidir_event_only_no_blit`) keep `verify_pass = 0` so transfer verification counts never include empty submissions.

### Kill-the-Mutant Validator Verification (`runs/vega/V2/selftest_duo_b.json`, `MTL_DEBUG_LAYER=1`)

Executed on confirmed headless Duo B (`MTL2 -> MTL3`, `--strict-die-isolation`, `0` Metal validation warnings):

| Self-Test Case | Injected Condition | Expected / Detected Code | Result |
|---|---|---|---|
| `clean_peer_and_slot_reuse` | Valid `seq=1` then `seq=2` overwriting identical `slot=0` | `OK` | **PASS** |
| `mutant_stale_data_rejected` | Skip blit on `seq=3` while updating guards (leaves `seq=2`) | `STALE_DATA` (`seq got=2 want=3`) | **PASS** |
| `mutant_partial_copy_rejected` | Copy `size - 64` bytes (trailing 64 B poisoned) | `PARTIAL_OR_CORRUPT_PAYLOAD` (byte `16320`) | **PASS** |
| `mutant_wrong_direction_rejected` | Send `MTL3->MTL2` tagged payload on `MTL2->MTL3` | `WRONG_DEVICE_OR_DIRECTION` | **PASS** |
| `mutant_head_guard_rejected` | Shift destination offset `-8 B` into head guard | `HEAD_GUARD_CORRUPTED` (word `511`) | **PASS** |
| `mutant_tail_guard_rejected` | Shift destination offset `+8 B` into tail guard | `TAIL_GUARD_CORRUPTED` (word `0`) | **PASS** |
| `mutant_unwritten_poison_rejected` | Skip blit after poisoning destination | `UNWRITTEN_POISON` | **PASS** |

Additional `MTL_DEBUG_LAYER=1` validation runs (`pilot16k_debuglayer.json`, `exchange_dbg_duo_b.json`, `bidir_iso_dbg_duo_b.json`) passed with **`0` Metal API validation warnings** and **`0` verification failures**. Across the entire formal V2 campaign: **`128,208` matrix + `17,659` decomp16k + `2,600` bidir_iso + `16,548` exchange = `165,015` strictly byte-verified transfers, `0` failures**.

---

## 4. First-Use Setup vs Warm Steady-State Costs (`runs/vega/V2/setup_all.json`)

Measured separately from transfer timing across Duo B (`2->3`, `3->2`), Duo A (`0->1`, `1->0`), and Cross-Duo (`2->0`, `0->2`):

| Payload Size | Private Buffer Alloc (1st, us) | Remote View 1st (us, intra-Duo) | Remote View Warm p50 / p95 (us, `n=40`/`12`) | Host Stage Alloc 1st (us, `posix_memalign` + touch + 2x `NoCopy`) | Host Stage Alloc Warm p50 / p95 (us) |
|---|---:|---:|---:|---:|---:|
| `16 KiB` | `24.3 - 41.6` | `16.5 - 23.5` | `4.0 - 4.4 / 5.6 - 6.3` | `29.6 - 49.4` | `10.8 - 12.0 / 17.4 - 21.4` |
| `1 MiB` | `12.2 - 16.2` | `7.2 - 9.3` | `4.1 - 4.3 / 5.7 - 6.1` | `488.0 - 549.3` | `91.1 - 102.1 / 487.8 - 523.8` |
| `10.78 MiB` | `18.2 - 24.9` | `8.6 - 12.2` | `4.3 - 4.7 / 5.5 - 6.6` | `5,000.2 - 5,496.4` | `443.1 - 457.2 / 466.4 - 506.5` |
| `64 MiB` | `37.6 - 46.3` | `9.9 - 13.6` | `5.1 - 6.3 / 7.0 - 8.3` | `29,077.7 - 30,640.1` | `2,871.2 - 3,133.3 / 2,958.8 - 3,293.9` |

- **Takeaways:** (1) `newRemoteBufferViewForDevice:` creation is fast and size-insensitive (`4.0 - 6.3 us` warm), yet creating an uncached view per transfer (`peer_blit_new_view` in Sec. 6) adds **`+56 us` total wall time** (`100.4 -> 156.6 us`) due to driver map/unmap teardown overhead; caching views (as Bellows `ggml_metal_cpy_xdev_peer` does) is essential. (2) First-touch host staging allocation scales linearly with size (`~29 - 31 ms` at 64 MiB due to `MAP_ANON` zero-fill faults + dual IOMMU mapping), confirming host staging rings must be persistent and reused.

---

## 5. Full 12-Direction + 4-Self macOS Copy Matrix (L0 Baseline)

Versioned machine-readable CSV: `docs/reports/V2_vega_macos_copy_matrix.csv` (byte-identical to `runs/vega/V2/v2_macos_copy_matrix.csv` and paired with full JSON stats in `runs/vega/V2/v2_macos_copy_matrix.json`; `576` cells, `128,208` byte-verified transfers, `0` failures). Sample counts per cell: `N=100` serial (`<= 1 MiB`), `N=40` (`3.47 - 10.78 MiB`), `N=20` (`64 MiB`); batched `K=32 x 12` (`<= 1 MiB`), `K=16 x 8` (`3.47 - 10.78 MiB`), `K=8 x 6` (`64 MiB`).

### 5.1 Summary by Topology, Path, and Payload Size (All Core Sizes + C15 Sizes, Median Across Pairs)

| Topology & Path | Size | Cold 1st (us) | Serial Wall p50 / p95 (us) | B2B p50 (us) | `srcGPU` / `dstGPU` p50 (us) | Serial Useful GB/s | Batched 1-CB GPU (us / GB/s) | Pipelined Wall (us / GB/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`same_dev` (`0->0..3->3`, 4 dies)** | `4 KiB` | `291.5` | `60.6 / 82.5` | - | `- / 6.72` | `0.068` | `4.00 / 1.02` | - |
| `same_dev_blit` | `16 KiB` | `64.7` | `58.2 / 76.0` | `54.7` | `- / 6.80` | `0.282` | `4.08 / 4.01` | - |
| `same_dev_blit` | `24 KiB` | `63.3` | `58.2 / 78.5` | - | `- / 6.88` | `0.422` | `4.14 / 5.93` | - |
| `same_dev_blit` | `96 KiB` | `67.1` | `58.4 / 75.3` | - | `- / 7.36` | `1.684` | `4.47 / 21.99` | - |
| `same_dev_blit` | `256 KiB` | `68.2` | `62.5 / 83.9` | - | `- / 7.92` | `4.197` | `4.82 / 54.34` | - |
| `same_dev_blit` | `1 MiB` | `71.1` | `66.3 / 88.0` | - | `- / 9.92` | `15.806` | `6.80 / 154.16` | - |
| `same_dev_blit` | `3.47 MiB` | `99.1` | `179.4 / 229.6` | - | `- / 16.32` | `20.284` | `12.92 / 281.59` | - |
| `same_dev_blit` | `10.78 MiB` | `146.9` | `215.9 / 245.8` | - | `- / 36.56` | `52.382` | `32.66 / 346.17` | - |
| `same_dev_blit` | `64 MiB` | `379.3` | `384.8 / 425.9` | `247.0` | `- / 179.76` | `174.420` | **`176.02 / 381.27`** | - |
| **`intra_duo_headless` (`2->3, 3->2`)** | `4 KiB` | `122.4` | `69.3 / 103.0` | - | `- / 5.12` | `0.059` | `1.55 / 2.64` | - |
| `peer_blit_nosig` (no event) | `16 KiB` | `116.2` | **`69.7 / 99.3`** | **`51.6`** | `- / 5.44` | `0.236` | **`1.95 / 8.41`** | - |
| `peer_blit_nosig` | `256 KiB` | `113.5` | `76.6 / 110.5` | - | `- / 11.04` | `3.427` | `6.88 / 38.07` | - |
| `peer_blit_nosig` | `1 MiB` | `130.6` | `99.1 / 130.1` | - | `- / 27.12` | `10.584` | `22.97 / 45.66` | - |
| `peer_blit_nosig` | `10.78 MiB` | `419.3` | `331.2 / 368.1` | - | `- / 237.20` | `34.135` | `232.98 / 48.52` | - |
| `peer_blit_nosig` | `64 MiB` | `1,666.6` | `1,522.0 / 1,573.0` | `1,492.3` | `- / 1,379.60` | `44.093` | **`1,376.26 / 48.76`** | - |
| **`intra_duo_headless` (`2->3, 3->2`)** | `4 KiB` | `150.6` | `95.9 / 398.6` | - | `2.94 / 5.12` | `0.043` | `1.55 / 2.64` | `43.03 / 0.10` |
| `peer_blit_handoff` (with event) | `16 KiB` | `291.6` | **`88.4 / 258.9`** | **`64.4`** | `2.67 / 5.52` | `0.186` | `1.95 / 8.42` | `29.72 / 0.55` |
| `peer_blit_handoff` | `24 KiB` | `137.1` | `92.5 / 405.7` | - | `2.51 / 5.60` | `0.266` | `2.02 / 12.19` | `28.02 / 0.88` |
| `peer_blit_handoff` | `96 KiB` | `144.2` | `98.0 / 405.1` | - | `2.59 / 7.60` | `1.003` | `3.53 / 27.82` | `30.69 / 3.21` |
| `peer_blit_handoff` | `256 KiB` | `141.1` | `104.0 / 406.8` | - | `2.64 / 10.96` | `2.526` | `6.88 / 38.08` | `33.52 / 7.82` |
| `peer_blit_handoff` | `1 MiB` | `154.4` | `120.2 / 427.1` | - | `2.69 / 26.96` | `8.730` | `22.97 / 45.64` | `49.22 / 21.31` |
| `peer_blit_handoff` | `3.47 MiB` | `217.4` | `184.1 / 225.5` | - | `2.76 / 80.36` | `19.777` | `76.08 / 47.81` | `114.18 / 31.86` |
| `peer_blit_handoff` | `10.78 MiB` | `581.2` | **`353.8 / 424.2`** | - | `2.72 / 237.28` | `31.954` | `233.01 / 48.52` | `272.31 / 41.52` |
| `peer_blit_handoff` | `64 MiB` | `1,813.0` | `1,537.0 / 1,822.0` | `1,505.8` | `2.12 / 1,378.88` | `43.662` | **`1,375.45 / 48.79`** | **`1,442.70 / 46.52`** |
| **`intra_duo_display` (`0->1, 1->0`)** | `4 KiB` | `230.5` | `90.9 / 263.6` | - | `3.04 / 5.20` | `0.045` | `1.56 / 2.63` | `47.11 / 0.09` |
| `peer_blit_handoff` (with event) | `16 KiB` | `128.9` | `85.8 / 396.2` | `67.5` | `2.56 / 5.52` | `0.191` | `1.96 / 8.35` | `33.30 / 0.50` |
| `peer_blit_handoff` | `256 KiB` | `196.2` | `93.8 / 398.3` | - | `2.56 / 11.04` | `2.796` | `6.87 / 38.14` | `34.77 / 7.56` |
| `peer_blit_handoff` | `1 MiB` | `161.5` | `119.5 / 431.1` | - | `2.99 / 27.12` | `8.775` | `22.93 / 45.72` | `49.04 / 21.38` |
| `peer_blit_handoff` | `10.78 MiB` | `607.1` | `353.3 / 675.3` | - | `4.47 / 236.88` | `32.003` | `232.79 / 48.56` | `272.80 / 41.44` |
| `peer_blit_handoff` | `64 MiB` | `1,764.8` | `1,556.4 / 1,870.3` | `1,550.6` | `3.32 / 1,376.84` | `43.121` | `1,396.61 / 48.09` | `1,448.01 / 46.35` |
| **`intra_duo_headless` (`2->3, 3->2`)** | `4 KiB` | `226.5` | `123.8 / 158.2` | - | `5.16 / 6.24` | `0.033` | - | `40.20 / 0.10` |
| `host_stage_event` (explicit) | `16 KiB` | `210.7` | `122.3 / 158.5` | `123.6` | `6.00 / 7.40` | `0.134` | - | `38.33 / 0.43` |
| `host_stage_event` | `256 KiB` | `272.1` | `161.6 / 192.1` | - | `23.20 / 28.12` | `1.622` | - | `59.87 / 4.38` |
| `host_stage_event` | `1 MiB` | `496.4` | `303.7 / 350.0` | - | `88.24 / 93.68` | `3.453` | - | `135.54 / 7.74` |
| `host_stage_event` | `10.78 MiB` | `3,239.0` | `2,080.5 / 2,203.0` | - | `943.80 / 971.00` | `5.434` | - | `1,194.23 / 9.47` |
| `host_stage_event` | `64 MiB` | `18,910.1` | `11,655.6 / 12,142.5` | `11,636.2` | `5,662.2 / 5,728.9` | `5.758` | - | `7,141.10 / 9.40` |
| **`cross_duo` (all 8 pairs)** | `4 KiB` | `247.3` | `129.2 / 165.2` | - | `5.12 / 5.92` | `0.032` | - | `41.05 / 0.10` |
| `host_stage_event` (explicit) | `16 KiB` | `236.6` | **`130.1 / 164.4`** | `132.7` | `5.76 / 7.04` | `0.126` | - | `40.39 / 0.41` |
| `host_stage_event` | `24 KiB` | `234.0` | `131.0 / 168.0` | - | `6.24 / 8.00` | `0.188` | - | `40.33 / 0.61` |
| `host_stage_event` | `96 KiB` | `249.3` | `142.2 / 179.2` | - | `11.52 / 14.40` | `0.691` | - | `46.42 / 2.12` |
| `host_stage_event` | `256 KiB` | `298.5` | `172.9 / 211.0` | - | `23.20 / 28.00` | `1.516` | - | `59.01 / 4.44` |
| `host_stage_event` | `1 MiB` | `602.1` | `313.4 / 367.3` | - | `88.72 / 93.76` | `3.346` | - | `129.66 / 8.09` |
| `host_stage_event` | `3.47 MiB` | `1,475.7` | `769.8 / 905.7` | - | `305.32 / 312.32` | `4.725` | - | `375.35 / 9.69` |
| `host_stage_event` | `10.78 MiB` | `3,208.4` | **`2,095.0 / 2,245.5`** | - | `945.84 / 964.24` | `5.396` | - | **`1,137.75 / 9.95`** |
| `host_stage_event` | `64 MiB` | `19,159.2` | `11,647.3 / 12,502.0` | `11,657.6` | `5,642.5 / 5,736.2` | `5.762` | - | **`6,866.69 / 9.77`** |
| `cross_duo` `host_stage_cpu` | `4K / 16K / 256K / 1M / 64M` | `281..19,268` | `151.1 / 157.3 / 200.7 / 345.3 / 11,704.3` | `153.1 / 11,716` | `5.8/7.2` .. `5,647/5,732` | `0.027 .. 5.734` | - | - |
| `cross_duo` `host_stage_memcpy` | `4K / 16K / 256K / 1M / 64M` | `267..22,907` | `155.8 / 156.4 / 224.9 / 431.7 / 19,920.2` | - | `5.8/7.2` .. `5,645/5,744` | `0.026 .. 3.369` | - | - |

### 5.2 Complete All-12-Ordered-Pairs + 4-Self Directional Matrix (All 5 Core Sizes + `10.78 MiB`)

Every cross-Duo peer path is explicitly recorded as `UNAVAIL (ineligible_peer_group)` with `topology = cross_duo`. Format: `p50/p95 us (1-CB or Pipe GB/s)`; same-device rows show `same_dev_blit` `p50 us (1-CB GB/s)`.

#### A. Small & Medium Core Sizes (`4 KiB`, `16 KiB`, `256 KiB`, `1 MiB`)

| Dir | Topology | `4 KiB` Peer / Host (us) | `16 KiB` Peer / Host (us) | `256 KiB` Peer / Host (us) | `1 MiB` Peer / Host (us) |
|---|---|---|---|---|---|
| `0->0` | `same_dev` | `62.1 (1.0G)` | `57.1 (4.0G)` | `63.4 (54.3G)` | `67.7 (155.4G)` |
| `1->1` | `same_dev` (DISP) | `56.0 (1.0G)` | `62.2 (4.0G)` | `64.4 (54.4G)` | `66.6 (152.9G)` |
| `2->2` | `same_dev` | `59.8 (1.0G)` | `56.4 (4.0G)` | `60.7 (54.4G)` | `64.5 (155.5G)` |
| `3->3` | `same_dev` | `61.4 (1.0G)` | `59.3 (4.0G)` | `61.6 (53.5G)` | `66.1 (151.3G)` |
| `2->3` | `intra_duo_headless` | `90.5/393.7` / `125.8/165.6` | `85.5/122.8` / `118.0/152.4` | `108.8/412.0` / `161.2/198.4` | `118.1/423.2` / `307.9/364.0` |
| `3->2` | `intra_duo_headless` | `101.3/403.6` / `121.8/150.8` | `91.2/395.0` / `126.6/164.6` | `99.2/401.7` / `161.9/185.7` | `122.2/431.0` / `299.5/335.9` |
| `0->1` | `intra_duo_display` | `92.6/130.0` / `113.6/163.0` | `84.6/395.8` / `120.5/159.8` | `93.6/398.1` / `154.5/193.1` | `119.2/434.5` / `291.2/333.0` |
| `1->0` | `intra_duo_display` | `89.2/397.3` / `115.4/152.4` | `87.0/396.5` / `114.1/149.8` | `93.9/398.6` / `155.3/208.8` | `119.8/427.7` / `298.9/407.4` |
| `0->2` | `cross_duo` | `UNAVAIL` / `131.8/163.7` | `UNAVAIL` / `134.1/162.7` | `UNAVAIL` / `176.2/218.8` | `UNAVAIL` / `315.4/373.7` |
| `0->3` | `cross_duo` | `UNAVAIL` / `131.6/163.4` | `UNAVAIL` / `129.6/153.5` | `UNAVAIL` / `170.0/204.8` | `UNAVAIL` / `308.6/379.7` |
| `1->2` | `cross_duo` | `UNAVAIL` / `132.4/415.8` | `UNAVAIL` / `132.9/172.5` | `UNAVAIL` / `177.0/253.8` | `UNAVAIL` / `320.5/647.6` |
| `1->3` | `cross_duo` | `UNAVAIL` / `123.8/174.5` | `UNAVAIL` / `130.7/189.5` | `UNAVAIL` / `172.3/210.6` | `UNAVAIL` / `314.2/431.5` |
| `2->0` | `cross_duo` | `UNAVAIL` / `123.0/166.6` | `UNAVAIL` / `136.2/166.1` | `UNAVAIL` / `172.9/211.4` | `UNAVAIL` / `318.7/360.8` |
| `2->1` | `cross_duo` | `UNAVAIL` / `130.0/162.8` | `UNAVAIL` / `128.9/156.0` | `UNAVAIL` / `183.9/240.5` | `UNAVAIL` / `311.4/359.3` |
| `3->0` | `cross_duo` | `UNAVAIL` / `127.2/163.0` | `UNAVAIL` / `124.1/157.3` | `UNAVAIL` / `168.5/200.7` | `UNAVAIL` / `307.9/357.2` |
| `3->1` | `cross_duo` | `UNAVAIL` / `128.4/171.0` | `UNAVAIL` / `128.3/183.9` | `UNAVAIL` / `173.0/204.0` | `UNAVAIL` / `312.7/356.0` |

#### B. Expert (`10.78 MiB`) & Bulk (`64 MiB`) Bandwidth Matrix

| Dir | Topology | `10.78 MiB` Peer p50 (us) / 1-CB GB/s | `10.78 MiB` Host p50 (us) / Pipe GB/s | `64 MiB` Peer p50 (us) / 1-CB GB/s | `64 MiB` Host p50 (us) / Pipe GB/s |
|---|---|---:|---:|---:|---:|
| `0->0` | `same_dev` | `220.3 / 348.2` (same_dev) | - | `379.0 / 385.0` (same_dev) | - |
| `1->1` | `same_dev` (DISP) | `211.5 / 344.8` (same_dev) | - | `386.0 / 379.1` (same_dev) | - |
| `2->2` | `same_dev` | `211.0 / 290.1` (same_dev) | - | `385.2 / 371.8` (same_dev) | - |
| `3->3` | `same_dev` | `221.8 / 347.5` (same_dev) | - | `384.4 / 383.4` (same_dev) | - |
| `2->3` | `intra_duo_headless` | **`350.9 / 48.55`** | `2,084.9 / 9.46` | **`1,528.6 / 48.82`** | `11,656.8 / 9.46` |
| `3->2` | `intra_duo_headless` | **`356.7 / 48.49`** | `2,076.2 / 9.48` | **`1,545.5 / 48.77`** | `11,654.5 / 9.33` |
| `0->1` | `intra_duo_display` | **`353.1 / 48.60`** | `2,070.3 / 9.99` | **`1,570.0 / 47.34`** | `11,659.5 / 9.15` |
| `1->0` | `intra_duo_display` | **`353.4 / 48.53`** | `2,044.8 / 9.29` | **`1,542.8 / 48.84`** | `11,636.7 / 9.09` |
| `0->2` | `cross_duo` | `UNAVAIL` | `2,093.1 / 9.89` | `UNAVAIL` | `11,622.5 / 9.84` |
| `0->3` | `cross_duo` | `UNAVAIL` | `2,083.1 / 10.05` | `UNAVAIL` | `11,621.4 / 9.96` |
| `1->2` | `cross_duo` | `UNAVAIL` | `2,100.6 / 9.90` | `UNAVAIL` | `11,662.1 / 9.71` |
| `1->3` | `cross_duo` | `UNAVAIL` | `2,097.3 / 9.81` | `UNAVAIL` | `11,636.5 / 9.66` |
| `2->0` | `cross_duo` | `UNAVAIL` | `2,081.3 / 10.34` | `UNAVAIL` | `11,627.4 / 9.98` |
| `2->1` | `cross_duo` | `UNAVAIL` | `2,097.0 / 9.89` | `UNAVAIL` | `11,667.6 / 9.70` |
| `3->0` | `cross_duo` | `UNAVAIL` | `2,083.4 / 10.23` | `UNAVAIL` | `11,658.0 / 9.99` |
| `3->1` | `cross_duo` | `UNAVAIL` | `2,098.6 / 9.99` | `UNAVAIL` | `11,705.2 / 9.70` |

- **Symmetry & PCIe root-port insight:** All 4 intra-Duo directions are symmetric (`48.74 - 48.87 GB/s` 1-CB GPU on `peer_blit_nosig`; display `MTL1` matches headless `MTL2/3` within `< 1%` median, with slightly wider p95 tail under WindowServer). All 8 cross-Duo directions are symmetric (`124.1 - 136.2 us` at 16 KiB; `9.66 - 9.99 GB/s` pipelined at 64 MiB). Notably, **cross-Duo pipelined host staging (`9.66 - 9.99 GB/s`) beats intra-Duo pipelined host staging (`9.09 - 9.46 GB/s`) by `+5%`** because two dies on separate Duos use independent MPX x16 PCIe Gen3 root ports instead of sharing one MPX switch!

---

## 6. 16 KiB Latency Gap Decomposition & Bidirectional Stall Isolation (V4 Handoff)

### 6.1 Unidirectional 16 KiB + 64 MiB Single-Host-Clock Timeline (`MTL2 -> MTL3`, `runs/vega/V2/v4_handoff_trace.jsonl`)

Every row below is verified on `MTL2 -> MTL3` (`N=300` at 16 KiB, `N=24` at 64 MiB, `0` verification failures). Symmetry checks on `MTL3 -> MTL2` (`decomp16k_3_2.json`), `MTL0 -> MTL1` (`decomp16k_0_1.json`), and `MTL2 -> MTL0` (`decomp16k_2_0.json`) all agree within `< 10 us` at median (`peer_blit_handoff` 16 KiB p50/p95: `2->3` `100.38/406.15`, `3->2` `109.20/410.81`, `0->1` `100.42/410.80`; `host_stage_event` `2->0` `132.83/163.67 us`).

| Operation | Size | `N` | Wall p50 / p95 (us) | `Enc+Com` (us) | `Com->DstSch` (us) | `DstSch->Done` (us) | `Done->Wake` (us) | `dstKrn` p50/p95 (us) | `dstGPU` p50 (us) | Tail `> 250 us` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `empty_cb_single` | `0 B` | `300` | `36.56 / 61.75` | `6.44` | `20.19` | `2.27` | `5.38` | `1.0 / 2.9` | `4.00` | `0/300` |
| `empty_blit_enc_single` | `0 B` | `300` | `41.40 / 69.23` | `7.00` | `22.02` | `2.38` | `6.02` | `2.0 / 6.8` | `3.56` | `0/300` |
| `event_same_dev` | `0 B` | `300` | `46.23 / 67.62` | `8.07` | `28.27` | `1.79` | `4.73` | `3.2 / 5.7` | `3.32` | `0/300` |
| `event_only_xdev` | `0 B` | `300` | **`50.83 / 79.38`** | `11.85` | `27.30` | `2.43` | `5.54` | `4.5 / 24.7` | `1.41` | `0/300` |
| `same_dev_blit` | `16 KiB` | `300` | `64.07 / 92.57` | `11.23` | `21.53` | `22.37` | `5.89` | `4.8 / 12.3` | `6.88` | `1/300` |
| `peer_blit_nosig` | `16 KiB` | `300` | **`80.91 / 113.70`** | `9.86` | `22.17` | `35.98` | `6.62` | `5.7 / 13.7` | **`5.44`** | `1/300` |
| `peer_blit_handoff` | `16 KiB` | `300` | **`100.38 / 406.15`** | `16.36` | `31.89` | `38.33` | `6.94` | **`11.0 / 325.3`** | **`5.28`** | **`40/300`** |
| `peer_blit_new_view` | `16 KiB` | `300` | `156.62 / 477.91` | `33.93` | `37.70` | `59.66` | `22.16` | `16.4 / 333.0` | `6.08` | `34/300` |
| `host_stage_event` | `16 KiB` | `300` | `135.42 / 177.60` | `19.20` | `70.57` | `35.06` | `7.81` | `48.6 / 72.1` | `7.36` | `0/300` |
| `host_stage_cpu` | `16 KiB` | `300` | `161.17 / 197.29` | `89.22`* | `20.48` | `37.01` | `6.94` | `4.2 / 10.5` | `7.36` | `2/300` |
| `host_stage_memcpy` | `16 KiB` | `300` | `166.80 / 206.59` | `94.67`* | `21.79` | `37.26` | `7.31` | `4.5 / 11.3` | `7.36` | `1/300` |
| `same_dev_blit` (ctrl) | `64 MiB` | `24` | `401.48 / 429.53` | `30.79` | `49.22` | `304.97` | `11.71` | `16.4 / 25.0` | `179.20` | - |
| `peer_blit_nosig` (ctrl) | `64 MiB` | `24` | `1,518.28 / 1,551.15` | `26.34` | `57.44` | `1,415.67` | `14.02` | `18.5 / 28.5` | `1,377.76` | - |
| `peer_blit_handoff` (ctrl) | `64 MiB` | `24` | `1,555.09 / 1,633.44` | `51.52` | `65.72` | `1,419.06` | `14.92` | `22.1 / 38.3` | `1,378.00` | - |
| `host_stage_event` (ctrl) | `64 MiB` | `24` | `11,642.69 / 12,385.15` | `64.24` | `5,747.67` | `5,787.30` | `21.50` | `5,711.0 / 5,827.0` | `5,741.84` | - |
| `host_stage_cpu` (ctrl) | `64 MiB` | `24` | `11,751.60 / 12,498.23` | `5,845.2`* | `50.43` | `5,785.67` | `16.15` | `15.4 / 25.7` | `5,738.96` | - |
| `host_stage_memcpy` (ctrl) | `64 MiB` | `24` | `19,977.64 / 20,984.03` | `13,940.8`* | `87.57` | `5,806.81` | `21.44` | `27.3 / 45.5` | `5,758.48` | - |

*\*For `host_stage_cpu`/`host_stage_memcpy`, `Enc+Com` spans the full `cb_src waitUntilCompleted` + `memcpy` before `cb_dst` commits.*

**Unidirectional 16 KiB breakdown (`peer_blit_handoff` = `100.38 us` p50 in V4 trace; `88.4 us` in matrix):**
- Host encode + commit (2 CBs): `16.4 us` (`16%`)
- Kernel scheduling + event wait (`Com -> DstSch`): `31.9 us` (`32%`, jumping to `~325 us` in the `13.3%` tail)
- GPU execution + ring/IRQ completion (`DstSch -> Done`): `38.3 us` (`38%`, of which actual GPU XGMI blit execution is **`5.28 - 5.44 us`**, or `5.3%` of total wall time; batched 1-CB amortizes this to **`1.95 us`**)
- Completion handler to `waitUntilCompleted` wakeup: `6.9 us` (`7%`)

### 6.2 Causal Isolation of the Bidirectional `remoteView` Kernel-Submission Cliff (`bidir_iso`)

To isolate why bidirectional 2-die peer-blit exchanges jump from `~90 - 100 us` to `~530 - 2,109 us`, 11 controlled single-variable arms (with `ev_done` wait AND signal strictly gated by `has_evdone`, plus `MTL_DEBUG_LAYER=1` verified at `0` warnings) were executed on Duo B 16 KiB (`N=100`), Duo A 16 KiB (`N=100`), and Duo B 64 MiB (`N=20`) (`0` verification failures across all 33 cells):

| Isolation Arm | Duo B `16 KiB` Wall p50 / p95 (us) | Duo B `16 KiB` `a_krn` / `b_krn` p50;p95 (us) | Duo B `16 KiB` `a_gpu` / `b_gpu` p50 (us) | Duo A `16 KiB` Wall p50 / p95 (us) | Duo B `64 MiB` Wall p50 / p95 (us) [Agg Wall GB/s] | Duo B `64 MiB` `a_gpu` / `b_gpu` p50 (us) |
|---|---:|---:|---:|---:|---:|---:|
| `10_bidir_event_only_no_blit` (control: events only) | **`57.2 / 79.6`** | `4.2;21.7` / `3.6;8.7` | `3.0 / 3.3` | **`60.4 / 84.8`** | **`62.1 / 92.0`** [`-`] | `3.1 / 3.4` |
| `11_bidir_host_stage_blit_only` (control: host blits) | **`147.6 / 187.9`** | `54.4;69.1` / `37.2;54.0` | `7.4 / 7.4` | **`144.6 / 178.7`** | `20,161.2 / 20,347.3` [`6.66`] | `9,848.3 / 9,713.0` |
| `1_unidir_blit_only` (`A->B` peer + `ev_ready` only) | `95.4 / 399.8` | `3.1;4.9` / **`9.5;323.0`** | `3.1 / 5.4` | `88.7 / 210.9` | `1,540.6 / 1,816.2` [`43.56`] | `1.6 / 1,377.8` |
| `2_unidir_blit_plus_evdone` (+ `ev_done` sig & wait) | `96.5 / 410.2` | `3.2;6.0` / **`11.2;328.7`** | `2.7 / 5.4` | `96.3 / 407.6` | `1,540.7 / 1,852.2` [`43.56`] | `1.6 / 1,377.7` |
| `3_unidir_compute_to_peer_blit` (compute -> peer) | `171.8 / 493.4` | `17.8;29.0` / **`83.4;397.7`** | `10.1 / 5.6` | `172.6 / 491.8` | `1,908.7 / 2,221.4` [`35.16`] | `175.9 / 1,377.7` |
| `9_bidir_peer_blit_no_events` (NO `MTLSharedEvent`) | `95.1 / 2,033.7` (max `2,378`) | `5.8;1,916` / `9.2;942.1` | **`5.4 / 5.6`** | `93.1 / 2,216.3` (max `2,401`) | **`1,602.4 / 3,552.2`** [**`83.76`**] | **`1,388.9 / 1,388.3`** |
| `4_bidir_blit_only_no_evdone` (bidir peer + `ev_ready` only) | **`2,042.6 / 2,298.7`** | **`965.5;2,173` / `958.1;2,149`** | **`5.6 / 5.6`** | **`2,108.9 / 2,330.0`** | **`3,504.4 / 3,910.4`** [`38.30`] | **`1,386.0 / 1,381.3`** |
| `5_bidir_blit_only_with_evdone` (+ `ev_done` sig & wait) | **`2,041.5 / 2,319.3`** | **`969.3;2,214` / `961.8;2,185`** | **`5.6 / 5.6`** | **`2,037.0 / 2,335.9`** | **`3,479.1 / 3,731.4`** [`38.58`] | **`1,382.6 / 1,381.3`** |
| `6_bidir_compute_peer_no_evdone` (compute staggers) | `253.3 / 2,272.6` | `111.0;2,078` / `43.5;2,025` | **`5.6 / 5.6`** | `245.9 / 2,374.2` | `2,227.5 / 3,863.8` [`60.25`] | **`1,388.8 / 1,385.1`** |
| `7_bidir_compute_peer_with_evdone` (+ `ev_done`) | `283.2 / 2,298.1` | `149.2;1,111` / `52.3;2,113` | **`5.6 / 5.6`** | `279.4 / 2,393.6` | `2,261.3 / 4,140.0` [`59.35`] | **`1,388.2 / 1,387.6`** |
| `8_bidir_blit_halfduplex_seq` (`A->B` then `B->A`) | **`160.6 / 500.9`** | `67.1;398.2` / `11.6;332.3` | **`5.6 / 5.6`** | **`157.9 / 485.3`** | `3,002.4 / 3,396.8` [`44.70`] | **`1,379.7 / 1,377.9`** |

**Causal proof:**
- Adding `ev_done` (both signal and wait: Arm 1 vs 2, Arm 4 vs 5, Arm 6 vs 7) is genuinely NOT the cause (`2,042.6` vs `2,041.5 us` Duo B; `2,108.9` vs `2,037.0 us` Duo A).
- `MTLSharedEvent` alone (Arm 10: `57.2 us`) and bidirectional host-staged blits + events (Arm 11: `147.6 us`) are NOT the cause.
- The GPU XGMI engine itself runs in `5.60 us` (16 KiB) and `1,388.9 us` per die full-duplex (64 MiB: **`83.76 GB/s` measured aggregate wall p50**, `96.6 GB/s` per-die GPU-duration upper bound in Arm 9 median).
- The entire `~325 us` unidirectional tail and `~960 - 2,214 us` bidirectional cliff occur exclusively inside `kernelEndTime - kernelStartTime` on `remoteView` command buffers - triggered already at p95 with **zero `MTLSharedEvent`s** (Arm 9 p95 = `2,034 - 2,216 us` at 16 KiB and `3,552 us` at 64 MiB) and amplified to `> 50%` occurrence rate whenever both directions synchronize via `MTLSharedEvent` (Arms 4, 5).

### 6.3 V4 Replayable Trace Handoff Manifest

- **Manifest:** `runs/vega/V2/v4_handoff_manifest.json`
- **Trace:** `runs/vega/V2/v4_handoff_trace.jsonl` (`3,444` verified JSONL records: `2,244` byte-verified copy records + `1,200` 0-byte control records, SHA-256 `895ee1cc3e95b2cc3262fc4e7abb63964fe0a21be769067bc67d776fad25713c`)
- **Summary:** `runs/vega/V2/decomp16k_2_3.json` (SHA-256 `a208d425e0e8fed0da6122f6864d8922ab0a8f0c746e80ab18c69d7c96a8183b`)
- **Primary pair:** Confirmed headless Duo B `MTL2 (0x0000000100000cac) -> MTL3 (0x0000000100000caa)`, XGMI hive / peer group `9354473006829883129`, `16 KiB` primary + `64 MiB` bandwidth control.

---

## 7. Decode-Size Exchange vs Bellows One-Shot F16 (Identical Precision)

### 7.1 Standalone Checked 2-Die Exchange (`runs/vega/V2/exchange_{duo_b,duo_a,cross}.json`)

All F16-wire schedules execute identical `half4(src)` -> wire -> `acc += float4(add)` math and match CPU FP16-rounded reference with **`max_abs_err = 0.0e+00`** across `N=150` serial iterations and `K=9` pipelined bursts (`0` failures). Identical F32-wire controls also achieve `0.0e+00` max error.

| Schedule (Wire Precision) | `ne` (`F32` / Wire) | Duo B Serial p50 / p95 (us) | Duo B Pipe (`K=9`) p50 / p95 (us/rnd) | Duo A Serial p50 (us) | Duo A Pipe p50 (us/rnd) | Cross-Duo `2<->0` Serial / Pipe p50 (us) |
|---|---|---:|---:|---:|---:|---:|
| **`oneshot_f16_1cb`** (`f16`) | `4096` (`16K` / `8K`) | **`164.26 / 198.80`** | **`105.64 / 112.66`** | `166.07` | `104.02` | `162.94 / 106.82` |
| `oneshot_f16_2cb` (`f16`) | `4096` (`16K` / `8K`) | `182.68 / 239.00` | `114.52 / 124.59` | `181.34` | `114.96` | `182.69 / 116.64` |
| `host_blit_f16_2cb` (`f16`) | `4096` (`16K` / `8K`) | `260.10 / 312.21` | `167.75 / 179.37` | `258.75` | `165.21` | `263.40 / 169.69` |
| `peer_blit_f16_2cb` (`f16`) | `4096` (`16K` / `8K`) | `531.19 / 2,603.47` (`3.23x`) | `389.13 / 625.95` (`3.68x`) | `533.96` | `403.12` | `UNAVAIL` |
| `peer_blit_f16_4cb` (`f16`) | `4096` (`16K` / `8K`) | `583.05 / 2,604.10` (`3.55x`) | `483.40 / 795.19` (`4.58x`) | `558.42` | `414.11` | `UNAVAIL` |
| **`oneshot_f16_1cb`** (`f16`) | `6144` (`24K` / `12K`) | **`168.23 / 205.05`** | **`103.38 / 112.68`** | `164.59` | `105.65` | `168.29 / 108.38` |
| `peer_blit_f16_2cb` (`f16`) | `6144` (`24K` / `12K`) | `529.68 / 2,589.53` (`3.15x`) | `246.83 / 555.04` (`2.39x`) | `535.32` | `260.31` | `UNAVAIL` |
| **`oneshot_f16_1cb`** (`f16`) | `8192` (`32K` / **`16K`**) | **`169.12 / 214.27`** | **`104.75 / 116.44`** | `167.23` | `104.37` | `170.96 / 106.66` |
| `host_blit_f16_2cb` (`f16`) | `8192` (`32K` / `16K`) | `262.61 / 306.31` | `167.57 / 206.12` | `263.27` | `161.84` | `254.08 / 166.87` |
| `peer_blit_f16_2cb` (`f16`) | `8192` (`32K` / `16K`) | `535.98 / 2,585.10` (`3.17x`) | `340.87 / 641.89` (`3.25x`) | `529.58` | `278.23` | `UNAVAIL` |
| `peer_blit_f16_4cb` (`f16`) | `8192` (`32K` / `16K`) | `562.92 / 2,729.14` (`3.33x`) | `456.65 / 718.04` (`4.36x`) | `568.26` | `446.42` | `UNAVAIL` |
| **`oneshot_f16_1cb`** (`f16`) | `16384` (`64K` / `32K`) | **`177.89 / 217.18`** | **`106.38 / 121.97`** | `176.23` | `110.30` | `171.59 / 106.23` |
| `peer_blit_f16_2cb` (`f16`) | `16384` (`64K` / `32K`) | `525.90 / 2,573.45` (`2.96x`) | `275.87 / 493.80` (`2.59x`) | `540.50` | `390.33` | `UNAVAIL` |
| `oneshot_f32_1cb` (`f32` ctrl) | `4096` / `8192` | `168.78` / `178.52` | `112.36` / `106.04` | `166.56` / `167.78` | `108.73` / `104.88` | `163.76` / `165.88` |
| `peer_blit_f32_2cb` (`f32` ctrl) | `4096` / `8192` | `537.73` / `528.40` | `264.96` / `403.14` | `519.86` / `541.72` | `287.27` / `324.72` | `UNAVAIL` |

### 7.2 Live `bellows-llama/build/bin/test-backend-allreduce` Paired ABBA (`runs/vega/V2/allreduce_abba.json`)

Correctness (`test -m native -t f32 -s 4096..262144`): **100% PASS** (`18/18` Duo B, `18/18` Cross-Duo, `18/18` TP4) with **bit-identical NMSE** across `oneshot_f16`, `peer_f16`, and `host_f16` (`1.74e-08` @ `ne=4096`, `1.69e-08` @ `ne=8192`, `1.71e-08` @ `ne=262144`) and `nmse = 0.00e+00` (`ranks=identical`) on `oneshot_f32` and `peer_f32`. Dispatch proof recorded in `allreduce_abba.json` for every test and perf arm (`oneshot_f16`: `trace_oneshot=18`, `oneshot_banner_mode="f16"`, `0` peer/host fallbacks; `peer_f16`: `xdev_peer=10,464 / 9,794`, `xdev_events=0`; `host_f16`: `xdev_events=7,844 / 8,608`, `xdev_peer=0`).

| Group & Tensor (`ne`, F32 B) | `oneshot_f16` (us / bus GB/s) | `peer_f16` (us / bus GB/s) | `host_f16` (us / bus GB/s) | `oneshot_f32` (us / bus GB/s) | `peer_f32` (us / bus GB/s) |
|---|---:|---:|---:|---:|---:|
| **Duo B (`MTL2,MTL3`)** | | | | | |
| `4096` (`16 KiB` F32 / `8K` F16) | **`134.4` / `0.12`** | `448.6` / `0.04` (`3.34x`) | `364.6` / `0.04` | `135.0` / `0.12` | `347.2` / `0.05` |
| `6144` (`24 KiB` F32 / `12K` F16) | **`106.2` / `0.23`** | `387.0` / `0.06` (`3.64x`) | `316.5` / `0.08` | `106.1` / `0.23` | `320.2` / `0.08` |
| `8192` (`32 KiB` F32 / `16K` F16) | **`106.2` / `0.31`** | `372.5` / `0.09` (`3.51x`) | `311.7` / `0.11` | `106.9` / `0.30` | `315.4` / `0.11` |
| `16384` (`64 KiB` F32 / `32K` F16) | **`107.3` / `0.61`** | `375.5` / `0.17` (`3.50x`) | `314.0` / `0.21` | `110.2` / `0.59` | `305.5` / `0.21` |
| `65536` (`256 KiB` F32) | **`113.9` / `2.30`** | `386.5` / `0.68` (`3.39x`) | `346.4` / `0.76` | `142.1` / `1.85` | `324.2` / `0.81` |
| `262144` (`1 MiB` F32) | **`338.9` / `3.09`** | `383.7` / `2.73` (`1.13x`) | `483.6` / `2.17` | `904.2` / `1.15` | **`349.6` / `3.00`** |
| `1048576` (`4 MiB` F32) | `1,780.3` / `2.36` | **`450.1` / `9.32`** (`3.96x` win) | `1,034.1` / `4.05` | `4,143.8` / `1.02` | **`485.2` / `8.64`** |
| `16777216` (`64 MiB` F32) | `25,800.8` / `2.60` | **`2,079.8` / `32.27`** (`12.4x` win) | `12,502.8` / `5.37` | `65,259.9` / `1.02` | **`3,445.1` / `19.48`** |
| **Cross-Duo (`MTL0,MTL2`)** | | | | | |
| `4096` / `8192` (`16K` / `32K`) | **`132.6` / `106.0`** | `UNAVAIL` | `355.2` / `308.0` | - | - |
| `16777216` (`64 MiB` F32) | **`9,240.6` / `7.27`** | `UNAVAIL` | `12,547.9` / `5.35` | - | - |
| **4-Die TP4 (`MTL0..3`)** | | *(Hier 2x2 F16)* | | | |
| `4096` / `8192` (`16K` / `32K`) | **`198.5` / `158.3`** | `653.3` / `538.4` (`3.3x-3.4x`) | - | `199.2` / `161.7` | - |
| `65536` (`256 KiB` F32) | **`203.6` / `1.93`** | `556.5` / `0.71` (`2.73x`) | - | `349.2` / `1.12` | - |
| `262144` (`1 MiB` F32) | `660.2` / `2.38` | **`655.3` / `2.40`** (crossover) | - | `1,563.2` / `1.00` | - |
| `1048576` (`4 MiB` F32) | `2,997.2` / `2.10` | **`1,088.9` / `5.78`** (`2.75x` win) | - | `7,618.4` / `0.82` | - |
| `16777216` (`64 MiB` F32) | `66,266.4` / `1.52` | **`9,970.9` / `10.10`** (`6.65x` win) | - | `191,107.6` / `0.53` | - |

- **Why One-Shot F16 wins at decode sizes:** One-Shot F16 executes in 1 CB per card without touching `remoteView` blits, completely bypassing both the `~960 - 2,214 us` bidirectional `remoteView` kernel stall and the 2-CB/4-CB peer-blit submission chain. At `16 - 256 KiB`, even `host_f16` (`312 - 365 us`) and `peer_f32` (`306 - 347 us`, which avoids the extra F32->F16 convert CB) beat `peer_f16` (`373 - 449 us`) on Duo B.
- **Cross-Duo PCIe root-port bonus for One-Shot:** At 64 MiB, `oneshot_f16` on Cross-Duo `MTL0,MTL2` (`7.27 GB/s`, `9.24 ms`) is `2.8x` faster than on Intra-Duo `MTL2,MTL3` (`2.60 GB/s`, `25.80 ms`) because two dies on separate Duos do not contend on a single MPX PCIe x16 link.

---

## 8. Payload Handoff for C15-E and C15-F (Intra-Duo vs Cross-Duo Separate)

Nearest measured unidirectional transfer costs for `GLM-5.4-LoopAware-IQ2` (`n_embd = 6144` F32, `3.47 MiB` single projection, `10.78 MiB` complete 3-projection looped expert) alongside C15-G's measured Host-RAM H2D (`stage_set` 4T `9.65 - 10.26 GiB/s`, `1,154 us` at `10.78 MiB`) and NVMe DIO (`3.21 GiB/s`, `3,280 us` at `10.78 MiB`):

| Workload Payload (`GLM-5.4` C15-E / C15-F) | Exact Size | Same-Dev HBM2 Blit p50 (us) | Intra-Duo Peer Blit (`peer_blit_handoff`) p50 / p95 (us) [Batched GB/s] | Cross-Duo Host Staging (`host_stage_event`) p50 / p95 (us) [Pipe GB/s] | C15-G Host-RAM H2D / NVMe DIO Reference |
|---|---:|---:|---:|---:|---|
| Decode `B=1` activation crossing | `24 KiB` (`24,576 B`) | `58.2` | `84.7 - 92.5 / 275.5 - 405.7` [`12.2`] | `131.0 / 168.0` [`0.61`] | - |
| MTP3 verify `B=4` activation crossing | `96 KiB` (`98,304 B`) | `58.4` | `90.6 - 98.0 / 400.9 - 405.1` [`27.8`] | `142.2 / 179.2` [`2.12`] | - |
| Prefill activation crossing (`nt=33..195` scale) | `1 MiB` (`1,048,576 B`) | `66.3` | **`119.5 - 120.2 / 427.1 - 431.1`** [`45.6`] | `313.4 / 367.3` [`8.09`] | - |
| Single MoE projection (`gate`/`up`/`down`) | `3.47 MiB` (`3,637,248 B`) | `179.4` | **`182.4 - 184.1 / 225.5 - 484.7`** [`47.8`] | `769.8 / 905.7` [`9.69`] | Host H2D `312 - 381 us` / NVMe `1,048 us` |
| **Complete 3-proj quantized expert (`blk.26..53`)** | **`10.78 MiB` (`11,304,960 B`)** | **`215.9`** | **`353.3 - 353.8 / 424.2 - 675.3`** [`48.5` 1-CB / `41.5` pipe] | **`2,095.0 / 2,245.5`** [`9.95` pipe = `1,138 us`] | Host H2D **`1,154 us`** / NVMe **`3,280 us`** |

**Actionable guidance for C15-E and C15-F:**
1. **Intra-Duo peer expert fetch beats Host RAM and NVMe decisively:** Pulling a complete `10.78 MiB` expert from the sibling die on the same Duo via unidirectional `peer_blit_handoff` takes **`0.354 ms`** (`0.237 ms` GPU, `48.5 GB/s` batched) - **`3.26x` faster than C15-G's measured Host-RAM PCIe H2D (`1.154 ms`)** and **`9.27x` faster than NVMe DIO (`3.280 ms`)**. Keep peer expert fetches unidirectional or batched per direction to avoid the bidirectional kernel-submission cliff (`Sec. 6.2`).
2. **Cross-Duo peer expert fetch NEVER beats Host-RAM residency:** Cross-Duo explicit host staging pays two PCIe hops (`2.10 ms` serial / `1.14 ms` pipelined for `10.78 MiB`), which is slower than or at best equal to fetching directly from C15-G's Host-RAM tier (`1.15 ms`, 1 PCIe hop) while consuming extra source-die D2H bandwidth.
3. **Small activation crossings (`24 - 96 KiB`):** Unidirectional intra-Duo peer blit has lower median (`85 - 98 us`) than cross-Duo host staging (`131 - 142 us`), but worse p95 tail (`276 - 406 us` vs `168 - 179 us`). For `>= 1 MiB` prefill crossings, intra-Duo peer blit wins cleanly on median (`2.61x` faster).

---

## 9. Limitations, Open Attribution, & Reproducible Commands

### Limitations & Unresolved Attribution
- **Unsupported remote-view shader access excluded:** Per V2 rules, compute shaders reading remote buffer views were not invoked; narrowing the historical `~600 us` unidirectional claim rests on measuring supported blits (`52 - 100 us` p50) and bidirectional blit stalls (`530 - 2,109 us`).
- **Kernel-internal lock mechanism unresolved:** V2 isolates the `~325 us` unidirectional tail and `~960 - 2,214 us` bidirectional cliff strictly to `cb.kernelEndTime - cb.kernelStartTime` on `remoteView` CBs, ruling out XGMI hardware, `MTLSharedEvent`, `ev_done` back-pressure, and host-staged blits. Determining whether macOS `AMDRadeonX5000` / `IOAccelerator` uses a cross-device residency mutex, polling timer, or ring fence backoff requires deeper submission-schedule sweeps (**V4**) or lower-level driver analysis (**V6**).
- **Single-host macOS scope:** Measured on `MacPro7,1` / `macOS 26.6.2` only (`MTL1` runs under live WindowServer). Linux / ROCm comparisons and boot decisions stay with **L0**.

### Reproducible Commands

```sh
# 1. Unit tests & full artifact/CSV/manifest integrity validator
python3 tools/vega_v2/test_v2.py -v
python3 tools/vega_v2/test_v2.py --validate-artifacts

# 2. Full guarded V2 campaign (compiles probe, runs topology, MTL_DEBUG_LAYER=1 selftest,
#    setup, 12-direction matrix + versioned CSV, 16 KiB decomp + V4 trace, bidir_iso, exchange,
#    and test-backend-allreduce ABBA)
python3 tools/vega_v2/run_v2.py --phases topology,setup,matrix
python3 tools/vega_v2/run_v2.py --phases decomp16k,exchange

# 3. Replay V4 handoff trace on confirmed headless Duo B (MTL2 -> MTL3)
tools/bellows-gpu-run run --profile metal --dies 2,3 --strict-die-isolation --cool-to 62 -- \
  runs/vega/V2/vega_v2_probe --mode decomp16k --src 2 --dst 3 --with-b2b --warmup 32 --iters 300 \
  --batch-reps 16 --out runs/vega/V2/decomp16k_2_3.json --trace runs/vega/V2/v4_handoff_trace.jsonl

# 4. Print full offline tables from saved artifacts
python3 tools/vega_v2/analyze_v2.py
```
