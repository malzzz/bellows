# C15-G: Shared Expert Residency Across HBM2 and Bounded Host RAM

- **Date:** 2027-01-01
- **Experiment ID:** C15-G (`Bellows C15-G - Share expert residency across HBM2 and host RAM`)
- **Base Commit:** `dd0c1ec` (`origin/main`, post-C15-A/B `74ad9a5`, C15-C `391e04d`, C15-E `0959269`/`dd0c1ec`)
- **Hardware:** Intel Mac Pro (`MacPro7,1`), 16-core Xeon W-3245, `176.0 GiB` DDR4 (`4` of `6` channels populated, `47.7 GB/s` STREAM), 4x AMD Radeon Pro Vega II Duo (`gfx906`, `32 GiB` HBM2/die = `128 GiB` total), macOS Metal wave64
- **Target Model:** `GLM-5.4-LoopAware-IQ2` (`19` GGUF shards, `199.874 GiB` disk, `75` physical MoE layers / `103` virtual passes with `blk.26..53` looped 2x) + `mtp-GLM-5.4-Q3_K_S.gguf` (`5.275 GiB`, `--spec-draft-n-max 3`)
- **Disposition:** **GO (opt-in `TOSH_C15G_HOST_CACHE_MIB`, default OFF, kill-switch `TOSH_C15G_HOST_CACHE_DISABLE=1`)**

---

## 1. Executive Summary

On `MacPro7,1`, `GLM-5.4-LoopAware-IQ2` has **`181.336 GiB`** (`185,688.00 MiB`) of unique physical MoE expert weights across `75` physical layers (`19,200` unique experts; `256.805 GiB` virtual pass volume due to `1.4162x` loop aliasing on `blk.26..53`), while live 4-die HBM2 expert budgets hold `78.71 GiB` (`8K` C15-E headroom-matched) or `66.21 GiB` (`128K` static). The remaining `102.7-115.1 GiB` of experts miss HBM2 and under stock `LLAMA_MOE_CACHE_DIRECT_IO=1` re-read `1,210 GiB` (8K) to `1,393 GiB` (128K) from NVMe at `3.21 GiB/s` across a 5-turn workload.

C15-G audited all existing host caching paths (reusing U6), priced every promotion and demotion direction from measured Metal/PCIe/NVMe/VM micro-benchmarks, ran a 272-cell calibrated multi-tier replay across 4 workloads and 4 HBM2/placement regimes, and validated an opt-in bounded `F_NOCACHE` host expert tier (`TOSH_C15G_HOST_CACHE_MIB=122880`, `TOSH_C15G_HOST_HEADROOM_MIB=32768`, `TOSH_C15G_HOST_POLICY=shadow_hot`) live on 4x Vega II Duo:

1. **Paired 4-Arm 8K ABBA (`OFF_1 -> ON_1 -> ON_2 -> OFF_2`, same binary via `TOSH_C15G_HOST_CACHE_DISABLE=1`, `TOSH_C15E_OWNER_PREFILL=1`, `TOSH_ADD_RMS_MUL_DISABLE=1`, uniform `256 MiB` dynamic zero-syscall-rebalance engine, `0.13%` ON-arm drift):**
   - **5-turn wall:** `463.09 s -> 290.67 s` (**`-37.23%`**, `-172.42 s`; initial cold-boot `0.006%` UBC static-4-pool ABBA: `471.68 -> 290.19 s`, `-38.48%` / `+62.54%` E2E / `+82.99%` decode)
   - **Committed E2E throughput:** `0.6912 -> 1.1009 tok/s` (**`+59.27%`**; cold-boot control `+62.54%`, replay predicted `+62.14%`)
   - **Active decode throughput:** `1.4754 -> 2.6097 tok/s` (**`+76.87%`**; cold-boot control `+82.99%`)
   - **ITL p95:** `2,920.8 -> 1,609.7 ms` (**`-44.89%`**)
   - **Cold TTFT (Turn 1):** `72.52 -> 60.37 s` (**`-16.76%`**, `on_1 = 60.24 s`, `on_2 = 60.49 s`, `-1.86 s` faster than the initial static 4-pool layout via `87.5%` looped `blk.26..53` pass-0 -> pass-1 host reuse and `0`-`munmap` warm chunk transfer)
   - **Warm TTFT mean (Turns 2..5):** `43.33 -> 25.01 s` (**`-42.29%`** on top of C15-E's `-38.7%`, cumulative `2.84x` vs pre-C15-E `70.96 s`)
   - **NVMe & Host Traffic:** Engine DIO reads `1,186.56 -> 321.88 GiB` (**`-72.87%`**, `-864.67 GiB`; `proc_diskio` `1,159.73 -> 327.01 GiB`, `-71.80%`), with **`864.55 GiB` (`72.52%`)** of HBM2 misses served from Host RAM (`269,053` hits identical across `on_1`/`on_2`) and **`0.00 GiB` PCIe D2H**
   - **Unique resident weights (HBM2 + Host RAM):** `78.54 GiB` live HBM2 + `83.28 GiB` strictly exclusive Host RAM (`35.62 GiB` clean HBM2 shadow) = **`161.82 GiB / 181.34 GiB` (`89.2%`)**
   - **macOS VM & Parity:** `peak_rss = 120.60 GiB`, `39.62 GiB` live `mem_avail` floor (`32 GiB` reserve), **`0` delta compressions**, **`0` delta swapouts**, **`0` process pageins**, **`0.000 GiB` UBC growth**, **`pressure_level = 1`** (cold-boot control: `0.0 MiB` swap, `0.00 GiB` compressor, `0.012 GiB` UBC), **`960/960` (`1,280/1,280` total) bit-exact greedy parity**
2. **Static 128K (`66.21 GiB` HBM2):** Wall `540.01 -> 326.74 s` (`-39.49%`), E2E `0.5926 -> 0.9794 tok/s` (**`+65.27%`**; replay predicted `+65.28%`), active decode `1.1835 -> 2.1329 tok/s` (**`+80.22%`**), ITL p95 `-49.33%`, warm TTFT `-46.06%`, NVMe reads `1,393.36 -> 413.29 GiB` (`-70.34%`), `320/320` exact parity.
3. **Live C15-C 5-Rung Elastic Resize + Refill (`8K -> 16K -> 32K -> 64K -> 128K -> 8K`):** `5/5` resizes PASS (`238.7-310.5 ms`), `144/144` exact parity, Turn 1 (`nt=281` cold) TTFT **`76.69 -> 65.98 s` (`-13.97%`**, turning the initial static-pool `81.74 s` / `+6.6%` Belady-thrashing regression into a `-15.76 s` win via dynamic cross-class chunk sharing, raising pass-1 host reuse from `0.0%` to `90.3%`), Turn 2 post-resize decode `1.134 -> 1.992 tok/s` (`+75.6%`), Turn 3 refill decode `1.578 -> 2.970 tok/s` (`+88.2%`), total wall `300.06 -> 219.18 s` (`-26.95%`), NVMe `854.02 -> 384.76 GiB` (`-54.95%`).
4. **Live macOS Page-Cache Control (`LLAMA_MOE_CACHE_DIRECT_IO=0`):** Explicitly falsifies Linux kernel-reclaim transfer (`arXiv:2608.12103`) on macOS. Starting from cold `0.009%` UBC on the identical 5-turn workload, `DIO=0` suffers a **`392.44 s` cold TTFT (`6.50x` slower than C15-G)**, **`60.65 s` warm TTFT (`2.43x` slower)**, **`0.4040 tok/s` E2E (`-40.4%` vs stock DIO, `2.73x` slower than C15-G)**, and violates the memory-pressure guard by driving `160.27 GiB` UBC (`80.2%` of the model), `161.04 GiB` RSS, `3.71 GiB` memory compression (`3.00M` compressions), `45.75 MiB` swap (`11,693` swapouts), and `55.38M` process pageins.
5. **Live Robustness & Edge-Case Verification:** Verified live on 4-die `GLM-5.4` that `LLAMA_MOE_CACHE_DIRECT_IO=0` + `TOSH_C15G_HOST_CACHE_MIB` cleanly refuses double-buffering (avoiding UBC + anon OOM), active `munmap()` pressure shedding (`TOSH_C15G_HOST_SIMULATE_PRESSURE=1500`) reclaims `4.69 GiB` of real kernel `phys_footprint` (`5,720 -> 919 MiB`, `22` `256 MiB` chunks shed, `32/32` exact parity), and multi-slot `-np 2 --kv-unified` + `--moe-cache-cpu-share 0.25` speeds up `1.43x` (`136.22 -> 95.25 s`, `225.85 GiB` host hits, `32/32` exact parity, bit-identical HBM/CPU miss counts).
6. **Published Handoff for C15-F and OPT1:** After C15-G (`3,974.98 GiB` total 5-turn expert demand), **`81.54%` of decode/verify HBM2 misses (`455.16 / 558.21 GiB`, `15.62%` of all decode demand) and `65.17%` of prefill misses (`409.40 / 628.24 GiB`, `38.57%` of prefill demand) are served from Host RAM**, leaving only **`3.54%` of decode expert demand on NVMe** (`8.10%` overall; `80.84%` decode / `70.15%` overall HBM2 hit). C15-F's primary crossover is therefore Host-RAM CPU VNNI vs Host-to-GPU PCIe H2D (`9.65 GiB/s`) + Metal HBM2, not NVMe vs CPU.

---

## 2. Step 1: U6 Audit & Exact Unique-Byte Tier Inventory

Audit script: `tools/c15g/audit_tiers.py`; raw output: `runs/c15g/audit/tier_inventory.json`.

### 2.1 Compatibility of Existing Host Paths (Reusing U6)

| Existing Host Path | Source Location | `GLM-5.4` + MacPro7,1 Metal Status | Root Cause / Findings |
|---|---|---|---|
| `tosh-moe` bounded host cache (`TOSH_DMOE_HOST_CACHE_MIB`) | `bellows-llama/src/tosh-moe/tosh-hostcache.cpp`, `llama-tosh-dmoe.cpp:1734-1740` | **INCOMPATIBLE** | Hard-throws `DMOE_UNSUPPORTED_MODEL` on shared/looped expert banks; single-GPU `MTL0` only (`dmoe_init`); mutually exclusive with `-cmoe`; indexes `106 x 256` virtual layers without loop deduplication; wires pool via `mlock_paced` and double-buffers in UBC unless `TOSH_DMOE_HOST_NOCACHE` is set. |
| `llama_moe_cache` pinned host mappings (`moe_cache_pins`) | `bellows-llama/src/llama-moe-cache.cpp:585-635` | **NO-OP on Metal** | `ggml_backend_metal_get_proc_address` does not export `ggml_backend_register_host_buffer`; `0.00 MiB` pinned. |
| `--load-mode none \| dio \| mlock \| mmap+mlock` | `bellows-llama/src/llama-model-loader.cpp` | **INCOMPATIBLE** | Host-resident weights (`181.34 GiB` MoE + `0.73 GiB` `token_embd` = `182.06 GiB`) exceed live `llama_mem_available` (`152.16 GiB` of `176.00 GiB`), causing mlock failure or severe swap/compression. |
| `LLAMA_MOE_CACHE_DIRECT_IO=1` (`moe_cache_reader`) | `bellows-llama/src/llama-moe-cache.cpp:2095-2157` | **COMPATIBLE (Stock Baseline)** | 8-thread `F_NOCACHE` `pread()` into `32 x 2 MiB` staging slots per die (`256 MiB` total across 4 dies). Keeps `GLM-5.4` UBC at `0.006%` (`0.012 GiB`) and sustains `3.21 GiB/s` NVMe, but performs zero host-RAM reuse. |
| `LLAMA_MOE_CACHE_DIRECT_IO=0` (`mmap` / macOS XNU UBC) | `bellows-llama/src/llama-mmap.cpp` | **COMPATIBLE (Control)** | Faults `CPU_Mapped` ranges into XNU UBC (`MADV_NORMAL`). Suffers `0.66 GiB/s` cold fault cliff (`4.9x` slower than DIO) and unbounded UBC growth (`160.3 GiB`) inducing compression + swap. |

### 2.2 Exact Physical Weight Inventory (Loop Aliases Deduplicated)

All 19 target shards (`GLM-5.4-LoopAware-IQ2-*.gguf`) and the draft GGUF (`mtp-GLM-5.4-Q3_K_S.gguf`) were parsed from raw GGUF v3 headers and cross-checked with **`0.00 MiB` error** against live `llama-server` logs (`runs/c15e/abba_8k_headroom_uninst/on_1.server.log`, `runs/c15c/c4_abba/on_1.server.log`):

| Tier / Weight Class | Count | Unique Physical Size | Virtual Pass Size | Notes |
|---|---:|---:|---:|---|
| Target GGUF total on disk (`19` shards) | `1,501` tensors | `199.874 GiB` (`199.865 GiB` tensors) | - | `0` duplicate physical file ranges (`9.11 MiB` headers/pad) |
| Target non-MoE GPU weights (`MTL0..3`) | `1,275` tensors | `17.802 GiB` (`18,229.45 MiB`) | `17.802 GiB` | `5,279.5 / 3,646.1 / 4,703.7 / 4,600.3 MiB` |
| Target `token_embd` (`CPU_Mapped`) | `1` tensor | `0.727 GiB` (`744.43 MiB`) | `0.727 GiB` | Mapped once on host |
| **Target MoE unique physical experts** | `75` phys layers / `225` tensors / `19,200` experts | **`181.336 GiB` (`185,688.00 MiB`)** | **`256.805 GiB`** (`103` virt passes) | **`1.4162x` loop alias ratio** (`blk.26..53` looped 2x); `0.00 MiB` duplicate `CPU_Mapped` virtual mapping |
| Draft `mtp-GLM-5.4-Q3_K_S.gguf` | `30` tensors | `5.275 GiB` (`5,002.6 MiB` `MTL3` + `389.9 MiB` `CPU_Mapped`) | `5.275 GiB` | Co-resident on `MTL3` |

- **Per-die MoE ownership (`-sm layer -ts 27,22,28,23`):**
  - `MTL0` (`blk.3..21`, `19` phys / `19` virt): `43.125 GiB` unique (`44,160.0 MiB`)
  - `MTL1` (`blk.22..38`, `17` phys / `30` virt, `13` looped 2x): `43.852 GiB` unique (`44,904.0 MiB`), `78.891 GiB` virtual
  - `MTL2` (`blk.39..60`, `22` phys / `37` virt, `15` looped 2x): `55.852 GiB` unique (`57,192.0 MiB`), `96.281 GiB` virtual
  - `MTL3` (`blk.61..77`, `17` phys / `17` virt): `38.508 GiB` unique (`39,432.0 MiB`)
- **Expert & Projection Alignment:** All `225` MoE tensors have `nb[2] % 4096 == 0` across 4 exact projection size classes (`2.625`, `3.09375`, `3.46875`, `3.84375 MiB`; 3 expert sum classes: `8.8125 MiB` x 36L, `9.65625 MiB` x 11L, `10.78125 MiB` x 28 looped L). Because GGUF file offsets are 32-byte aligned (`skew != 0`), host slabs aligned to 4096 B require `p.buf + p.skew` copying out of `F_NOCACHE` 4 KiB-aligned `pread()` staging slots.
- **Fit Budget on `176.000 GiB` Host RAM:** Idle `llama_mem_available = 152.35 GiB` (`152.16 GiB` at server load; wired `7.62 GiB`, anon `16.36 GiB`, compressor `0.00 GiB`, swap `0.00 MiB`). Reserving **`32.0 GiB` explicit OS headroom** leaves a **`120.0 GiB` safe host tier**, which combined with `78.71 GiB` HBM2 (`198.7 GiB` aggregate) exceeds the `181.34 GiB` MoE corpus when duplication is minimized.

---

## 3. Hardware Transfer & macOS VM Micro-Benchmarks

Executed sequentially on `MacPro7,1` via `tools/bellows-gpu-run` (`runs/c15g/pcie_probe.mm`, `peak 364.6 W / 42.8 C`, `0` bytecheck diffs) and cold-file probes on `/Users/malzzz/models/Clef-2-Q8_0.gguf` (leaving `GLM-5.4` untouched at `0.006%` UBC):

| Transfer / Memory Path (Real Expert/Projection Sizes `3.09-10.78 MiB`) | Measured Bandwidth | Latency (`3.47 MiB` proj / `10.78 MiB` exp) | Design Implication |
|---|---:|---:|---|
| HBM2 `D2D` (`MTLBlitCommandEncoder`) | `153-310 GB/s` (`~240 GiB/s`) | `16-37 us` | In-VRAM copy is ~25x faster than PCIe |
| Host RAM `memcpy` (4T Xeon W-3245) | `20.62 GB/s` (`19.20 GiB/s` copy = `41.2 GB/s` DRAM) | `181 / 562 us` | Negligible vs NVMe |
| **`MAP_ANON` first-touch zero-fill (1T vs 8T)** | **`2.17 GiB/s` (1T) vs `11.30 GiB/s` (8T)** | `1,600 vs 307 us` | **Critical:** 1T zero-fill is SLOWER than NVMe DIO! Host slab writes MUST execute inside the 8 `moe_cache_reader` worker threads (`11.30 GiB/s` = `3.5x` faster than NVMe) |
| PCIe H2D `stage_set` 4T (`ggml_metal_device_stage_set`) | `10.38-11.02 GB/s` (`9.65-10.26 GiB/s`) | `312-381 us` / `1,154 us` | **`3.0x` faster than NVMe DIO** (`9.65` vs `3.21 GiB/s`) |
| PCIe H2D `newBufferWithBytesNoCopy` (4K aligned) | `11.06-11.54 GB/s` (`10.30-10.75 GiB/s`) | `281-362 us` / `993 us` | Capped by Metal `32 GiB` working-set limit per device |
| PCIe D2H `stage_get` (serial sync) | `6.36-7.31 GB/s` (`6.72 GiB/s` eff) | `433-556 us` / `1,546 us` | Synchronous D2H eviction stalls cost `+1.55 ms` per expert |
| PCIe D2H `nocopy` (batched) / BiDir (H2D+D2H 2 queues) | `11.22-11.87 GB/s` / `8.92-9.29 GB/s` each dir | `974 us` / `1,237 us` (`+244 us` tax) | Bidirectional PCIe is full-duplex (`18.6 GB/s` sum) but blocked on >32 GiB pools by Metal working-set limits |
| **NVMe `F_NOCACHE` `pread` (8T on GLM-5.4 shards)** | **`3.45-3.47 GB/s` (`3.21-3.23 GiB/s`)** | **`1,048 us` / `3,280 us`** | Baseline miss bottleneck |
| **Cold `mmap` `MADV_NORMAL` 4T (`llama-mmap` default)** | **`0.66 GiB/s`** (`MADV_RANDOM` 4T: `0.19 GiB/s`) | **`5,250 us` / `16,300 us`** | **`4.9x` slower than 8T `F_NOCACHE` DIO!** |
| Warm `mmap` (already resident in XNU UBC, 1T / 4T) | `9.32 / 14.45 GiB/s` | `372 / 240 us` | Fast only after paying catastrophic cold faults & UBC pressure |

**macOS `F_NOCACHE` + UBC Measurement Trap:** Probing `MADV_DONTNEED` confirmed Darwin does NOT evict UBC pages on `MADV_DONTNEED`, and `F_NOCACHE pread()` still hits already-resident UBC pages (`6.13 GB/s` vs `3.45 GB/s` cold disk). Consequently, all cold-disk `F_NOCACHE` ABBA, 128K, elastic, eviction, and KL benchmarks were executed BEFORE the live `LLAMA_MOE_CACHE_DIRECT_IO=0` page-cache control, with read-only `mincore()` confirming `0.006%-0.009%` (`0.012-0.018 GiB`) UBC residency before every arm.

---

## 4. Steps 2 & 3: Calibrated 272-Cell Replay & Bidirectional Migration Pricing

Replay harness: `tools/c15g/tier_replay.py` (unit-tested in `tools/c15g/test_c15g.py`, `4/4` PASS verifying bit-exact equivalence to `ResizableClassLRUGroup.step_small`, byte conservation, shadow-hottest eviction, strict exclusive zero duplication, and looped pass-0 -> pass-1 host reuse). Raw results: `runs/c15g/replay/c15g_replay_results.json` (`4` configs x `4` workloads x `17` policies = `272` cells).

### 4.1 Pricing Both Directions of Promotion and Demotion

For each HBM2 miss and eviction, three demotion mechanisms were priced:
1. **Clean File-Backed Reread (`dio_stock`):** Zero host RAM (`0 GiB`), zero D2H (`0 us`), but every future revisit pays NVMe `3.21 GiB/s` (`3.28 ms` per `10.78 MiB` expert).
2. **Retain Clean Host Copy / Shadow-First Eviction (`excl_shadow_hot`, `excl_drop_tail`, `selective_rep`):** Because model weights are read-only, retaining a clean host copy on HBM2 load (`F_NOCACHE` 8T parallel copy at `11.3-19.2 GiB/s` overlapped/amortized with NVMe) costs **`0.00 GiB` PCIe D2H**. Placing copies of HBM2-resident experts onto a separate `shadow` list and evicting `shadow` slots BEFORE `main` (HBM2-exclusive) slots naturally drives the tiers mostly exclusive (`~161-164 GiB` unique in `78.7 + 120 GiB`, only `~35-37 GiB` transient shadow overlap) while giving **free zero-PCIe demotion** (an O(1) list move when HBM2 evicts a still-shadowed expert) and **`60.4%` host-RAM refill after C15-C elastic resizes**.
3. **PCIe D2H Eviction Bounce (`excl_d2h_serial`, `hybrid_d2h_serial`, `hybrid_d2h_bidir`):** Strict exclusive D2H achieves maximum unique residency (`180.7 GiB`, cutting NVMe `-95.9%` to `194.7 GiB` cold-only), **but serial PCIe D2H (`6.72 GiB/s`, `2,115 GiB` D2H traffic) stalls decode and regresses E2E to `+53.52%` (`1.449 tok/s` decode) vs zero-D2H `excl_shadow_hot_120g`'s `+80.29%` (`2.163 tok/s` decode)**! Even `hybrid_d2h_serial_120g` (`+70.15%`, `1,417 GiB` D2H) loses to zero-D2H `excl_shadow_hot_120g`. Only hypothetical zero-copy full-duplex D2H (`hybrid_d2h_bidir_120g`, blocked on macOS by Metal's 32 GiB `newBufferWithBytesNoCopy` working-set limit) edges ahead (`+97.4%..+101.9%`). Strict D2H also delivers `0.0%` host refill after C15-C Hybrid 1-drop resizes (`58.2 GiB` refill lost vs `60.4%` under `shadow_hot`).

### 4.2 Replay Comparison Matrix (`8k_c15e_owner` & `128k_c15e_owner` vs `8k_base_mtl0`)

All `120 GiB` policies reserve `>= 32.0 GiB` OS headroom (`peak_rss <= 122 GiB`, zero memory pressure). `mmap_ubc_145g` models macOS XNU UBC (`0.66 GiB/s` cold faults, `145 GiB` pressure-risk cap):

| Config & Policy | Cold E2E (Delta) / NVMe | Continuous E2E (Delta) / NVMe | Growing + 5 Resizes E2E / Resize Host Refill | Alternating E2E (Delta) / Uniq RAM+HBM | Cold / Warm TTFT (Cont.) | PCIe D2H |
|---|---:|---:|---:|---:|---:|---:|
| **`8k_c15e_owner` (`78.71 GiB` HBM2)** | | | | | | |
| `dio_stock` (baseline) | `0.5151` (`0.0%`) / `5,755G` | `0.5986` (`0.0%`) / `4,790G` | `0.5295` (`0.0%`) / `0.0%` | `0.5892` (`0.0%`) / `78.5G` | `58.99 / 28.55 s` | `0 G` |
| `mmap_ubc_145g` (REJECTED: pressure) | `0.3207` (`-37.7%`) / `1,765G` | `0.7008` (`+17.1%`) / `516G` | `0.5136` (`-3.0%`) / `79.2%` | `0.6861` (`+16.5%`) / `167.4G` | `211.30 / 23.32 s` | `0 G` |
| `inclusive_64g` / `96g` / `120g` | `+21.7%` / `+35.6%` / `+51.3%` | `+26.0%` / `+47.4%` / `+73.8%` | `+24.0%` / `+42.0%` / `+67.7%` (`60.5%`) | `+25.9%` / `+45.9%` / `+72.4%` (`152.5G`) | `50.07 / 16.09 s` (`120g`) | `0 G` |
| `excl_shadow_hot_96g` / `112g` | `+49.6%` / `+58.1%` | `+62.2%` / `+73.6%` | `+60.9%` / `+71.3%` (`47.0%`/`56.4%`) | `+61.3%` / `+73.1%` (`147.5G`/`158.5G`) | `50.07 / 15.48 s` (`112g`) | `0 G` |
| **`excl_shadow_hot_120g` (SELECTED)** | **`0.8352` (`+62.14%`) / `1,818G`** | **`1.0792` (`+80.29%`) / `854G`** | **`0.9355` (`+76.68%`) / `60.4%`** | **`1.0588` (`+79.70%`) / `163.8G`** | **`50.07 / 14.86 s`** | **`0 G`** |
| `excl_drop_tail_120g` / `selective_rep_120g` | `+61.99%` / `+62.20%` | `+80.20%` / `+80.37%` | `+76.56%` / `+76.71%` (`60.7%`/`60.2%`) | `+79.62%` / `+79.79%` (`163.5G`/`163.9G`) | `50.07 / 14.85 s` | `0 G` |
| `excl_shadow_hot_120g_nopf` (no prefill admit) | `+26.25%` / `3,620G` | `+62.7%` / `1,440G` | `+55.51%` / `68.8%` | `+62.05%` / `162.1G` | `58.99 / 16.74 s` | `0 G` |
| `excl_d2h_serial_120g` / `hybrid_d2h_serial` | `+40.34%` / `+57.54%` | `+53.52%` / `+70.15%` | `+52.09%` / `+65.44%` (`0.0%`/`31.4%`) | `+53.63%` / `+69.30%` (`180.7G`) | `50.07 / 12.52 s` | `2,115G` / `1,417G` |
| `hybrid_d2h_bidir_120g` (blocked >32G) | `+69.21%` / `1,471G` | `+101.3%` / `195G` | `+94.83%` / `31.4%` | `+101.93%` / `180.7G` | `50.07 / 12.52 s` | `1,417G` |
| **`8k_base_mtl0` (Pre-C15-E Control)** | | | | | | |
| `dio_stock` vs `excl_shadow_hot_120g` | `0.4138 -> 0.6628` (`+60.17%`) | `0.4350 -> 0.7483` (`+72.02%`) | `0.4146 -> 0.6986` (`+68.50%`, `52.2%`) | `0.4317 -> 0.7386` (`+71.09%`, `140.9G`) | `58.99 -> 50.07 / 50.85 -> 28.26 s` | `0 G` |
| **`128k_c15e_owner` (`66.21 GiB` HBM2)** | | | | | | |
| `dio_stock` vs `excl_shadow_hot_120g` | `0.4677 -> 0.7730` (`+65.28%`) | `0.5218 -> 0.9313` (`+78.48%`) | `0.5144 -> 0.9083` (`+76.57%`) | `0.5146 -> 0.9152` (`+77.85%`, `154.9G`) | `58.99 -> 50.07 / 32.41 -> 17.11 s` | `0 G` |

**Super-additive Composition with C15-E:** Holding host tier fixed at `excl_shadow_hot_120g`, adding C15-E owner prefill (`8k_c15e_owner` `1.0792 tok/s`) beats `8k_base_mtl0` (`0.7483 tok/s`) by **`+44.2%`** (`-23%` PCIe H2D traffic) because C15-E serves HBM2-resident experts via `240 GiB/s` D2D on `MTL1..3` instead of consuming `9.65 GiB/s` Host-to-`MTL0` PCIe H2D and evicting host slots with redundant copies.

---

## 5. Step 4: Live Engine Prototype & 4-Die `GLM-5.4` Verification

### 5.1 Engine Implementation (`bellows-llama`)

Wired cleanly behind strictly opt-in environment flags (`0` allocation, `0` extra splits, `0.00 MiB` VRAM delta when unset or disabled):
- **Toggles:** `TOSH_C15G_HOST_CACHE_MIB=<mib|auto>` (default OFF, strict finite positive validation), `TOSH_C15G_HOST_CACHE_DISABLE=1` (hard kill-switch), `TOSH_C15G_HOST_HEADROOM_MIB` (default `32768` MiB = `32 GiB` dynamic cap against live `llama_moe_cache_mem_available()`), `TOSH_C15G_HOST_POLICY=shadow_hot|drop_tail|inclusive` (default `shadow_hot`), `TOSH_C15G_HOST_ADMIT_LARGE=1|0` (default `1`), `TOSH_C15G_HOST_INJECT_FAIL=<n>` (deterministic read-failure injection), `TOSH_C15G_HOST_SIMULATE_PRESSURE=<n>` (deterministic pressure-shedding test trigger).
- **Files Modified:** `bellows-llama/src/llama-moe-cache.{h,cpp}`, `bellows-llama/src/llama-ext.h`, `bellows-llama/src/llama-context.{h,cpp}`, `bellows-llama/tools/server/server-context.cpp`, `bellows-llama/tests/test-llama-archs.cpp`.
- **Key Mechanisms:**
  1. **Dynamic Uniform-Chunk `MAP_ANON` Slab Pools (`256 MiB` chunks, Zero-Syscall Warm Rebalancing):** Deduplicates looped `blk.26..53` by canonical physical `ggml_tensor * w`, maps `4 KiB`-aligned uniform chunks (`256 MiB` on `GLM-5.4`, `480` chunks for `120 GiB`, `< 0.91%` VA tail / `0.00%` untouched RSS waste) on demand under a unified global byte budget, and apportions steady-state per-class targets via Hamilton proportional apportionment. During cold start (`blk.26..53` pass 0 -> pass 1), looped classes temporarily borrow headroom above their steady-state share (`87.5%-90.3%` pass-1 host hit rate vs `0.0%-56.3%` under rigid per-class static pools), and when `blk.54..77` arrives, strict monotone rebalancing transfers `52` warm `256 MiB` chunks in O(1) via `recycled_chunks` with **zero `munmap()`, zero `mmap()`, zero TLB shootdowns, and zero re-zeroing** (`blk.62..69` runs at `3.17 GiB/s` vs `2.56 GiB/s` under `munmap` rebalancing).
  2. **8-Thread Parallel Copy Inside `moe_cache_reader` Workers:** Workers copy `p.buf + p.skew -> p.host_dst` in parallel across all 8 I/O threads immediately after `pread()`, avoiding the single-threaded `2.17 GiB/s` `MAP_ANON` first-touch zero-fill bottleneck (`11.30 GiB/s` across 8T).
  3. **Atomic Fill Commit/Abort, Double-Cache Guard, & Async-Backend Sync:** Slots enter `LIST_LOADING` (`slot_of == -2`, preventing duplicate in-flight fills) and are only published via `finish_fill(pf, ok)` after ALL worker slices complete; any `pread` error aborts, recycles the slot, increments `failed_fills`, disables DIO, and falls back to stock `mmap`. Refuses to enable anonymous host slabs when `LLAMA_MOE_CACHE_DIRECT_IO=0` on mmap'd GGUFs (preventing double UBC + anonymous RSS exhaustion). Synchronizes pending async host-hit transfers before overwriting/unmapping slabs on non-sync-copy backends (e.g. CUDA/HIP; zero-cost no-op on Metal where `set_tensor_async` copies synchronously).
  4. **Zero-PCIe Shadow Demotion & Elastic Resize Sync:** `on_hbm_evict()` promotes surviving shadow entries to `LIST_MAIN` MRU in O(1); `sync_shadows_with_hbm()` reconciles all shadow entries immediately after C15-C `resize_budgets()`.
  5. **Active macOS Memory-Pressure Shedding (`munmap()`):** Checks `kern.memorystatus_vm_pressure_level` (throttled) and, when level `>= 2` (Warning/Critical), pauses new host admissions AND actively calls `munmap()` on `256 MiB` chunks (`25%` immediately on onset, then `1` chunk per subsequent pressure tick) to immediately return physical RAM (`rss` & `phys_footprint`) to macOS (verified live on Darwin where `MADV_FREE_REUSABLE` is a no-op on large anonymous mappings).

### 5.2 Stage 1 Hard Correctness, `MTL_DEBUG_LAYER=1`, & Kill-the-Mutant

- `test-c`: PASS (`rc=0`).
- `test-kv-cache` (GPU 3, `MTL_DEBUG_LAYER=1`): PASS (`rc=0`).
- `test-moe-routing` (GPU 3, `MTL_DEBUG_LAYER=1`): PASS (`0` failures).
- **4-Die `MTL_DEBUG_LAYER=1` (`0` Metal validation warnings):** `test-llama-archs -a '^(glm-loop|inkling2_loop|deepseek2)$'` **`34/34` PASS** (`60.93 s`, `peak 409.1 W / 42.6 C`, `NMSE <= 7.55e-10` on `glm-loop`). Includes 10-suite `check_c15g_host_tier()` verifying:
  - Cold-start looped pass-0 -> pass-1 reuse (`hs.hits > 0 && hs.hit_bytes > 0`) and exact parity across all 3 policies (`shadow_hot`, `drop_tail`, `inclusive`).
  - Forced capacity eviction (`0.25 MiB` budget -> `hs.evictions > 0 && hs.used_bytes <= hs.budget_bytes`) with exact reload parity.
  - Hard kill-switch `TOSH_C15G_HOST_CACHE_DISABLE=1` (`!hs.enabled && hs.budget_bytes == 0`).
  - Post-C15-C elastic cold-drop resize (`hs_post_rz.shadow_bytes == 0`, `hs_after.hits > hs_post_rz.hits`, exact parity).
  - Injected read failure fallback (`TOSH_C15G_HOST_INJECT_FAIL=2` -> `hs.failed_fills > 0`, exact parity).
  - Adversarial env parsing (`0`, `-5`, `abc`, `64abc`, `1e15` huge overflow clamp, headroom > `mem_avail`).
  - `TOSH_C15G_HOST_ADMIT_LARGE=0` large-prefill non-admission with exact parity.
  - Active `munmap()` pressure shedding (`TOSH_C15G_HOST_SIMULATE_PRESSURE=16` -> `hs.pressure_pauses > 0 && hs.used_bytes < hs.peak_used_bytes`, exact parity).
  - Multi-slot `-np 2 --kv-unified` combined with `moe_cache_cpu_share=0.5f` (`hs.hits > 0`, exact parity).
- **Kill-the-Mutant Proofs:** (1) Disabling the `!ok` abort guard in `moe_host_tier::finish_fill()` immediately failed `test-llama-archs -a '^glm-loop$'` (`GGML_ASSERT(hs.failed_fills > 0)`, `rc=-6`); (2) early-returning in `moe_host_tier::shed_under_pressure()` immediately failed `test-llama-archs -a '^glm-loop$'` (`GGML_ASSERT(hs.used_bytes < hs.peak_used_bytes)`, `rc=-6`); both reverted cleanly and re-verified green under 4-die `MTL_DEBUG_LAYER=1`.
- **Python Unit Tests:** `python3 -m unittest -v tools/c15g/test_c15g.py`: **`6/6` PASS** (including regression tests for zero-miss `slot_cache` HBM2 hit preservation, `by_die`/`looped`/`non_looped` totals, and `startup_line`/`rebal`/`shed` log parsing).

### 5.3 Formal 4-Arm 8K Paired ABBA, Static 128K, & Live macOS Page-Cache Control

Executed strictly sequentially via `tools/bellows-gpu-run run --profile llama --dies 0,1,2,3` on the exact same 5-turn `GLM-5.4` + `MTP3` workload (`cold_start` + `warm_growing_1` + `warm_growing_2` + `warm_unseen_proj_a` + `warm_unseen_proj_b`, `64` tok/turn = `320` tok/arm, `TOSH_C15E_OWNER_PREFILL=1`, `TOSH_ADD_RMS_MUL_DISABLE=1`, `0` AppleSMC guard trips across all arms, `peak <= 615.5 W / 59.0 C`):

| Live 4-Die Suite (`GLM-5.4` + `MTP3`, 5 turns / 320t) | Wall (s) | E2E (tok/s) | Active Decode (tok/s) | ITL p95 (ms) | Cold / Warm TTFT (s) | Engine DIO / `proc_diskio` | Host Hits / Peak RSS / Delta UBC | Delta Swap / Comp / Pageins | Greedy Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8K ABBA `OFF` (final binary, `DISABLE=1`, mean)** | `463.09` | `0.6912` | `1.4754` | `2,920.8` | `72.52 / 43.33` | `1,186.56 / 1,159.73 GiB` | `0 GiB` / `1.68 GiB` / `+0.000 GiB` | `0 / 0 / 0` | Ref (`640/640`) |
| **8K ABBA `ON` (`120G shadow_hot`, `256 MiB` dynamic, `0.13%` drift)** | **`290.67` (`-37.23%`)** | **`1.1009` (`+59.27%`)** | **`2.6097` (`+76.87%`)** | **`1,609.7` (`-44.89%`)** | **`60.37 (-16.76%) / 25.01 (-42.29%)`** | **`321.88 (-72.87%) / 327.01 GiB (-71.80%)`** | **`864.55 GiB (72.5%)` / `120.60 GiB` / `+0.000 GiB`** | **`0 / 0 / 0`** | **`960/960` (`100%`)** |
| **8K `ON` Trace (`256 MiB` dynamic, C15-C+C15-E traces ON)** | `291.01` | `1.0996` | `2.5900` | `1,622.4` | **`59.84`** / `25.03` | `321.88 / 327.20 GiB` | `864.55 GiB (72.5%)` / `120.54 GiB` / `+0.000 GiB` | `0 / 0 / 0` | **`320/320` (`100%`)** |
| *(Cold-boot `0.006%` UBC control, initial static 4-pool: `OFF` -> `ON`)* | `471.68 -> 290.19` (`-38.48%`) | `0.6784 -> 1.1027` (`+62.54%`) | `1.4371 -> 2.6298` (`+82.99%`) | `2,848.2 -> 1,671.8` (`-41.30%`) | `69.65 -> 62.23` / `44.76 -> 24.92` | `1,186.53->335.25` / `1,210.02->358.03 GiB` | `851.25 GiB (71.6%)` / `121.15 GiB` / `0.012 GiB` | `0.0M / 0.00G / 0` | `960/960` (`100%`) |
| **8K `ON 32G` Eviction Stress** (`evict_32g`, `321,119` evictions) | `445.51` | `0.7183` (`+5.88%`) | `1.6318` (`+13.55%`) | `2,590.4` | `69.45 / 44.48` | `1,060.6 / 1,082.91 GiB` | `127.51 GiB (10.8%)` / `33.68 GiB` / `0.016 GiB` | `0.0M / 0.00G / 0` | **`320/320` (`100%`)** |
| **8K macOS Page-Cache Control (`DIO=0`, cold `0.009%` UBC)** | **`792.06` (`+67.9%` slower)** | **`0.4040` (`-40.45%`)** | `2.0863` (`-20.1%` vs ON) | `2,005.1` | **`392.44 / 60.65`** | `0 / 234.35 GiB` | `0 GiB` / **`161.04 GiB`** / **`160.27 GiB`** | **`45.8M / 3.71G / 55.38M`** | **`320/320` (`100%`)** |
| **Static 128K `OFF`** (`66.21 GiB` HBM2, `DIO=1`) | `540.01` | `0.5926` | `1.1835` | `2,940.4` | `69.54 / 49.94` | `1,371.23 / 1,393.36 GiB` | `0 GiB` / `1.74 GiB` / `0.013 GiB` | `0.0M / 0.00G / 0` | Ref (`320/320`) |
| **Static 128K `ON` (`120G shadow_hot`)** | **`326.74` (`-39.49%`)** | **`0.9794` (`+65.27%`)** | **`2.1329` (`+80.22%`)** | **`1,489.8` (`-49.33%`)** | **`61.99 (-10.86%) / 26.94 (-46.06%)`** | **`390.33 / 413.29 GiB` (`-70.34%`)** | **`980.89 GiB (71.3%)` / `121.17 GiB` / `0.012 GiB`** | **`0.0M / 0.00G / 0`** | **`320/320` (`100%`)** |

*Note on final ABBA OS baseline:* Because the final 4-arm ABBA ran after the earlier live `DIO=0` UBC control and `cpu_share=0.25` edge check in the same boot, all 4 arms (`off_1`, `on_1`, `on_2`, `off_2`) started and ended with identical pre-existing `8.365 GiB` (`4.185%`) UBC, `13.75 MiB` idle swap, and `2.74 GiB` idle compressor, experiencing **`0` new compressions, `0` new swapouts, `0` process pageins, and `+0.000 GiB` UBC growth**.

- **Exact Byte Conservation:** Final 8K ABBA `off` DIO (`1,186.555 GiB`) matches `on` DIO (`321.882 GiB`) + Host Hits (`864.549 GiB`) = `1,186.431 GiB` (`0.010%` delta). On Static 128K, `off` DIO (`1,371.232 GiB`) matches `on` DIO (`390.333 GiB`) + Host Hits (`980.886 GiB`) = `1,371.219 GiB` (`0.001%` delta).
- **Dynamic Uniform-Chunk Rebalance Impact (`on_trace` `eval_seq=2`):** Eliminating rigid per-class static pools raised Turn 1 cold pass-1 host reuse from `30.39 -> 47.22 GiB` (`56.3% -> 87.5%`), cutting total 5-turn DIO by `-13.37 GiB` (`335.25 -> 321.88 GiB`). Switching from `50 MiB` `munmap`-rebalancing (`215` `munmap`/`mmap` pairs, slowing `blk.62..69` to `2.56 GiB/s` / `5.200 s`) to uniform `256 MiB` zero-syscall warm chunk transfers (`52` O(1) transfers, `0` `munmap`) boosted `blk.62..69` to **`3.17 GiB/s` (`4.201 s`)**, matching `blk.70..77` (`3.18 GiB/s`) and cutting Turn 1 cold TTFT to **`59.84-60.37 s`** (with `peak_rss` dropping `121.15 -> 120.60 GiB`).
- **Per-Die VRAM Free (`on_trace`):** `MTL0 = 4.70 GiB`, `MTL1 = 3.13 GiB`, `MTL2 = 3.24 GiB`, `MTL3 = 3.11 GiB` (`0.00 MiB` extra VRAM vs stock C15-E).
- **Live Budget-Cliff Confirmation (`32 GiB` vs `120 GiB`):** At `32 GiB` (`evict_32g`, smaller than the `75.5 GiB` looped `blk.26..53` working set), heavy prefill sweeps thrash the host tier (`321,119` evictions, `10.8%` hit rate, `+5.9%` E2E), confirming the replay knee that `>= 96-120 GiB` is required to capture multi-turn working sets.

### 5.4 Live Elastic Resize Refill, Robustness Edge Checks, Failure Injection, & Lossless `kl_check.py`

1. **Live C15-C 5-Rung Elastic Resize + Refill (`runs/c15g/elastic_refill/`, `19200,19600,20800,15800 <-> 16800,17400,18000,13200`):**
   - `elastic_off` (DIO): `5/5` resizes PASS (`236.2-299.6 ms`), Turn 1 (`nt=281` cold) `ttft = 76.69 s`, `dec = 1.097 tok/s`, `wall = 120.86 s`; Turn 2 (5 resizes + continuation) `wall = 114.34 s`, `ttft = 72.90 s`, `dec = 1.134 tok/s`; Turn 3 refill `wall = 74.81 s`, `ttft = 45.04 s`, `dec = 1.578 tok/s`; total `wall = 300.06 s`, `diskio = 854.02 GiB`.
   - `elastic_on` (`120G shadow_hot`, final `256 MiB` dynamic engine): `5/5` resizes PASS (`238.7-310.5 ms`, `< 10 ms` `sync_shadows_with_hbm` overhead), Turn 1 (`nt=281` cold) **`ttft = 65.98 s` (`-13.97%` vs OFF; `-15.76 s` faster than initial static-pool `81.74 s` Belady regression!)**, `dec = 1.899 tok/s` (**`+73.2%`**), `wall = 92.08 s` (`-23.8%`); Turn 2 `wall = 79.06 s` (**`-30.9%`**), `ttft = 55.46 s` (`-23.9%`), `dec = 1.992 tok/s` (**`+75.6%`**); Turn 3 refill `wall = 40.76 s` (**`-45.5%`**), `ttft = 24.94 s` (**`-44.6%`**), `dec = 2.970 tok/s` (**`+88.2%`**); total `wall = 219.18 s` (**`-26.95%`**, `1.369x`), `diskio = 384.76 GiB` (**`-54.95%`**, `450.17 GiB` host hits); **`144/144` (`100%`) bit-exact greedy parity**, `0` delta compressions/swapouts.
2. **Live Edge-Case Proofs (`runs/c15g/edge_checks/`):**
   - **Double-Cache Refusal Guard (`dio0_double_cache_guard.server.log`):** Passing `LLAMA_MOE_CACHE_DIRECT_IO=0` with `TOSH_C15G_HOST_CACHE_MIB=122880` cleanly logged a warning and disabled `host_tier` (`enabled: false`), preventing simultaneous XNU UBC + `120 GiB` anonymous slab OOM/swap.
   - **Active `munmap()` Pressure Shedding (`pressure_shed.arm.json`, `16 GiB`, `TOSH_C15G_HOST_SIMULATE_PRESSURE=1500`):** Filled `4,946.16 MiB` (`peak_used_mib`), then shed all `22` `256 MiB` chunks (`chunks_shed = 22`, `used_mib = 0.0`, `pressure_pauses = 84,673`), dropping kernel `ri_lifetime_max_phys_footprint` **`5,720.08 -> 918.80 MiB` (`-4.69 GiB` real macOS RAM actively reclaimed mid-run)** with **`32/32` (`100%`) bit-exact parity**.
   - **Multi-Slot `-np 2 --kv-unified` + `--moe-cache-cpu-share 0.25` (`np2_cpushare_summary.json`):** Wall **`136.22 -> 95.25 s` (`1.430x` / `-30.1%`)**, `69,448` host hits (`225.85 GiB`), bit-identical HBM/CPU miss counts (`hits=16969, misses=8533 (215 on the CPU)`), and **`32/32` (`16/16` + `16/16`) bit-exact parity**.
3. **Live Real-GGUF Failure Injection (`runs/c15g/inject_fail/`, `TOSH_C15G_HOST_INJECT_FAIL=50`):**
   - Triggered `failed_fills = 9` and `dio_disabled_after_fail = true` mid-prefill on real 19-shard `GLM-5.4` GGUFs (`hits = 3` prior to injection), cleanly aborted in-flight host slots, fell back to stock `mmap` reader, and matched `off_1` `cold_start` **`64/64` (`100%`) bit-exact**.
4. **Automated `tools/kl/kl_check.py` Lossless Validation (`OFF` vs `ON 120 GiB`, `top_k=20`, 2 `>= 195t` prompts, `TOSH_ADD_RMS_MUL_DISABLE=1`):**
   - **Pure-AR (`--no-draft`, `n_predict=16`, `runs/c15g/kl_audit_ar/`, `438,127` host hits = `1,408.91 GiB`):**
     - `score`: **PASS** `mean_kl = 0.0`, `max_kl = 0.0`, `max_tv = 0.0`, `top1_match = 100.00%` (`32/32`)
     - `align`: **PASS** `mean_kl = 0.0`, `max_kl = 0.0`, `max_tv = 0.0`, `top1_match = 100.00%` (`32/32`)
     - `xtf`: **PASS** `mean_kl = 0.0`, `max_kl = 0.0`, `max_tv = 0.0`, `top1_hit = 100.00%` (`32/32`, `ppl = 2.582`)
     - (`extend` stride=4 compares `B=4` vs `B=1` baseline Metal FP rounding: `mean_kl = 0.0112`, `top1 = 90.0%`, identical to C15-E stock control.)
   - **MTP3 (`--spec-draft-n-max 3`, `n_predict=32`, `runs/c15g/kl_audit/`, `703,896` host hits = `2,263.42 GiB`):**
     - `align`: **PASS** `mean_kl = 0.0`, `max_kl = 0.0`, `max_tv = 0.0`, `top1_match = 100.00%` (`64/64`)
     - (`score`/`xtf` compare `B=1` against `B=4` MTP3 recorded reference: `mean_kl = 0.0092`, `top1 = 93.75%`, identical to C15-E stock MTP3 behavior.)

---

## 6. Published Miss-Source Distribution & Handoff for C15-F and OPT1

Machine-readable manifest exported to `runs/c15g/c15g_miss_source_handoff.json` (sourced from exact `expert_bytes`-tagged `runs/c15g/trace_8k/on_trace.arm.json`, **`3,974.98 GiB`** total expert demand across 5 turns at `8K` C15-E + C15-G `120 GiB shadow_hot`, including all `6,420` 100%-HBM2-hit decode events):

| Execution Path / Slice | HBM2 Hit (GiB / % Dem) | Host RAM Hit (GiB / % Miss / % Dem) | NVMe DIO Miss (GiB / % Miss / % Dem) | `mmap` Fallback | Exposed Copy/IO Wait (s) |
|---|---:|---:|---:|---:|---:|
| **Decode & Verify (`ub <= 8`, `17,716` events)** | **`2,355.45` (`80.84%`)** | **`455.16` (`81.54%` / `15.62%`)** | **`103.04` (`18.46%` / `3.54%`)** | `0.00` | `76.43` |
| **Large Prefill (`> 32` rows, `1,545` events)** | **`433.09` (`40.81%`)** | **`409.40` (`65.17%` / `38.57%`)** | **`218.84` (`34.83%` / `20.62%`)** | `0.00` | `119.36` |
| **Total All Paths (`19,261` events)** | **`2,788.54` (`70.15%`)** | **`864.56` (`72.87%` / `21.75%`)** | **`321.88` (`27.13%` / `8.10%`)** | **`0.00`** | **`195.78`** |
| Looped `blk.26..53` (`10,472` events, `28` phys / `56` virt) | `1,714.42` (`74.26%`) | `461.33` (`77.62%` / `19.98%`) | `133.02` (`22.38%` / `5.76%`) | `0.00` | `92.64` |
| Non-looped `blk.3..25, 54..77` (`8,789` events, `47` phys) | `1,074.12` (`64.46%`) | `403.23` (`68.10%` / `24.20%`) | `188.86` (`31.90%` / `11.33%`) | `0.00` | `103.14` |
| Per-Die (`MTL0 / MTL1 / MTL2 / MTL3`) Host % of Miss | `67.4% / 73.3% / 69.5% / 68.6%` | `59.90% / 75.30% / 80.29% / 66.47%` | `40.10% / 24.70% / 19.71% / 33.53%` | `0.00` | `44.0 / 51.8 / 66.9 / 33.0` |

- **NVMe Miss Sub-Split (`321.88 GiB` total):** `178.72 GiB` (`55.5%`, `56,745` cold first-touch misses covering the corpus once) vs `143.15 GiB` (`44.5%`, `45,218` capacity misses).
- **Per-Prefill Evolution:**
  - Turn 1 cold (`188t`): `HBM2 8.94 GiB`, **`Host 47.22 GiB`** (`87.5%` pass-0 -> pass-1 loop reuse!), `NVMe 140.70 GiB` (`wait = 52.29 s`).
  - Turns 2..5 warm (`272t / 435t / 358t / 193t`): Host share of HBM2 misses climbs `75.0% -> 83.1% -> 88.4% -> 82.2%` (`NVMe` drops to `13.1-27.9 GiB/turn`, `wait = 15.4-18.4 s`).
- **Implications for `C15-F` (CPU vs GPU Miss Assignment):** Because `81.54%` of decode/verify misses now reside in Host RAM (`~1.15 ms` H2D upload at `9.65 GiB/s` vs `~0.56 ms` CPU 4-ch DDR4 read + VNNI compute + reduction), `C15-F` should classify misses into two distinct latency classes - `Host-resident` (`9.65 GiB/s` H2D) and `NVMe-cold/cap` (`3.21 GiB/s` DIO + H2D) - and evaluate whether CPU VNNI on `Host-resident` single-token misses beats PCIe H2D without incurring loss of future HBM2 residency.
- **Implications for `OPT1` (Cost-Based Execution Plans):** `C15-G` (`120 GiB shadow_hot`) composes cleanly with `C15-C` elastic HBM2 resize (`5/5` PASS, `-13.97%` cold TTFT, `+75.6%..+88.2%` post-resize decode) and super-additively with `C15-E` owner-die prefill (`+44.2%` over base `MTL0` + host tier), while exposing a steep budget knee between `32 GiB` (`+5.9%` E2E) and `96-120 GiB` (`+50%..+80%` E2E) that `OPT1` must enforce against the `>= 32 GiB` OS headroom floor.

---

## 7. Reproducible Commands & Artifacts

```sh
# 1. Step 1 inventory audit & unit tests
python3 -m tools.c15g.audit_tiers --out runs/c15g/audit/tier_inventory.json
python3 -m unittest -v tools/c15g/test_c15g.py

# 2. Steps 2-3 calibrated 272-cell multi-tier replay
python3 -m tools.c15g.tier_replay --out runs/c15g/replay/c15g_replay_results.json

# 3. Stage 1 C++ build & 4-die MTL_DEBUG_LAYER=1 verification
cmake --build bellows-llama/build -j --target llama-server test-llama-archs test-kv-cache test-c test-moe-routing
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 -- \
  env MTL_DEBUG_LAYER=1 GGML_METAL_DEVICES=4 bellows-llama/build/bin/test-llama-archs -a '^(glm-loop|inkling2_loop|deepseek2)$'

# 4. Live 4-die 8K ABBA arm (OFF via TOSH_C15G_HOST_CACHE_DISABLE=1; ON via TOSH_C15G_HOST_CACHE_MIB=122880)
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 62 --power-log runs/c15g/abba_8k/on_1.power.jsonl -- \
  python3 -m tools.c15g.run_c15g_live run_arm --out runs/c15g/abba_8k --arm-name on_1 \
  --extra-env TOSH_C15G_HOST_CACHE_MIB=122880 --extra-env TOSH_C15G_HOST_HEADROOM_MIB=32768 \
  --extra-env TOSH_C15G_HOST_POLICY=shadow_hot --extra-env TOSH_C15G_HOST_ADMIT_LARGE=1

# 5. Live 5-rung C15-C elastic resize + refill, automated KL audit, & macOS UBC control (run UBC control LAST!)
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 62 -- \
  python3 -m tools.c15g.run_c15g_live elastic_arm --out runs/c15g/elastic_refill --arm-name elastic_on \
  --extra-env TOSH_C15G_HOST_CACHE_MIB=122880 --extra-env TOSH_C15G_HOST_HEADROOM_MIB=32768 --extra-env TOSH_C15G_HOST_POLICY=shadow_hot
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 62 -- \
  python3 -m tools.c15g.run_c15g_live kl_audit --out runs/c15g/kl_audit_ar --host-mib 122880 --n-predict 16 --no-draft
tools/bellows-gpu-run run --profile llama --dies 0,1,2,3 --cool-to 62 -- \
  python3 -m tools.c15g.run_c15g_live run_arm --out runs/c15g/page_cache_ctrl --arm-name ubc_ctrl --direct-io 0 --turn-timeout 900 \
  --extra-env TOSH_C15G_HOST_CACHE_DISABLE=1
```

**Raw Artifact Index (git-ignored under `runs/c15g/`):**
- `runs/c15g/audit/tier_inventory.json` - exact GGUF + live-log + macOS VM inventory
- `runs/c15g/pcie_probe.mm` - Metal PCIe H2D/D2H/BiDir/D2D + NVMe DIO micro-benchmark
- `runs/c15g/replay/c15g_replay_results.json` - full 272-cell replay dataset
- `runs/c15g/abba_8k/{off_1,on_1,on_2,off_2}.{arm.json,server.log,vm.jsonl,power.jsonl}` + `abba_8k_summary.json`
- `runs/c15g/trace_8k/on_trace.{arm.json,c15c.jsonl,c15e.jsonl,server.log,vm.jsonl,power.jsonl}`
- `runs/c15g/static_128k/{off_128k,on_128k}.arm.json` + `static_128k_summary.json`
- `runs/c15g/elastic_refill/{elastic_off,elastic_on}.elastic.json`
- `runs/c15g/evict_32g/evict_32g.arm.json`, `runs/c15g/inject_fail/inject_fail.arm.json`
- `runs/c15g/edge_checks/{dio0_double_cache_guard.server.log,pressure_shed.arm.json,np2_cpushare_summary.json}`
- `runs/c15g/kl_audit/kl_audit_summary.json`, `runs/c15g/kl_audit_ar/kl_audit_summary.json`
- `runs/c15g/page_cache_ctrl/ubc_ctrl.{arm.json,vm.jsonl,server.log,power.jsonl}`
- `runs/c15g/c15g_miss_source_handoff.json` - published miss-source & transfer-cost handoff for C15-F and OPT1
