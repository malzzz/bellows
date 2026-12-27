# Measured MacPro7,1 / gfx906 Reference Table

All figures below were measured directly on this host (`MacPro7,1`, Intel Xeon W-3245 16C, 176 GiB 4-channel DDR4, 4x AMD Radeon Pro Vega II Duo `gfx906`, macOS 26.6.2).

## 1. Silicon & Interconnect Ceilings

| Resource | Theoretical | Measured Sustained | Notes |
| --- | --- | --- | --- |
| FP32 MAC (per die) | 14.2 TFLOP/s | 10.91-12.48 TFLOP/s (`MPS_F32`), 9.22 TFLOP/s (`w64_f32` Split-K) | 77% peak achieved in strict FP32 linear GEMMs |
| Packed FP16 MAC (per die) | 28.3 TFLOP/s | 11.2-13.5 TFLOP/s (C7 `BK=64` dequant+LDS+FMA) | `V_PK_FMA_F16` is Metal's top ALU rate |
| Int8 `dp4a` (per die) | 56.7 TOPS | N/A on macOS Metal | ROCm/Linux only; no Metal intrinsic |
| HBM2 bandwidth (per die) | 1,024 GB/s | 880-892 GB/s | Insensitive to sclk down to 999 MHz DPM floor |
| Intra-Duo XGMI/IFL (`0<->1`, `2<->3`) | 32 GB/s/dir | 32.1-32.5 GB/s AllReduce busbw | Symmetric across both hives; zero PCIe |
| Cross-Duo PCIe Gen3 x16 | ~12 GB/s/dir | 5.48 GB/s AllReduce alg/bus (~11 GB/s bidir) | Use `2x2` hierarchical AR or `2x TP2` |
| Host DDR4 DRAM (4 of 6 ch) | ~51 GB/s | 47.7 GB/s (44.9-48.5 GB/s STREAM 96 GiB) | `Ch C/F` empty; stay in 256-bit AVX2/VNNI (`0 zmm`) |
| Chassis DC power rail (`PDTR`/`PSTR`) | 1228 W SMC clamp | Hard stop `< 1120 W`, temps `< 82 C`, free VRAM `>= 2.25 GiB` | Exceeding 1228 W sustained latches 1000 MHz clamp until cold power cycle |

## 2. Verified Device Identity (MacPro7,1 Live Map)

| Role | `IORegistryEntryID` | PCI ID | XGMI Hive ID | Stack Selector |
| --- | --- | --- | --- | --- |
| Headless compute (Duo A) | `0x0000000100000c47` | `0x100000716` | `4647982285908506405` | `bellows-llama` (`MTLCopyAllDevices`): `MTL0`; `bellows-train`: `DiscreteGpu(0)` |
| Display WindowServer (Duo A) | `0x0000000100000c3e` | `0x10000071a` | `4647982285908506405` | `bellows-llama` (`MTLCopyAllDevices`): `MTL1` (or logical `MTL0` when unpinned via `MTLCreateSystemDefaultDevice`); avoid for single-die benchmarks |
| Headless compute (Duo B) | `0x0000000100000c46` | `0x10000066a` | `9354473006829883129` | `bellows-llama`: `MTL2` (TP2 bridged pair `2,3`) |
| Headless compute (Duo B) | `0x0000000100000c41` | `0x100000666` | `9354473006829883129` | `bellows-llama`: `MTL3` (`GGML_METAL_DEVICE_INDEX=3`) |

Always re-verify with `tools/bellows-gpu-run map` after reboot or display changes.

## 3. Inference Anchors (`bellows-llama`)

| Kernel / Track | Verified Target | Measured Speedup / Throughput | Key Constraint / Bottleneck |
| --- | --- | --- | --- |
| C7 (`BK=64` dense + MoE) | 29 F32 + 16 F16 wave64 types | 11.2-13.5 TF/s dense; `+5.4%..+55.2%` `pp512` across 18 models (`GLM-5.3 503.8`, `NemoChonk TP4 1,289.7`, `Qwen4 pp2048 1,830.1 t/s`) | `TM16 XOR th_max=768`, `TM32 PAD th_max=512`, `TM64` spilled (`th_max=256`); `0.00 MiB` VRAM delta |
| C12 (Indirect + Hybrid MoE) | Zipfian MoE (`128E..512E`) | `+15.5%..+50.4%` (`Ink2S`), `+7.1%..+22.6%` (`MiMo`), `+6.7%` `Qwen4` MTP3 | `T0_bmap` beats `FM4` `4.5x-6.0x` on `occ=1` `IQ1_S`/`IQ2_XXS`; `<= 40 KiB` scratch |
| P0-B + P2 (Host encode + 0-zmm VNNI) | Hybrid CPU+GPU & TP4 | `Qwen4` TP4 `pp +24.5%`, `GLM-5.4` Arm 2 `tg +7.4%` (`4.92 t/s`), Arm 1 wall `+11.2%` | `0 zmm` emitted; 4-ch DDR4 `47.7 GB/s` limits `tok=1` CPU MoE |
| P1-1 (`ADD+RMS_NORM+MUL`, `n_peers=0`) | Pre-norm 1-die & layer split | `Qwen3-VL-2B tg64 +4.84%`, `Qwen3.8-27B +1.36%`, `-10 MiB` compute VRAM | Register-buffered `<= 2 x float4` (`D <= 8192`), `th_max=1024` |
| P1-2 (`pl_v4` `add_inplace_into`) | 64 MiB F32 AllReduce | `9.57x` TP2 bridged (`19.56 GB/s`), `4.00x-4.82x` TP4 Hier | Requires `n % 4 == 0` and 16B offset alignment |
| `NemoChonk-Nano-95B` open target (KDA-2 measured) | Sparse `FLASH_ATTN_EXT` @ 64K (8 MQA+indexer layers) | `pp512@64K` TP4 (`vis_kv=65,536`): `782.8 ms` total; `+360 ms` depth delta (`d=64K - d=0`) = `FLASH_ATTN_EXT` `297.3 ms` (`83.6%`), `LIGHTNING_INDEXER` `46.2 ms` (`13.0%`), `TOP_K` `10.6 ms` (`3.0%`), `TOP_K_MASK` `1.65 ms` (`0.5%`) | `TOSH_FA_AMD_SPARSE_MAX_NQ=15` forces dense `pf_amd_dk256_kf16_vf16_w64_lg16` (`BQ=32, BK=64`) over `78.5-86.3%` active tiles at `pp512` (vs `9.4 ms` compacted `K=2048` lower bound) |

## 4. Training Anchors (`bellows-train`, Single Die `0x0000000100000c47`)

| Shape (`L=4, T=128`) | Stock WGSL (`fus+auto`) | Option A `mps` | Option A `mps-splitk` | Notes |
| --- | ---: | ---: | ---: | --- |
| `B=64, D=512` (`650.7 GF`) | `363.30 ms` (`1.79 TF/s`) | **`121.1-130.2 ms`** (`2.79x-3.00x`, `5.00-5.37 TF/s`) | `130.29 ms` (`2.79x`) | Linear GEMMs `334.8 -> 57.3 ms`; `~64-73 ms` non-linear WGSL + 50 CB flushes remain |
| `B=32, D=512` (`325.3 GF`) | `209.60 ms` (`1.55 TF/s`) | **`68.63 ms`** (`3.05x`, `-67.5 MiB` VRAM) | - | Zero fallbacks |
| `B=64, D=128` (`46.7 GF`) | `49.73 ms` (`0.94 TF/s`) | `45.94 ms` (`1.08x`) | **`39.73 ms`** (`1.25x`) | All 25 `dW` GEMMs hit `w64_f32` Split-K (`2.5x` faster than MPS) |
| `B=8, D=128` (`5.8 GF`) | **`19.44 ms`** | `33.37 ms` (`0.58x`) | `32.98 ms` (`0.59x`) | 50 `wgpu->Metal` CB flushes add `~13.5 ms` fixed floor -> keep `stock` here |
| Patched `cubecl-metal` (`B=64, D=512`) | `363.64 ms` | `453.91 ms` (`0.80x` e2e) | - | 4D attn `+70 ms` + `plane_size=64` bwd reduce `+122 ms` (Option B prerequisites) |

## 5. Rejected Dead Ends Summary

| Candidate | Measured Result | Root Cause |
| --- | --- | --- |
| F16-staged GEMM in FP32 Burn training | `70.6-206.1 ms/step` vs `57.3 ms` strict FP32; FD error `1.45%-2.25%` | Strictly slower AND fails numerical gradient checks |
| `MoE TM64` (128T) in C7 | `-28%..-33%` vs `TM32` | VGPR spill dropped `th_max` to `256` |
| CPU unfused MoE `MUL + 7x ADD` (P0-B.6) | `-8.55 ms/tok` (Arm 2), `-37 ms/step` (Arm 1) | Added `312-824` 16-thread `ggml_barrier` syncs/step |
| GDN `l2q`/`l2k` cap `> 8` | Hurts `T=9..63` | Redundant L2 norm across `32x-128x` TGs/head inside `t` loop |
| Shader peer collective at `pp16..32` | `-15%..-33%` vs One-Shot F16 | `~600 us/16 KiB` peer launch/sync floor |
| KDA chunk-64 WY / 2-kernel GDN `A7` | `1.19x-2.73x` / `1.06x-2.06x` slower | No WMMA on gfx906; extra work vs 3-kernel chunk-64 |
| Unfused MoE `gate_up + act` (unrepacked) | `-0.3%..-2.7%` | 4096 B L1/HBM2 row-buffer aliasing on gfx906 |
| Cold PLE `O_DIRECT` / `FP8` KV / snapshot ring | Slower or 4x RAM | Queue-depth parallelism beats `O_DIRECT`; `FP8` KV halves decode |
