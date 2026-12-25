# L2 mixed requests on MacPro7,1

## Decision

Live AR on both models showed the same failure mode. With stock order the late requests
had slots. They waited behind an older prompt in the batch builder.
A smaller shared budget limited each pause, while stock order kept
newcomers waiting. The full 131072-token traces completed on two
isolated pairs and on one co-located pair. Sustained TP4 was blocked
by thermal qualification. Keep serving defaults unchanged.

| Model and length | Existing decoder, 0.5 s objective | Late requests | Cost and next decision |
| --- | --- | --- | --- |
| Nemo 131072 | Isolation 0.347 s passed, single pair 1.886 s failed | Isolation 0.361 s versus 324.763 s on one pair | Long 305.31 versus 330.26 s. Isolation used another pair and peaked at 916 W. One observation per layout. |
| Nemo 4096 | TP4 stock 128, priority 128 and priority 256 passed in all three blocks | Priority 256 gave 0.557 s versus 9.212 s stock 128 and 0.356 s isolated | Priority 256 long 10.14 s versus 8.05 s stock 512 and 6.62 s isolated. Recheck priority 256 at depth after cooling qualification. |
| Qwen 131072 | Isolation 0.505 s just missed, short-only 0.506 s, single pair 5.457 s | Isolation 0.521/0.496 s versus 900.555/899.555 s on one pair | Long 886.08 versus 907.61 s. Single observations. Isolation reached 1114 W. Avoid routine paired use without more rail and thermal margin. |
| Qwen 2048 abbreviated | Both TP4 share 64 probes passed. Priority 128 missed in all three blocks | Priority 128 helped both, priority 64 only helped the 64-row job | No observed joint win. At 64 test one additional bounded turn for a partially served short job after the oldest prompt advances. |

These are worst intervals per run. Repeated arms report medians
of those maxima. No stable p95 estimate follows from these counts. There is no TTFT
service target. The recommendations are for experiments only. Require
more thermal headroom, repeatable cold starts, the same rail guard,
an uninterrupted full-depth long qualification for each proposed
placement and matched controls before repeating full comparisons.
Exercise both orientations only if each can first run its assigned work
alone. Acquire clock evidence if available and check the numerical
differences on meaningful prompts before interpreting a quality trade.
No routing, automatic switching or deployment decision follows.

## Protocol and predictions

L2 leaves the [L1](L1_placement_replay.md) replay, optimizer, coefficients,
fixtures, production scheduler defaults, GPU kernels and training tree intact.
The workspace is `../bellows-l2`, branch `feat/bellows-lab-l2`, based on
`df4952ac70c2f53e39402f1a7725a9a3c23ec064`. Remote main was
`2eadb5a5bc17407cf0a79d5dfd94d1bee02849bf` without the lab. No merge.
Neither original checkout had a local override. The live changes are
uncommitted. See runs/l2/source.sha256 for file identities of the
final diff including new files, and environment.txt for the host. Trials ran December 24-25, 2026 local time. The harness, tests and fixed-placement example live in
`crates/bellows-lab`. Engine changes are confined to server-lab.h,
server-context.cpp, server-queue.cpp and a registry ID print in
ggml-metal-device.m.

The ten CPU replays and 40 inspect JSONs were frozen before probing the
devices. Fixed-placement predictions were also frozen before requests,
including 65536 and 4096 controls. The SHA-256 of arms.jsonl is
`aa7ec2f4cab315abc96a091051ba82fb23e7bbfedf5c9de415dcb16de81a86f2`.
The modeled pair assignment is jobs 1/3(/4) on mask 3 and job 2 on mask c,
or its mirror. D uses mask 3 for all jobs. The following are modeled seconds
on the original inputs. F and G cover every interactive job. Job 1 gap is
full stream. Long time is measured from its own arrival.

| Model | Arm | Job 1 gap | Late 3 | Late 4 | Long | F | G |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen | A | 1.766 | 384.140 | 383.380 | 391.053 | 384.140 | 1.766 |
| Qwen | B | 0.353 | 384.388 | 383.627 | 391.300 | 384.388 | 0.353 |
| Qwen | C | 0.419 | 0.444 | 0.354 | 637.780 | 0.444 | 0.419 |
| Qwen | D | 2.976 | 641.484 | 640.831 | 649.015 | 641.484 | 2.976 |
| Qwen | E | 1.760 | 0.489 | 0.916 | 393.036 | 0.916 | 1.760 |
| Qwen | F | 0.370 | 0.577 | 0.463 | 393.284 | 0.577 | 0.370 |
| Nemo | A | 0.915 | 205.310 | - | 210.766 | 205.310 | 0.915 |
| Nemo | B | 0.181 | 205.475 | - | 210.931 | 205.475 | 0.181 |
| Nemo | C | 0.189 | 0.193 | - | 326.133 | 0.193 | 0.189 |
| Nemo | D | 1.477 | 326.406 | - | 331.770 | 326.406 | 1.477 |
| Nemo | E | 0.926 | 0.595 | - | 212.297 | 0.595 | 0.932 |
| Nemo | F | 0.192 | 0.226 | - | 212.522 | 0.226 | 0.192 |

The other review point, Qwen TP4 interactive first at 64, reproduced
F/G 0.371085/0.210608. Replay uses pp512 anchors even for small shares,
one prompt quantum followed by a decode round, independent workers and
unbounded interactive priority at boundaries. E/F approximate that last
assumption with bounded priority. No refitting, no physical grid sweep and
no live dual trace. Reduced Qwen outputs, priority 256, stock 64 and
priority 64 each have separate predictions computed before their first
corresponding live run, in smoke, mid, fine and partial.jsonl. These
follow-ups were selected from earlier evidence and are exploratory.

## Hardware and safety

macOS 26.6.2 (25G83), x86_64, Apple clang 21.0.0, CMake 4.4.2, Rust
1.100.1, Cargo 1.100.1, Python 3.13.2. Repeated MTLCopyAllDevices
enumeration, main display registry, the accelerator under each GFX0 PCI
node and little-endian XGMI_HiveID agree. Every hive has size two.
Metal reported 34342961152 bytes per working set. Use actual free
bytes for the reserve.

| Metal | Accelerator ID | PCI ID | Peer group and hive | Idle in use GiB |
| --- | --- | --- | ---: | ---: |
| 0 | 0x100000c47 | 0x100000716 | 4647982285908506405 | 0.183 |
| 1 (display) | 0x100000c3e | 0x10000071a | 4647982285908506405 | 0.674 |
| 2 | 0x100000c46 | 0x10000066a | 9354473006829883129 | 0.078 |
| 3 | 0x100000c41 | 0x100000666 | 9354473006829883129 | 0.078 |

Metal registration counts comma-separated logical slots. Initialization
indexes the physical device list and can silently fall back to the default.
The launcher uses a fresh environment, DEVICES=4 or DEVICE_LIST=0,1 or
2,3 with the GGML_METAL_ prefix. The separate Qwen loads pair2 then
pair0 added 8.88 GiB on each selected die and zero on the other pair to
three decimals. Both returned to baseline. C starts the interactive pair
first, checks both registry IDs and VRAM, starts the other worker and
rechecks all four before HTTP traffic. No other GPU workload was run
alongside either worker. The monitor uses read-only IOKit during service.

PDTR/PSTR, PG0R/PG2R, TG0D/1D/3D and F0Ac/1Ac/2Ac were live. TG2D
was unavailable. A read-only check during n131072-long found TG4D
and TG2P/3P/4P/6P. They are logged from about 41k prompt rows in that
preflight and required by the guard in subsequent runs. No thermal key
to GPU index join is assumed. The original channels remained required. IORegistry core clocks read zero and public accelerator
IOReport legends contained no sclk channel. No direct MHz or proof of
clock stability. Stop on a single rail reading >=1120 W, temperature
>=82 C, less than 2.25 GiB free, missing required sensors or sampling
gap >=2 s. These are conservative experimental stops. The chassis danger
threshold is sustained 1228 W DC. Sampled minima do not guarantee
sub-sample peaks. Wait for worker exit, within 0.35 GiB of idle usage
and below 500 W before another cell. No fan writes, power management
changes or reboots.

## Server mechanism and workload

One static Release build with embedded shaders, native CPU, Apple BLAS,
Accelerate and dynamic MoE compiled in. SHA-256 of llama-server
`aa92604b82686f7c0cfd2c900be4c49d0cecde5edc07623ca5df13a70954389b`.
The initial shared build failed to link tosh_dmoe symbols. Static linking
worked without an engine build-system change. The server uses standard
full offload, tensor split with equal weights, -ngl 99, -fa 1, F16 K/V,
-ctxcp 0, -b 1024, -ub 512, -cb, -kvu, --fit off, 6 CPU and 8 HTTP
threads, no speculation, projector, prompt cache, prefix copy, cache
reuse or context shift. Qwen logged rejection of the optional fused
attention over K/V rows path. Sampled scheduler splits were CPU input
GET_ROWS followed by Meta. TOSH_MOE_PROFILE samples only initial splits.
TOSH_MGPU_TRACE reports collective activity including warmup. The TP4
gate is 327680 elements, TP2 is 32 rows. Small exchanges can use host
staging even on a bridged pair. Qwen uses the automatic one-shot precision
gate at four rows and Nemo the model F32 policy.

| Profile | Local file or shards | SHA-256 |
| --- | --- | --- |
| Q | Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf | ba36dc3c2b2ff5e0aa5d71092a8894546996a6a119ae391803dda07cdc08516d |
| N | NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf | acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d |
| N | Same stem, 00002-of-00002.gguf | c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4 |

GGUF v3 tokenizer metadata hashes in file order are
`b431e4daf52362a03dca5a2449727d846a9249771541ae9ac5651eeec05d5dcc`
(gpt2/qwen35) and
`eca9e8ca73df998dbbc6b31a360e17856dee7e80e0ec16d957560d0d4e9bf48c`
(gpt2/tekken-num3). No MTP sidecar. Training limits are 262144 and
1048576. Unified KV exposes the pool per sequence, further capped by
the smaller of training context and optional per-slot limit (unset).
The simultaneous 256-rounded L1 reservations are 133632 for Qwen and
133120 for Nemo. The long request alone needs 131328 or 131584.
TP4 gets 262144 with 4 or 3 slots. C gets 8192 with 3 or 2 interactive
slots and a dedicated single slot with 262144 Q or 147456 N. D uses
the latter pool with all slots. The asymmetric N pool limits display
pressure. These are capacity checks. The server allocates on demand
within the pool. Trace positions count logical rows, while IORegistry
includes model, recurrent state, scratch and other residents.

The seed is 20261224. Each job uses its own first word and seeded word
sequence, tokenized locally without special parsing or BOS. The client
slices to the exact count, checks distinct first IDs, hashes the arrays
and prebuilds native payloads. A disjoint 512/8 warm request precedes
the measured jobs, except the shortened Q interactive warmup in C. Independent localhost connections submit at 0/1/2/3 s
for Q and 0/1/2 s for N, as in cases.csv. Only the long input changes
in the 4096 smoke trace. Actual outputs remain 256/64/192/128 and
256/128/256. All interactive caps are 512, long caps 256 and 512.
Greedy temperature zero, top-k 1, ignore EOS, limit termination.
HTTP and client timeouts are 3600 s, more than 5x the largest modeled
completion and ample for the smoke runs. The completed full long controls took
306 and 877 s, leaving 11.8x and 4.1x headroom. There is no qualified
full TP4 timeout estimate.

TOSH_PREFILL_SHARE is read once per process. Unset uses n_ubatch and
zero disables sharing. Each arm starts fresh. Sampled decode rows go
first. With at least two processing slots, pending splittable prompts
normally fill one common budget up to min(batch, decode rows + share)
in task ID order. Decisions and unsplittable prompts use the full batch.
A non-continuous batch, waiting child, incompatible LoRA, task or
embedding, checkpoint boundary or lack of space can prevent a fill.
LRU slot selection can defer before this logic. C's long worker is alone
and can use 1024 logical rows even at share 512.

The opt-in TOSH_LAB_PRIORITY=1 experiment rotates the earliest newly
started text prompt of at most 128 tokens ahead of an older pending
prompt. The next turn stays in ordinary order. Ties remain stable,
no pointer survives a boundary and the normal compatibility and fill
checks still run. This is limited to compatible splittable, uncached
completion cohorts with continuous batching, no dependencies, speculation,
multimodal context or checkpoints. No future arrivals or output counts
are used. A/B are stock TP4 at 512/128, C is two isolated pairs at 512,
D is one pair at 512, E/F are priority TP4 at 512/128.

## Endpoints

Host steady-clock nanoseconds are checked against Python monotonic time
using five bracketed health calls before and after each traced worker.
The native handler records arrival after HTTP body receipt, before JSON
parsing. TTFT runs from that point to the first accepted AR token appended
by process_token. The split is arrival to admission (including parser,
queue and slot selection), admission to first batch service, and first
service to first commit. A negative selection identifies no free slot.
A final prefill batch synchronizes for logits. Intermediate end records
are host returns. Client TTFT runs from send to first real token chunk.
The progress placeholder [0] is excluded. No gap is synthesized from SSE.

The primary active gap counts whole consecutive commit intervals with
positive overlap with long prefill, even if only one endpoint lies inside.
F and G maximize server TTFT and full-stream gap over interactive jobs.
T runs from scheduled trace zero through the final commit. Goodput is
all committed outputs divided by T, and score is T + 4(F + G).
Long time uses actual server arrival through its final commit.
Worker rates use first local arrival through last local commit.
No TTFT threshold was specified. The illustrative active gap bound is
0.5 s. Blocks are the units of comparison.

## Nemo results with 4096 long input tokens

The active and late requests are unchanged. The long job still generates
128 tokens. Each TP4 row below is the median of three runs. A/B and E/F
used seed 20261224, rotating a randomized order across blocks. The actual
stock orders after exclusions were BA, BA, AB. Priority ran later in FE,
EF, EF order. Pair by block number, with potential period effects across
stages. P256 was a separate threshold follow-up after seeing the cost of F
and the missed gap in E. Its three runs are sequential, outside that
randomization. No 64-share Nemo hardware sweep.

| Arm | Active during prefill | Full active | Late TTFT | To admit | Pending prompt | Service to token | Client full gap | Client TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0.556 | 0.556 | 3.574 | 0.028 | 3.173 | 0.374 | 0.558 | 3.575 |
| B | 0.354 | 0.376 | 9.212 | 0.198 | 8.646 | 0.374 | 0.375 | 9.215 |
| E | 0.728 | 0.728 | 0.754 | 0.027 | 0.0003 | 0.727 | 0.728 | 0.754 |
| F | 0.356 | 0.356 | 0.528 | 0.192 | 0.0002 | 0.343 | 0.356 | 0.528 |
| P256 | 0.424 | 0.424 | 0.557 | 0.136 | 0.0002 | 0.419 | 0.424 | 0.557 |

No negative slot selection or deferral occurred. Time before admission
includes waiting for the server to return to its scheduling loop. The
components are separate medians. The observed backlog was after admission.
Short-only share 512 measured gap/TTFT 0.333/0.347 s (n4on), share 128
0.339/0.345 (n4shortB). Relative to the corresponding controls, full gaps
rose 0.223/0.036/0.395/0.017 s for A/B/E/F and late TTFT rose
3.227/8.867/0.407/0.183 s. P256 has a 0.210 s TTFT excess against n4on.
The paired TP2 short-only control ncs gave 0.348/0.350 s.

| Arm | F | G | T | Score | Goodput | Worker out/s | Long s | Slowdown | Long prompt t/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 3.574 | 0.556 | 11.916 | 28.421 | 53.71 | 53.76 | 8.053 | +35% | 978 |
| B | 9.212 | 0.376 | 17.461 | 55.800 | 36.65 | 36.68 | 13.702 | +130% | 416 |
| E | 0.754 | 0.728 | 11.972 | 17.890 | 53.46 | 53.50 | 8.240 | +38% | 866 |
| F | 0.528 | 0.356 | 17.090 | 20.738 | 37.45 | 37.47 | 13.860 | +133% | 396 |
| P256 | 0.557 | 0.424 | 13.695 | 17.616 | 46.73 | 46.76 | 10.139 | +70% | 616 |

The long-only TP4 reference n4long completed in 5.958 s at 1147 prompt
tokens/s with four batches of 1024. Mixed rates include time given to other
jobs. A used 8 x 512, B and F used 32 x 128. E spent one batch on 128
late rows plus 384 long rows, leaving a 128-row tail. P256 used two
128-row fragments and 15 x 256. B finishes prefill ahead of the worst
full-stream gap. The short prompt itself can stall decode. F spends a
full turn on the newcomer. P256 usually saves about 3.7 s of long latency
against F with less gap margin. E missed the gap objective every time
despite beating F on score. P256 and E scores are close. Do not select
on score alone.

Signed effects below are left minus right, in block order. Each triple
is three separate runs. No stable tail estimates follow from these data.

| Contrast | Active gap s | Late TTFT s | Long time s | Goodput out/s |
| --- | --- | --- | --- | --- |
| B-A | -0.205, -0.206, -0.195 | +5.617, +5.646, +5.711 | +5.612, +5.649, +5.708 | -16.91, -17.06, -17.22 |
| E-A | +0.166, +0.168, +0.184 | -2.842, -2.812, -2.817 | +0.180, +0.224, +0.168 | -0.16, -0.46, -0.08 |
| F-B | +0.005, +0.055, -0.003 | -8.654, -8.732, -8.757 | +0.187, +0.957, -0.006 | +0.75, -0.95, +1.21 |
| F-E | -0.366, -0.319, -0.381 | -0.194, -0.274, -0.229 | +5.619, +6.382, +5.535 | -16.01, -17.55, -15.93 |

P256 active gaps were 0.42349, 0.42361 and 0.42504 s, late TTFTs
0.557, 0.541 and 0.575 s and long times 10.139, 10.144 and 10.139 s.
In F the slowest block took 14.659 s for the long job against 13.860
and 13.750 in the others. With missing clocks the reason is unresolved.

### Event evidence

Representative native events relative to the scheduled origin in
n4096-1A and n4096-1F, seconds. The first long batch opens just after
the preceding active commit. The gap spanning its start is included.

| Event | Stock 512 | Priority 128 |
| --- | ---: | ---: |
| Active first commit | 0.281 | 0.285 |
| Long handler entry | 1.009 | 1.007 |
| First long service | 1.023 | 1.017 |
| Late handler entry | 2.007 | 2.009 |
| Late admission | 2.048 | 2.221 |
| First late service | 5.220 | 2.222 |
| First late commit | 5.599 | 2.564 |
| Last long prompt batch ends | 5.217 | 11.368 |
| Last long commit | 9.070 | 14.867 |

Stock active commits 38 through 42 were at 1.005, 1.022, 1.530,
2.047 and 2.588. In n4096-1B, commits 38 through 43 were at
1.014, 1.316, 1.619, 1.910, 2.204 and 2.495. In n4096-1E task 52
got 128 rows before older task 49 at long position 1024. Total prompt
budget stayed 512. The smaller share by itself never reordered the queue.

### Model error and numerical checks

| TP4 arm | Modeled F/G | Observed minus modeled F/G | T residual s |
| --- | --- | --- | ---: |
| A | 3.155 / 0.533 | +0.419 / +0.023 | -1.417 |
| B | 3.632 / 0.157 | +5.581 / +0.219 | +3.911 |
| E | 0.595 / 0.542 | +0.159 / +0.186 | -1.319 |
| F | 0.226 / 0.166 | +0.302 / +0.190 | +3.739 |
| P256 | 0.148 / 0.292 | +0.409 / +0.131 | +0.383 |

The modeled F ordering P256, F, E, A, B swapped the first two in the
observations. G also swapped B and F. L1 predicted a slight improvement
in T at 256 relative to 512 priority, while the hardware took 1.72 s
longer at 256. The matched A/B contrast shows the rate penalty missing
from L1. B and F give direct evidence of an order effect at fixed budget.
P256 shares a batch with long rows where L1 can finish the late prompt
alone. Admission explains only part of the residual. No isolated cause
is established for the other batch-shape or clock effects.

All 512 interactive IDs matched the short controls in every TP4 block.
All B, F and P256 outputs matched each other on all 640 IDs. The long
stream first differed from n4long at output 6 in these arms and A1/A3.
A2 and E3 matched n4long. E1/E2 first differed at output 1 (6196 vs
87193). In matched E-A comparisons the first differences were 1, 1, 6.
A itself varied between repeats. This is a timing comparison, with no
claim of numerical equivalence across batch shapes. The synthetic word
lists produced highly repetitive greedy outputs. Neither identical
short IDs nor equal lengths validate general model quality.

### Simultaneous isolation

n4096-2C ran two live bridged TP2 servers together. PID 80341 used
2,3 for active and late. PID 80441 used 0,1 for the long request.
This direction puts display pressure on the long worker. The other
direction failed the thermal guard. There is one observation in block 2.

| Arm | Active | Late admit + pending + service | Late TTFT | Long | T | F/G | Score | Goodput |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| C | 0.347 | 0.0101 + 0.0002 + 0.346 | 0.356 | 6.622 | 7.713 | 0.356/0.347 | 10.525 | 82.98 |

The same orientation short-only n4cshort gave gap/TTFT 0.357/0.368 s.
The 4096 mixed changes were -0.010/-0.012 s. The corresponding long
control n4clong gave 6.303 s and 1031 prompt tokens/s, a mixed penalty
of 0.319 s (+5.1%). Its 128 IDs matched C mixed. The client saw 0.347/0.357 s full gap/TTFT. Short and long workers
delivered 66.43 and 19.33 outputs/s over their own lifetimes.
The long worker ran four 1024-row batches at 975 prompt tokens/s.
Collective peer shares including warmup were 26.9% short and 89.3% long.
C beat block 2 A by 0.213 s of gap, 3.210 s of TTFT and 1.431 s
of long elapsed time. Against B the savings were 0.007, 8.856 and
7.080 s. Against F they were 0.062, 0.124 and 8.037 s. The model
predicted F/G 0.193/0.189 and T 8.79 for C. The observed residuals
were +0.163/+0.158 and -1.08 s. This isolated worker did better on
long elapsed than mixed TP4 at this length. Placement changes width,
contention, memory and logical batch size together. One orientation
cannot establish the effect of isolation alone.

The single-pair n4096-1D on 0,1 used eight 512-row batches at 818
prompt tokens/s, leaving 2,3 idle. Active and full gap were both
0.685 s, late TTFT 4.412 (0.279 + 3.740 + 0.392), long time 8.943,
T 12.778, score 33.165 and goodput 50.08 (50.12 local). The client
saw 0.685/4.412. F/G/T errors versus L1 were -0.369/-0.060/-1.941 s.
It matched all 640 C output IDs. The long ID stream on both first
differed from n4long at token 6. The 2,3 D attempt was quarantined.

## Measurement checks

One paired Nemo short-only control with server events disabled then
enabled (n4off, n4on) took 7.6893 then 7.6821 s through client EOF
(-0.094%). Client late TTFT moved from 0.344 to 0.347 s. Both retain
backend diagnostics. This checks gross tracing cost only. The off arm
has no server-token timing and never enters server statistics.

The separate verbose TP4 loads diagnostic-burst and diagnostic-nemo
offloaded 66/66 and 41/41 layers. Reserved prompt/decode graphs have
4058/3866 nodes for Q and 5069/5169 for N, each with two splits.
Model, KV, recurrent and compute buffers in MiB per die were
4033.93, 4096, 149.62, 1206.06 for Q and
12768.21, 2048+512, 40.64, 9947.17 for N. Graph reservations and
live physical residency differ. No observed generic butterfly decline
or unexpected sampled mid-graph CPU operation. The initial split
sample cannot rule out every subsequent fallback.

## Original Nemo trace

Isolation completed the full 131072 input, 128 output job with both
interactive streams intact. n131072-2C ran workers 85140 on 2,3 and
85239 on 0,1, in that order. n131072-long kept the same two workers'
placements warm and submitted only the long job. Both original-length TP4
preflights stopped. There is no full TP4 versus C treatment estimate.

| Observation | Active/full gap | Late TTFT | Long elapsed | T | F/G | Score | Aggregate out/s | Short / long out/s |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| C long-only | - | - | 305.966 | 306.976 | - | - | 0.417 | - / 0.418 |
| C mixed | 0.347 | 0.361 | 305.305 | 306.316 | 0.361/0.347 | 309.148 | 2.089 | 66.64 / 0.419 |
| C modeled mixed | 0.189 | 0.193 | 326.133 | 327.133 | 0.193/0.189 | 328.660 | 1.956 | - |

Active commits 40/41 at 1.0365/1.0535 bracketed long service start
1.0392. The late request arrived at 2.0068, took 0.0142 to admit,
0.0002 to start service and 0.3462 to commit. The worst gap was
active commits 98/99 at 2.0207 and 2.3680, with the late token at
2.3674. Client full gap/late TTFT were 0.3473/0.3609. Relative to n4cshort,
which has the same two interactive requests, the gap and late TTFT
changed by -0.009/-0.007 s. Both interactive jobs finished by 7.6902. The long last batch ended at 303.2365 and
the last commit came at 306.3164. The 131199 maximum logical positions
for the long job exclude its last sampled token. There was no slot queue or input reuse. Peer share was 26.9% short and 99.6% long.

Long time changed by -0.661 s (-0.22%) against long-only. All 128
long output IDs matched. The 128 batches of 1024 averaged 433.73
prompt tokens/s versus 432.77 alone. Rates over successive 32768-token
quarters were 802, 508, 375 and 300 versus 800, 508, 375 and 298.
The decline repeats with depth. Missing clocks preclude assigning a
cause to the full decline. The mixed run peaked at 916 W and 73 C.
L1 underpredicted F/G by 0.168/0.158 s and overpredicted T by
20.817 s. Neither the 4096 prompt rate nor the modeled 512 quantum
describes this long worker at depth.

### Original single-pair contrast

n131072-1D on 0,1 co-located all three requests. It used 256 batches
of 512 at 403.0 prompt tokens/s. Active and full gap were 1.8862 s.
The late job arrived at 2.010, was admitted at 2.160 and got its first
prompt rows at 326.287, after the entire long prompt. TTFT was 324.763 s
(0.1497 admission including 0.0001 parse, 324.1275 pending and 0.4858
from first service). Client gap and TTFT were 1.8861 and 324.7633.
Even after the active stream finished at 253.030 the late request kept
sharing enabled. Long elapsed was 330.265 s, T 334.709, F/G
324.763/1.886, score 1641.306 and aggregate and worker goodput 1.912.
L1 F/G/T residuals were -1.643/+0.409/-0.440 s. The active gap exceeded 0.5 s.

The D short control ndshort measured 0.349 s active gap and 0.363 s late
TTFT, increases of 1.538 and 324.400 s in mixed D. Its long time was
7.9% above the C long-only reference, with different slot and worker
counts. The active stream in D had its worst gap at tokens 240/241,
225.500 to 227.387 s. D prompt rates by quarter were 696/461/347/291.

C versus D kept 0,1 on long work. C reduced the gap by 1.539 s, late
TTFT by 324.402 s and long elapsed by 24.960 s, adding 0.177 outputs/s.
D used only two GPUs and peaked at 635 W. These are single observations
from different blocks. C added a pair, moved interactive service off the
display pair, and doubled the effective long batch size. D on the exact
interactive pair of C was blocked by the 4096 thermal stop. Both short
streams matched C on every ID. Long D diverged at token 2 (6196 versus
102520). No claim of equal greedy behavior across these conditions.

## Qwen smoke trace

The 4096 burst with original output lengths stopped on both TP4 budgets.
Use 2048 long input tokens and 64/8/16/16 outputs here. All original
arrivals, prompt lengths of jobs 1/3/4 and reservation caps stay fixed.
This separate fixture tests overlap, batching and startup. It cannot
measure the hundreds of seconds predicted on the original input.
The full-output short-only reference qs at share 512 already had a
0.972 s worst active gap and late TTFTs 0.979/0.526 s. The abbreviated
short-only control b2short at 128 measured 0.426 and 0.446/0.341 s.
Fewer decode rows remain active by job 4. Avoid pooling these controls.

For the threshold follow-up, S64 uses stock order and P64 uses the
same one-turn priority as F. In b2048-p64 task 39 received 64 rows
at 2.389 s and its remaining 32 at 16.409 s. The older long task got
the intervening ordinary turn at 2.841 s and the 64-token task 42
got all its rows at 3.304 s. The first short's pending time was under
0.1 ms, yet its service-to-commit time was 14.314 s. Early first
service can conceal a nearly full-prompt wait between fragments.
The late jobs' TTFTs moved by +0.519/-12.724 s from S64. L1 predicted
0.371/0.348 s for P64. Its repeated interactive priority does not
model the single bounded promotion.

The successful C cell b2048-2C-w64 used a 64/8 warmup on the interactive
worker only after a 512/8 warmup tripped the guard. The long worker
still warmed with 512/8. Interactive 2,3 and long 0,1 yielded full and
overlap gaps of 0.50349 s. The client gap was 0.5033. The observed
gap exceeds 0.5 s by 3.5 ms. This is too close for a stable conclusion
from one run. Late client TTFTs were 0.521 and 0.466 s. Peer shares
were 39.9% and 97.2% on short and long workers respectively. C used
two 1024-row batches. D used four 512-row batches on 0,1. C versus D
changes interactive pair, GPU count and the long batch size. It cannot
isolate the causal effect of routing.

The following are separate per-column medians across three blocks for
B and F. Other rows are single observations. A1 stopped before completion. A2 and E2 completed later at 49 and
51 C starts after automatic cooling. Treat these as single probes. Only part of the
planned rotation within each stage could run.
Actual B/F order was B1, F1, B2, B3, F2, F3 with intervening controls.

| Arm | Active | Full active | Late 3 | Late 4 | Client full gap | Client 3/4 | Long s | Prompt t/s |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| A | 1.098 | 1.098 | 4.114 | 3.111 | 1.098 | 4.115/3.112 | 5.452 | 470 |
| E | 1.351 | 1.351 | 1.438 | 2.904 | 1.351 | 1.438/2.905 | 5.864 | 375 |
| B | 0.521 | 0.766 | 7.833 | 7.130 | 0.766 | 7.833/7.130 | 9.424 | 254 |
| F | 0.783 | 0.783 | 0.817 | 0.866 | 0.783 | 0.817/0.866 | 9.715 | 220 |
| C | 0.5035 | 0.5035 | 0.521 | 0.466 | 0.503 | 0.521/0.466 | 5.578 | 385 |
| D | 1.417 | 1.417 | 5.605 | 4.608 | 1.417 | 5.606/4.608 | 7.012 | 363 |
| S64 | 0.467 | 0.467 | 14.181 | 13.477 | 0.467 | 14.182/13.478 | 15.723 | 144 |
| P64 | 0.471 | 0.471 | 14.700 | 0.754 | 0.471 | 14.700/0.754 | 16.004 | 133 |

| Arm | Job 3 admit / pending / service | Job 4 admit / pending / service | F/G | T | Score | Out/s | Worker out/s |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| A | 0.105 / 3.268 / 0.741 | 0.203 / 2.170 / 0.738 | 4.114/1.098 | 7.487 | 28.336 | 13.89 | 13.91 |
| E | 0.102 / <0.001 / 1.335 | 0.441 / 1.114 / 1.350 | 2.904/1.351 | 7.861 | 24.882 | 13.23 | 13.25 |
| B | 0.023 / 7.026 / 0.768 | 0.014 / 6.041 / 1.065 | 7.833/0.766 | 11.186 | 45.582 | 9.30 | 9.30 |
| F | 0.036 / <0.001 / 0.784 | 0.343 / <0.001 / 0.519 | 0.866/0.783 | 11.173 | 17.761 | 9.31 | 9.31 |
| C | 0.017 / <0.001 / 0.504 | 0.008 / <0.001 / 0.458 | 0.521/0.5035 | 6.588 | 10.684 | 15.79 | 23.58 / 1.43 |
| D | 0.402 / 4.242 / 0.961 | 0.823 / 2.825 / 0.960 | 5.605/1.417 | 9.296 | 37.384 | 11.19 | 11.20 |
| S64 | 0.374 / 12.888 / 0.919 | 0.247 / 12.473 / 0.757 | 14.181/0.467 | 17.300 | 75.893 | 6.01 | 6.01 |
| P64 | 0.385 / <0.001 / 14.314 | 0.298 / <0.001 / 0.456 | 14.700/0.471 | 17.294 | 77.976 | 6.01 | 6.02 |

In block 2, B minus A reduced the active gap by 0.586 s but added
3.688 s of worst TTFT and 3.928 s of long time. E minus A reduced
late TTFT by 2.677/0.207 s, adding 0.253 s of active gap and 0.412 s
of long time. A used 4 x 512. E mixed 96+416 and 64+448 rows, with
one ordinary long turn between promotions. Its second short waited
through that turn. Against b2long, A and E slowed the long job 29%
and 39%. In this block C added 0.126 s of long time over A and saved
0.594 s of gap and 3.594 s of worst TTFT. The colder starts of A and
E are a period and thermal confound across comparisons.

B used 16 x 128 for the long prompt. In F1 the 96-row newcomer joined
32 long rows, then one ordinary 128-row long turn ran before the next
promotion. B1 started both late prompts only after finishing all long
rows. Its full gap exceeded its primary gap during service of the shorts.
Against b2short, full gaps increased by 0.341/0.357 s for B/F, late 3
by 7.387/0.371 s and late 4 by 6.789/0.525 s. The TP4 long-only
reference b2long took 4.218 s at 515 prompt tokens/s (2 x 1024).
The long slowdown was +123% B, +130% F, +273% S64 and +279% P64.

F minus B in blocks 1/2/3 gave gap +0.257/+0.268/+0.263,
late 3 -7.018/-6.985/-7.003, late 4 -6.287/-6.228/-6.277,
long +0.228/+0.338/+0.268 s and goodput +0.067/-0.016/+0.029
outputs/s. Against C in block 2, B cost an additional 7.281/6.629 s
of TTFT, F cost 0.296/0.400 s. F's active gap and long elapsed were
0.277 and 4.139 s higher than C. All abbreviated mixed output IDs
matched the corresponding short and long TP4 controls.

| Arm | Modeled F/G | Observed minus modeled F/G | T residual |
| --- | --- | --- | ---: |
| A | 4.139/1.225 | -0.025/-0.128 | -0.193 |
| E | 0.916/1.252 | +1.988/+0.100 | +0.184 |
| B | 4.492/0.341 | +3.341/+0.425 | +3.503 |
| F | 0.577/0.367 | +0.289/+0.415 | +3.478 |
| C | 0.444/0.419 | +0.076/+0.085 | -2.563 |
| D | 7.483/2.029 | -1.878/-0.612 | -2.144 |
| S64 | 5.005/0.207 | +9.176/+0.261 | +9.362 |
| P64 | 0.371/0.207 | +14.329/+0.264 | +9.472 |

The b2short64 short control measured 0.460 s gap, TTFT 0.774/0.469.
S64 increased these by 0.007, 13.407 and 13.008 s. P64 increased
them by 0.010, 13.926 and 0.284 s. The 512 short-only qs used full
outputs, so no matched 2048 A/E short-only difference is inferred.
The abbreviated C and D cells lack their own exact short/long controls.

L1 ranked P64 first on F. It came last. C beat B and F on G despite
the opposite modeled ordering. Both the share-dependent cost in B
against S64 and the partial turn in P64 matter. Rates are effective
over interleaved work. No model recalibration was performed.

## Original Qwen trace

Two full mixed cells completed, both with long work on display pair
0,1. b131072-1D used one worker and all four slots. b131072-2C
ran PIDs 3375 (2,3) and 3419 (0,1) simultaneously, three plus one
slots. After automatic cooling, the full short-only qcs-cool started
at 48 C and peaked at 79 C. Full C started at 49 C, peaked at 80 C
and 1114.238 W, within 6 W of the experimental rail stop. Do not
plan on repeating this near-limit observation without more margin.
Both used the shorter interactive warmup. No full TP4 result.

| Arm | Active / full gap | Late 3 | Late 4 | Long s | T | F / G | Score | Goodput | Local out/s |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| C | 0.5051 / 0.5051 | 0.521 | 0.496 | 886.084 | 887.093 | 0.521 / 0.505 | 891.197 | 0.721 | 46.145 / 0.072 |
| D | 5.457 / 5.457 | 900.555 | 899.555 | 907.615 | 913.872 | 900.555 / 5.457 | 4537.922 | 0.700 | 0.700 |

| Arm | Job | Admit | Pending | Service | Client TTFT | Client active gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 3 | 0.0143 | <0.0001 | 0.5066 | 0.5213 | 0.5052 |
| C | 4 | 0.0363 | <0.0001 | 0.4598 | 0.5094 | 0.5052 |
| D | 3 | 0.4370 | 898.9417 | 1.1766 | 900.5556 | 5.4572 |
| D | 4 | 0.8536 | 897.5264 | 1.1754 | 899.5558 | 5.4572 |

C active commits 20/21 at 1.0087/1.0386 bracketed the first long
batch at 1.0370. The worst gap was commits 54/55 at 2.0237/2.5287.
Job 3 entered service at 2.0238, job 4 at 3.0437. Last interactive
commit 12.4866, last long prefill return 883.9588. The short-only
control measured gap 0.5065 and late TTFT 0.5229/0.4952. The mixed
deltas were -0.0014, -0.0020 and +0.0010 s. Both miss 0.5. D active
commits 21/22 at 1.0447/2.4458 straddled long service at 1.0450.
Its largest gap came much later at commits 246/247, 736.2604/741.7178.
Both late jobs finally got rows at 901.3876 after the long batch
ended at 901.3870. There is no indication of slot exhaustion.

The D short-only control qdshort gave a 0.513 s active gap and
0.520/0.497 s late TTFT. Full D added 4.945 s of gap and
900.035/899.059 s of TTFT.

The D long-only reference b131072-long took 876.858 s at 150.0
prompt tokens/s. D mixed took 3.51% longer at 145.6 with 256 x 512.
C used 128 x 1024 at 148.5, 21.531 s faster than D mixed. Its long
elapsed was 1.05% above the D reference, which has three more slots
and no second resident worker. C peer shares were 10.7% short and
99.8% long. Prompt rates over consecutive 32768-token quarters were
283/175/128/101 for C, 272/171/126/100 for D and 283/176/130/103
for D alone. The depth-dependent rate change is visible without
competing jobs. Same caveats on clocks, power, pairing and width as
Nemo. All 640 output IDs matched between C and D and against the
corresponding controls.

L1 correctly ranked C ahead of D on both F and G. F/G/T residuals
were +0.076/+0.086/+248.312 s for C and +259.072/+2.481/+258.562 s
for D. The model missed the gap threshold on C and underestimated
the cost of deep service. The quarter rates argue for separate depth measurements
before testing revised priors on a held-out workload.

## Qualification and exclusions

Both models fit their reservations on the tested placements. None of the
full-trace exclusions was a demonstrated context overflow or a lack of
slots. A pool of 131072 cannot accommodate either long cap by itself.
Peak logical per-slot positions, derived from traced batch positions,
were 319/131135/287/191 in original Q and 383/131199/383 in original
N. The per-job maxima can occur at different times. Physical
KV allocator occupancy was not separately instrumented. Loaded and
peak IORegistry samples below include background display use, scratch
and recurrent allocations. Each vector follows actual Metal order
0,1,2,3. Take maxima of loaded and peak and minima of free across
all attempts for that row, including stopped cells.

| Model and placement | Loaded GiB | Peak GiB | Minimum free GiB |
| --- | --- | --- | --- |
| Q TP4 | 9.47,9.97,9.35,9.35 | 9.49,9.98,9.37,9.35 | 22.32,21.37,22.45,22.45 |
| Q C short 2,3 | 17.33,17.83,8.96,8.96 | 17.34,17.87,8.97,8.97 | 14.48,13.49,22.85,22.83 |
| Q D 0,1 | 17.55,18.05,0.08,0.08 | 17.56,18.07,0.08,0.08 | 14.24,13.27,31.74,31.72 |
| N TP4 | 16.91,17.41,16.79,16.79 | 16.92,17.41,16.81,16.80 | 14.90,13.92,15.02,15.00 |
| N C short 0,1 | 25.34,25.83,27.06,27.06 | 25.35,25.84,27.07,27.07 | 6.48,5.54,4.75,4.73 |
| N C short 2,3 | 27.18,27.69,25.23,25.23 | 27.19,27.70,25.24,25.24 | 4.63,3.65,6.58,6.56 |
| N D 0,1 | 27.29,27.79,0.08,0.08 | 27.30,27.80,0.08,0.08 | 4.52,3.54,31.74,31.72 |
| N D 2,3 | 0.18,0.67,27.17,27.17 | 0.18,0.67,27.18,27.18 | 31.64,30.68,4.64,4.62 |

XGMI membership was verified before launch. Each paired measurement
has two sets of registry records and timestamped overlapping CPU and
GPU activity, with both server processes alive. No sequential rates
were substituted. Only the orientation with interactive 2,3 and long
0,1 completed mixed C. D on 0,1 kept the long placement fixed. Hence
the difference in display role, idle pair, pool sizes, worker count,
warmup and first service opportunity remain confounds. There is no
balanced pair-role estimate.

Across 61 attempted traffic cells, 50 valid traced cells included
34 mixed (20 N, 14 Q), 11 short-only and 5 long-only controls. One
untraced control also completed. Four separate load-only qualifications
are excluded from these counts. The 51 completed cells sent and
completed all 150 measured requests. All 20776 traced output IDs had
wire matches in sequence. No negative slot selection, timeout,
censored cell, silent drop, count mismatch or invalid overlap. No
triggered replacement trace was needed. The widest of the minimum five-call
clock brackets was under 0.462 ms. Maximum absolute send jitter
was 10.062 ms. Maximum observed sample interval was under 0.851 s.
All children exited. The largest per-die residual above idle in a
release check was 0.017 GiB.

Nine guard stops invalidated whole cells, including 23 sent requests
interrupted before completion. One stop during warmup prevented four
sends. A separate failed prelaunch prevented one send. All other
missing comparisons are unmeasured. Hardware clock readings are
unsupported by the available telemetry. Quarantine is distinct from
a model, context or HTTP failure.

| Cell | First stop | Last useful evidence before exclusion |
| --- | --- | --- |
| qsmoke | 82 C | Q A 4096, client observed 1536 prompt rows |
| nl | 82 C | N TP4 long-only, 21504 of 131072 rows at most recent progress, 827 W peak |
| n4096-1C | 83 C | 2,3 long, 1024 rows |
| b4096-1B | 88 C | Q B 4096, 25 long output tokens received |
| n4096-2D | 82 C | 2,3 alone, 2048 rows |
| b2048-1A | 82 C | Q A 2048, one long output token received |
| b2048-2C | 84 C | Q 2,3 interactive, 512 warmup, no measured traffic |
| n131072-clong | exclusivity guard | local CPU replay checker still running, zero server children. Retried after checker exited |
| qcs | 82 C | 2,3 short-only, active received 79 tokens. qcs-cool started 6 C cooler and passed |
| nl-cool | 82 C | N TP4 long-only from 52 C, last client progress 65536, 837 W peak |

Use the last client progress or delivered token count for stops. Buffered
server output may be incomplete after the watchdog kills the children.
No partial measurement enters a latency, rate, parity or rank. The 82 C
stop triggers on a sample. Readback crossed
it between samples, including one 88 C sample. No chassis limit change,
limit bypass, fan adjustment or power cycle was used. Full-output Qwen C
only proceeded after the colder interactive-only check passed. Automatic
fan response during long 0,1 trials coincided with lower idle readings.
Do not assume that cooling will recur.

L1 motivated a 65536 alternative. Here the full reservations fit and the
limiting factor on TP4 was sustained thermals. N hit the stop by that point even from 52 C. Q stopped even at smoke scale. There is no established safe common
64 Ki or longest feasible prompt for all placements. The smaller diagnostic
traces above cannot stand in for an admission-qualified full TP4 comparison.

## Reproduction and verification

Run from the L2 root. The [live guide](../../crates/bellows-lab/live/README.md)
gives the shell prerequisites, sampler, identification, CPU tests,
standalone pair qualification and single-cell commands. The following
are individual steps on a fresh worktree. Review each result, exclusive
access and cooling before the next. Do not automatically retry a stop.
All raw data stay under ignored runs/l2. The commands also show how to reproduce the initial
trials made via the Python API.
Earlier wrappers waited longer for cooling. The driver now accepts that
target directly and checks the extra temperature keys.

```sh
live=crates/bellows-lab/live
sh "$live/freeze.sh"
sh "$live/build.sh"
cmake --build runs/l2/build -j 8 --target test-server-component
runs/l2/build/bin/test-server-component
clang++ -std=c++17 -Wall -Wextra -Werror -Ibellows-llama/tools/server "$live/test_turns.cpp" -o runs/l2/test-turns
env -u TOSH_LAB_PRIORITY runs/l2/test-turns
python3 -m unittest discover -s "$live"
python3 "$live/identity.py"
python3 "$live/compare.py"
runs/l2/monitor
runs/l2/monitor map
python3 "$live/qualify.py"
python3 "$live/diagnostic.py"
```

Individual cell selection, including examples of each control type.
Default length is 131072. Block zero excludes unpaired checks.
Each cell restarts the same server binary. Filter the
seeded order by stage and block as qualification permits.

```sh
python3 "$live/capture.py" qs burst A short
python3 "$live/capture.py" ns nemo A short
python3 "$live/capture.py" nsmoke nemo A mixed --n 4096
python3 "$live/capture.py" n4shortB nemo B short --n 4096
python3 "$live/capture.py" n4off nemo A short --n 4096 --off
python3 "$live/capture.py" n4on nemo A short --n 4096
python3 "$live/capture.py" n4long nemo A long --n 4096
python3 "$live/blocks.py" nemo AB --n 4096
python3 "$live/blocks.py" nemo EF --n 4096
python3 "$live/capture.py" n4-mid nemo P256 mixed --n 4096 --block 1
python3 "$live/capture.py" n4096-2C nemo C mixed --n 4096 --swap --block 2 --cool-to 57
python3 "$live/capture.py" n131072-long nemo C long --swap --cool-to 59
python3 "$live/capture.py" n131072-2C nemo C mixed --swap --block 2 --cool-to 58
python3 "$live/capture.py" b2short burst B short --n 2048 --cool-to 57
python3 "$live/capture.py" b2long burst A long --n 2048 --cool-to 55
python3 "$live/capture.py" b2048-2C-w64 burst C mixed --n 2048 --block 2 --swap --short-warm 64 --cool-to 57
python3 "$live/capture.py" b2048-1D burst D mixed --n 2048 --block 1 --cool-to 58
python3 "$live/blocks.py" burst BF --blocks 1 --n 2048 --cool-to 58
python3 "$live/blocks.py" burst BF --blocks 23 --n 2048 --cool-to 57
python3 "$live/capture.py" b2048-s64 burst S64 mixed --n 2048 --block 1 --cool-to 59
python3 "$live/capture.py" b2048-p64 burst P64 mixed --n 2048 --block 1 --cool-to 57
python3 "$live/capture.py" n4096-1D nemo D mixed --n 4096 --block 1 --cool-to 61
python3 "$live/capture.py" n131072-1D nemo D mixed --block 1 --cool-to 60
python3 "$live/capture.py" b131072-long burst D long --cool-to 60
python3 "$live/capture.py" qcs-cool burst C short --swap --short-warm 64 --cool-to 50
python3 "$live/capture.py" b131072-1D burst D mixed --block 1 --cool-to 57
# Historical invocation only. Full Qwen C approached the power stop.
python3 "$live/capture.py" b131072-2C burst C mixed --swap --block 2 --short-warm 64 --cool-to 50
python3 "$live/capture.py" b2048-2A-cool burst A mixed --block 2 --n 2048 --cool-to 51
python3 "$live/capture.py" b2048-2E burst E mixed --block 2 --n 2048 --cool-to 53
python3 "$live/capture.py" n4clong nemo C long --swap --n 4096 --cool-to 59
python3 "$live/capture.py" n4cshort nemo C short --swap --n 4096 --cool-to 59
python3 "$live/capture.py" ndshort nemo D short --cool-to 61
python3 "$live/capture.py" qdshort burst D short --cool-to 61
python3 "$live/capture.py" b2short64 burst S64 short --n 2048 --cool-to 58
python3 "$live/compare.py" --all
```

Each manifest records model path, process environment selectors, server
hash, worker IDs, device samples, prompt hashes, launch arguments, health
brackets and termination. See cells.csv in UTC order, including idle
temperature and seconds since the prior release. For the first probes
this interval includes manual inspection time. Later probes also include
cooldown.json and, where used, separate .cool samples. order.csv holds
the planned order. paired.csv gives raw differences and ranges.csv their
spread. tokens.csv contains every audited server commit with local worker,
job, slot, sequence, ID, relative time and preceding interval. Raw
server CSV, client JSONL, metrics.json, power.jsonl and logs live under
each cell name. C has separate short and long server logs. Power samples
include startup and teardown. The local audit file evidence.sha256
covers these measurements. Run shasum -a 256 -c runs/l2/evidence.sha256
from the worktree root to check them before reanalysis.

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p bellows-lab --release --locked --offline
shasum -a 256 -c runs/l2/{frozen,arms,smoke,mid,fine,partial}.sha256
git diff --check
git status --short
```

Workspace tests passed (49, two ignored hardware tests), release lab
20 passed. The default replay was byte-identical to the original
placement results.csv. The L1 reference parity checker reported 1440
rows, zero errors and zero MILP metric differences. All previous
fixed-placement outputs still match after adding follow-up options.
Server component suite 75 tests and 379 assertions passed. A standalone
C++ unit exercised default-off, eligibility, stable ties, alternating
background progress under 100 new arrivals and a cancelled request
removed between fills. No end-to-end HTTP cancellation soak. No kernel
or graph change, no claim of new kernel-level validation.

The nine Python tests include a hand calculation. Arrival 2, queue 3,
admission 4, service 7 and commits 9 and 10 give waits 2 + 3 + 2 = 7 s
to first token, one 1 s gap and 0.2 output/s from time zero. The two
IDs in one client event at 11 after sending at 1 give 10 s client TTFT
and no inter-chunk gap. A separate boundary fixture with commits
0,1,4,5,11 and prefill 2 to 5 has overlap gap 3 and full gap 6.
