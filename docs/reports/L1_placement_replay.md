# L1 placement and replay

**Measure isolation first.** Two bridged pairs minimize the default modeled
score on the Qwen and Nemo long-prompt bursts. On Qwen, changing only the
prompt order makes TP4 win on score while missing a 0.5 s gap target.
Keep both candidates for a matched server trial. No serving speedup has
been measured here.

## Scope and evidence

- Base `71319f56c0d7882539544b0af4c57d7d11ffc66b`, Rust 1.100.1 on
  x86_64-apple-darwin. A clean worktree isolated existing changes to the
  root manifests, Metal source/tests, training manifest/source/tests and
  wgpu-hal patch. CPU-only, no server, GPU, model or live telemetry.
- `Bellows-Lab-L1-Handoff.zip` SHA-256
  `3319f613b8f8bc883fa822e4b22761f73a7789bf9c2a0df761480cfe14b9759e`.
  The [35 requests](../../crates/bellows-lab/fixtures/cases.csv) are the
  original synthetic input. Expected values come from the supplied CSVs.
  The frozen policy cites bellows-server
  `3c7ef4c0b09d81f0cfcb0eb785c14bc8d5c360cf`.
- The [roadmap](../../bellows-llama/docs/optimization-roadmap.md) records
  32.1-32.5 GB/s within each Duo and 5.48 GB/s across Duos. Only same-hive
  pairs qualify. TP4 rates already include exchange. The snapshot names
  Metal indices explicitly. PCI and accelerator IDs remain separate and
  unknown without a verified join for that snapshot.
- Q uses P1-4 ub512, including TP4 pmb=256 at 464.3/36.51 pp512/tg64.
  The pmb=512 row gives 36.65 and C11a now gates on 327680 elements.
  Two times the rounded TP2 prompt anchor gives 553.4 vs 553.5 in P1-4.
  N uses the [C10 matrix](../../bellows-llama/docs/optimization-matrix.md)
  at 851.3/1194.9 TP2/TP4 pp512, even though C7 later reports 973.5/1289.7.
  No mixing of benchmark generations.
- Q memory and the continuous 0.8 rate factor per 64 Ki tokens are priors.
  N interpolates log rates and holds past 64 Ki. Deep predictions are
  extrapolations. N3 borrows AR prefill and transfers only K=3 short-code
  ratios (62.4/57.7 and 60.9/56). Occupied-depth MTP remains unknown.
  Reported free memory implies 30.05/21 GiB per die for N3 vs nominal
  28.99/19.11. The 2 GiB reserve excludes N3 TP2 even with one slot.
  At 1.5 GiB, code flips to 2TP2. Keep the live margin unchanged.

## What the oracle proves

Each nonempty same-profile subset on a legal worker becomes a binary
column after admission and replay. Require exact coverage and at most one
column per worker. Three nonnegative peaks bound selected per-worker end
time T, interactive arrival-to-first delay F and interactive consecutive
gap G. Minimize T + 4(F + G) in seconds by default, then take the first
layout attaining the minimum. Empty workers and empty interactive maxima
cost zero.

Every witness passes a fresh disjointness, coverage, memory and replay
check. The oracle also checks feasibility and score within 1e-5 s against
independent enumeration of labeled assignments including idle workers
(up to 4^8). Both searches share the same simulator. This certifies the
bounded placement under those assumptions. It cannot validate the rates,
live scheduling, contention or actual capacity. On no_chunks/burst/4DP1,
the continuous solver objective differed from replay by 0.000059 s. The
selected assignment matched the enumerated optimum. All reported peaks
come from replay, including at zero weight. A solver limit, error or failed
certificate stops the run. There is no fallback.

All jobs reserve rounded prompt plus cap together from time zero, including
future arrivals. Duration uses known outputs. FCFS allows one decode round
after each prompt quantum. Bypass only reorders at boundaries. Beta=0.35,
one 6% rate discount, independent workers, 128 MiB per additional slot,
no overlap within a worker and no cache reuse or reload are assumptions.
There is no quality comparison to any substitute model.

## Modeled baseline

| Case | First optimal layout | Score s | T s | F s | G s |
| --- | --- | ---: | ---: | ---: | ---: |
| solo | TP4 | 7.967 | 3.041 | 1.202 | 0.029 |
| duet | 2TP2 | 18.247 | 10.118 | 2.000 | 0.032 |
| agents | 4DP1 | 23.520 | 21.657 | 0.424 | 0.042 |
| burst | 2TP2 | 642.234 | 638.780 | 0.444 | 0.419 |
| asym | 2TP2 | 86.353 | 69.026 | 2.285 | 2.047 |
| nemo | 2TP2 | 328.660 | 327.133 | 0.193 | 0.189 |
| code | TP4 | 17.535 | 14.510 | 0.501 | 0.255 |
| dual | TP2+2DP1 | 62.587 | 59.195 | 0.807 | 0.042 |
| deep | TP4 | 500.766 | 500.766 | 0 | 0 |
| overflow | infeasible | - | - | - | - |
| packing | 2TP2 | 122.835 | 26.794 | 23.203 | 0.807 |
| stagger | TP2+2DP1 | 33.988 | 23.819 | 2.000 | 0.542 |

For dual, Nemo needs a pair and cannot share TP4 with Q. Two Q singles
cut the gap from 0.542 to 0.042 s at the same T as two pairs. Both mixed
orientations tie. Deep needs the 512 Ki N tier. Overflow exceeds even the
256 Ki N3 tier once the reply is reserved. Raising beta to 0.8 or scaling
DP1 to 0.75 moves agents to 2TP2.

On burst, TP4 FCFS takes 396.910 s but F reaches 384.140324 s. Bypass
drops F to 0.916060 s and the score to 404.739215 s. G is still 1.759699 s.
A hard 0.5 s gap limit rules this out. Isolating job 2 on one pair leaves
jobs 1, 3 and 4 on the other with G=0.418958 s. Enforce such a limit in
admission if required. A weighted score alone cannot guarantee it.

## Heuristic comparison

Each setting changes one default or uses the baseline. Counts cover 12
settings x 12 cases. Mean regret averages 100 * (score/optimum - 1) over
joint successes for each row. These cases are correlated.

| Scope | Policy | Ties | Higher | Missed feasible | Infeasible | Mean regret | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed layout | Greedy | 447 | 18 | 10 | 245 | 0.506% | 15.143% |
| Fixed layout | Lookahead | 457 | 18 | 0 | 245 | 0.495% | 15.143% |
| Best of five | Either | 120 | 7 | 0 | 17 | 0.100% | 1.863% |

Lookahead recovered 10 placements, lost zero and left every shared score
unchanged. All recoveries were packing on 2TP2. Legacy spreads the N jobs
and strands Q. Lookahead rejects that insertion, placing N jobs 1+2 on
mask 3 (17408 reserved, 131072 pool, 27.045 GiB/die, 2.955 GiB remaining
after reserve) and Q job 3 on c (1024 pool). Score 122.834642 s ties MILP.
Legacy can tie via a mixed layout when choosing freely. A separate test
exercises one bounded relocation. One-step viability cannot ensure all
remaining jobs fit jointly.

Worst baseline counterexample for both policies is stagger. On TP2+2DP1
they score 39.134607 vs 33.987971 s. After layout selection they take
2TP2 at 34.621208 s. The optimal mixed plan puts 1+3+5+6 on the pair,
with 2 and 4 isolated. Its slightly longer end time buys a smaller gap.

One release sweep measured CPU wall time for planning all five layouts
with a fresh cache per case, setting and policy, excluding CSV I/O.
Totals over 144 groups were 83.31 ms greedy, 84.13 ms lookahead and
12275.60 ms MILP including certification. Medians were 0.324, 0.326 and
0.998 ms, maxima 1.95, 1.94 and 1177.54 ms. These are local observations
with variable system load. The small heuristic difference is unresolved.

## Verification and reproduction

The disposable original passed seven tests and reproduced all three
reference CSVs. L1 matched 120 baseline rows byte for byte. The handoff
comparator reported 1440 rows including baseline, zero errors and zero
MILP metric differences. A field comparison also matched assignments.
All 720 MILP cells agreed with exhaustive search (42 feasible and 18
infeasible at baseline). A separate CSV audit checked coverage, masks,
pool charges, budgets, objective and output rate on all 1415 modeled
rows across the three policies.

Offline gates passed with 49 workspace tests, two ignored GPU tests and
20 lab release tests. A single locked fetch for the original supplied
good_lp 1.16.0, microlp 0.9.0 and sprs 0.11.6. Only microlp is enabled on
good_lp. No Burn, Metal or training dependencies enter the lab tree.
The solver has a 60 s limit per layout. See [usage and input limits](../../crates/bellows-lab/README.md).

From the workspace root, set REF to the unpacked handoff directory outside
the repository. Use Python 3.9+ for the handoff check only.

```sh
cargo fmt --check
cargo clippy --workspace --all-targets --locked --offline -- -D warnings
cargo test --workspace --locked --offline
cargo test -p bellows-lab --release --locked --offline
cargo build -p bellows-lab --release --locked --offline
cargo tree -p bellows-lab --locked --offline -e features
mkdir -p runs
lab="$PWD/target/release/bellows-lab"
"$lab" replay crates/bellows-lab/fixtures/cases.csv > runs/baseline.csv
cmp runs/baseline.csv "$REF/bellows-placement/results.csv"
(cd "$REF" && python3 check_parity.py "$lab")
cargo run -p bellows-lab --example sweep --release --locked --offline > runs/matrix.csv
git diff --check
git status --short
```

## L2 proposal only

Run four matched AR cells, Q and N each on TP4 and isolated 2TP2. Start
one active interactive decoder, inject an uncached 131072-token prompt,
then a short request during prefill. Route the long job to the other pair
in 2TP2. Match tokenizer, outputs and caps, aggregate slots, seeds, KV,
ub512 and cache state within each model. First verify each die's actual
peak bytes with all reservations, sequence limits and reserve. A 128 Ki
pool cannot hold the long prompt plus any reply. Check a 256 Ki N pool.

Use one controlled workload at a time in randomized paired warm blocks,
starting with three pairs per model. Record arrival, admission, first and
every subsequent committed emission, actual prompt chunks, decode turns,
dispatch gate, collectives and fallbacks. Compare TTFT, maximum gaps and
goodput. Use short-only intervals to gauge contention, log per-worker rates
and watch AppleSMC rail power, temperatures and clock drift. Stop before
sustained 1228 W DC and discard clamped runs. Keep the heterogeneous dual
trace as a holdout. These trials must establish memory fit and whether the
engine can actually yield or isolate before a live policy is chosen.
