# bellows-lab

The [L2 live harness](live/README.md) runs separate, guarded native server experiments on MacPro7,1.
See [mixed-request results and limits](../../docs/reports/L2_mixed_request_isolation.md).
The Rust example only computes fixed-placement predictions.

## L1

CPU-only replay of a known cohort on four warm Vega II dies. All serving
predictions are modeled. See the [experiment report](../../docs/reports/L1_placement_replay.md)
for the evidence, comparison and limits.

From the workspace root with the locked packages cached, run

```sh
cargo build -p bellows-lab --release --locked --offline
lab=target/release/bellows-lab
cases=crates/bellows-lab/fixtures/cases.csv
"$lab" replay "$cases"
"$lab" lookahead "$cases" --bypass true
"$lab" inspect "$cases" --case packing --layout 2TP2
mkdir -p runs
cargo run -p bellows-lab --example sweep --release --locked --offline > runs/matrix.csv
```

- `replay` produces the original greedy and MILP CSV. `lookahead` emits only
  the new policy. Read assignments as `hex-mask:job+job:pool-tokens:GiB-per-die`
  before reserve. Pipes separate workers. Idle workers are omitted.
- `inspect` returns JSON for all three policies. Masks and job sets are decimal
  bitsets. Bit i means Metal i or job i+1, respectively. Jobs are in input order.
  Emissions use one-based IDs and absolute seconds. Attempts include rejected
  insertions, stranded job IDs and any relocation as [job, from mask, to mask].
  Headroom includes the reserve deduction. Missing registry IDs are null.
- The sweep example runs all 12 handoff settings. Filter `winner=true` for
  minima, counting groups without winners separately. Planning nanoseconds
  repeat on all five rows for each (variant, case, policy). Count them once.

## Workloads and options

Use seven unquoted comma-separated fields without a header. Empty lines and
lines beginning with # are ignored. Case names use ASCII letters, digits,
underscore and hyphen. IDs restart at 1 per case, including interleaved rows.

```text
# case,profile,arrival_seconds,uncached_prompt,replay_output,output_cap,I_or_B
mixed,N,0,32768,128,512,B
mixed,Q,1,128,256,512,I
```

Q is Qwen AR, N is Nemo AR and N3 is Nemo MTP K=3 on code. I marks
interactive requests, B background. Require positive token counts and
output <= cap. All arrivals reserve capacity together. Prompt + cap must
fit the optional per-sequence limit before rounding each reservation up to
256 tokens for the aggregate pool.

| Option | Default | Meaning |
| --- | --- | --- |
| --budgets | 32,32,32,32 | GiB in Metal order, each in (0,32] |
| --reserve | 2 | GiB held free on each die, 0 to 32 |
| --slots | 16 | Maximum simultaneous reservations per worker, 1 to 16 |
| --sequence-limit | unset | Positive tokens per request |
| --kv-kib | 64 | Q aggregate KiB per token, 1e-6 to 1e6 |
| --chunk | 512 | Positive prompt quantum before a decode opportunity |
| --bypass | false | true gives interactive prompts priority at boundaries |
| --beta | 0.35 | Decode concurrency exponent, 0 to 1 |
| --hol | 4 | Weight on TTFT and gap, 0 to 10000 |
| --discount | 0.06 | Single rate discount in [0,1) |
| --dp-scale / --pair-scale | 1 | Rate multipliers by width, 0.001 to 1000 |
| --max-kl | 0 | Nonnegative, only fixed self-reference available |

The reader accepts at most 1 MiB, 128 cases, eight jobs per case, arrivals
in [0,1e7] seconds, and prompt and cap each <= 2097152. Per mask the work
estimate is 2^(jobs-1) times the sum of ceil(prompt/chunk), ceil(prompt/512)
and output across jobs. The ceiling is 2000000 before enumeration.

## Library

Use `parse`, `Topology::reference` (or `Topology::new` with explicit dies)
and `Planner::new` with a job slice and `Config`. For each of `planner.layouts()`,
call `admit` for capacity only, `column` for replay or `solve` for a policy.
Use `best` on one policy's outcomes in layout order. `verify` replays a list
of (mask, job set) pairs from scratch. `exhaustive` searches independently
of the optimizer. Layouts follow 4DP1, 2TP2, TP4, TP2+2DP1, 2DP1+TP2 on
the reference snapshot.

`no_plan` indicates a heuristic dead end. `infeasible` applies only to this
layout and bounded reservation model. Invalid input, work or solver limits
(60 seconds per MILP), solver errors and invalid witnesses exit nonzero on
stderr. Discard partial CSV on failure. No fallback plan is substituted.

## L3+L4 adaptive scheduling

CPU-only closed-loop replay and opt-in `llama-server` integration (`server-lab.h`,
`server-context.cpp`) combining:

1. Per-rung EWMA step-time budgeting with a two-point secant probe predictor over a
   C7/C12 hardware-aligned discrete chunk ladder (`32, 64, 128, 192, 256, 384, 512, ...`)
   that prunes TP4 F32 one-shot dead zones below the `327680`-element peer gate (e.g.,
   `64` on NemoChonk) and aligns prompt budgets to exact ubatch tile boundaries for both
   pure-attention (`split_simple`) and hybrid/recurrent (`split_equal`) models.
2. Bounded continuation priority (`order_bounded`) preferring partially serviced short
   prompts ahead of fresh short prompts with strict 1-for-1 fairness to the oldest pending
   prompt, plus short-prompt isolation from deep/long prompts.

Run the offline L3+L4 comparison sweep or single-case JSON forecast:

```sh
cargo run -p bellows-lab --example l34 --release --locked --offline
target/release/bellows-lab adaptive crates/bellows-lab/fixtures/cases.csv --case nemo --width 4 --budget-ms 450 --cost-model hw
```

Production `llama-server` defaults are unchanged unless opted in via environment toggles:

| Variable | Default | Meaning |
| --- | --- | --- |
| `TOSH_LAB_BUDGET_MS` | unset (off) | Target synchronized step budget in ms (enables closed-loop ladder + bounded continuation + short isolation) |
| `TOSH_LAB_PRIORITY` | unset (0) | `1` = L2 fresh-short only, `2` = L3 bounded continuation (auto `2` when `TOSH_LAB_BUDGET_MS > 0`) |
| `TOSH_LAB_ISOLATE_SHORT` | auto | `1`/`0` override for short-prompt isolation from deep/long prompts |
| `TOSH_LAB_SHAPE_SNAP` | auto | `1`/`0` override for dead-zone pruning and exact ubatch alignment |
| `TOSH_LAB_SHORT_MAX` | `128` | Max original prompt tokens eligible for short-prompt priority/isolation |
| `TOSH_LAB_DEEP_CTX` | `1024` | Prompt position threshold treated as deep context |
| `TOSH_LAB_L34_DISABLE` | unset (0) | Set `1` to cleanly disable all L3+L4 features back to stock/L2 path |
