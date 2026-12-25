# Live mixed-request lab

Run from a separate checkout on an exclusively available MacPro7,1. Keep
all outputs in ignored `runs/l2`. The driver is for the two pinned models
only. Check for other jobs manually first, including scripts running under
generic interpreters. The process and occupancy guards are additional checks.
Only arm C may use two processes, under explicit authorization for this
experiment. All other cells, pair qualifications and GPU probes run alone.
Do not run these commands alongside training.

## Prepare once

Use the locked Rust workspace, CMake and Python 3.11+ with the standard
library. Run the CPU predictions before hardware observation. Freeze refuses
to overwrite the prediction directory. The Rust example calls Planner::verify
on fixed assignments, including D with a single busy pair. A and B use stock
order. E and F use the L1 interactive-first approximation in replay only.
Keep inputs and predictions together and use a fresh worktree for changes.

```sh
live=crates/bellows-lab/live
sh "$live/freeze.sh"
sh "$live/build.sh"
cmake --build runs/l2/build --target test-server-component -j 8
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

Review `gguf.json`, `models.sha256`, `order.csv` and both pair manifests.
Recheck the file digests and mapping after any change or reboot. Check the
display flag, PCI to accelerator join, peer IDs, resident bytes, free bytes,
working PDTR/PSTR, TG0D/1D/3D/4D, TG2P/3P/4P/6P and fans. TG2D may be absent. Zero clock
readings are unavailable. The monitor without arguments only reads
AppleSMC and IORegistry. Its map mode enumerates Metal before a cell.

## Collect one cell at a time

```sh
python3 "$live/capture.py" control nemo A short --n 4096
python3 "$live/capture.py" control-off nemo A short --n 4096 --off
python3 "$live/capture.py" smoke nemo A mixed --n 4096
python3 "$live/analyze.py" runs/l2/control runs/l2/control-off runs/l2/smoke
```

Use new names for every run. The commands are individual steps, never a batch to run through a failed check. The guard requires three idle readings and a correct mapping. It rejects thermal, power, memory and sensor faults throughout a server lifetime. Set `--cool-to 58` for additional cooldown below the default 62 C. Temperatures can rise very quickly during warmup. Always watch the sensors and stop the driver with SIGINT if conditions change.
Verify overlaps, rows, slot caps, wire counts,
headroom and clearance first. Check a long-only cell before requesting
sustained measurements. Review thermal evidence after each probe. The L2
report records stops on this host. Resume extended trials only with adequate
cooling. No thermal management or clock changes are made by this driver.

```sh
python3 "$live/capture.py" reference nemo A long
python3 "$live/blocks.py" nemo ABC --blocks 1
python3 "$live/blocks.py" nemo ABC --blocks 23
python3 "$live/blocks.py" nemo DEF
```

Choose `burst` or `nemo`, an arm subset and block numbers. Use
`--n 65536` or `--n 4096` consistently across matched runs for separate
controls. The separate `--n 2048` smoke case also shortens requested outputs
to 64/8/16(/16) in job order, retaining reservations and arrivals.
Use `--swap` for interactive dies 2,3 in C or the sole pair in D.
`--short-warm 64` restricts the C interactive warmup to a 64-token prompt.
Each worker otherwise warms with 512. Both generate eight tokens.
Single-cell P256 at 4096 and S64/P64 at 2048 are targeted follow-ups.
P enables the same priority as E/F and S retains stock order.
Use `--block` to label a paired single cell. Blocks filter the seeded orders and alternate pair roles. The
runner stops on failure. Inspect the manifest and thermal file before
selecting any independent safe cell. Use D only when it fits, E/F only
after prompt-order starvation is evident. A separate `--trigger` mixed
trace waits for the first actual active SSE token and then for progress
at 512 and 1024 long tokens. Always check server overlap independently.
Both sockets and server use 3600 s timeouts. Increase together in run()
if the preflight indicates a longer horizon.

```sh
python3 "$live/compare.py" runs/l2/control runs/l2/control-off runs/l2/smoke
# Alternatively, after the entire campaign has stopped
python3 "$live/compare.py" --all
```

Pass all selected cell directories, including failed attempts. This produces
per-run metrics, cells.csv, paired.csv, ranges.csv and tokens.csv. The token timeline joins local slot and job to each server commit, ordered by time within a capture. The script skips mapping and load-only folders. Pair only one consistent build, fixture and plan per comparison.
A zero div field means identical output IDs, otherwise it is the first
one-based mismatch. Compare controls with matching placement, worker and
share. A long slowdown is elapsed ratio minus one. The script exposes
all references for inspection. Inspect `delta_*` and `slowdown_*` names
to select the appropriate controls. The code pairs by block, trace length
and trigger, and checks the server hash, revision and seed. Check swapped
pair roles, warmups and model hashes separately. Avoid pooling unlike controls.

## Reading a capture

Each manifest records the command, selectors, physical assignment, clock
brackets, reservations, measured payload hashes, worker PID and release
sample. Jobs 1, 2 and 3/4 are active, long and late. Warm jobs are 0 and
-1. Task and slot numbers are local to a worker. The server CSV schema is
`steady_ns,event,task,slot,a,b`. Times are absolute, in the host monotonic
epoch. The two health brackets check that epoch on both sides of traffic.
Read event-specific fields as follows.

| Event | Data |
| --- | --- |
| settings | batch, ubatch, effective share, continuous batching |
| capacity | pool, slot, train limit, slots |
| arrival, request | a gives client job ID at native handler entry and task creation |
| queue, select, admit | enqueue, selection (-1 for no slot), accepted slot with length and cap |
| begin, end | row count and logits flag, then return code |
| prompt, decode | contiguous row count and first position, in actual batch order |
| commit | one-based output number and sampled token ID |

A prompt step starts at batch entry. A final prompt batch produces logits
and synchronizes before end. Non-output intermediate end events measure
host return only. Clients store scheduled, send, post, chunk and EOF times.
Ignore progress tokens, including the zero placeholder. Keep SSE chunks
intact. Wire omissions are reported separately, never interpolated.
Power samples include the display and idle dies. Server logs include initial
split samples and collective counters, including warmup. Never publish the
raw run directory.
