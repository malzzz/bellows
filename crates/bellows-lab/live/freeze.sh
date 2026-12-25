#!/bin/sh
set -eu
out=runs/l2/predictions
mkdir -p runs/l2
mkdir "$out"
cargo build -p bellows-lab --release --locked --offline
cases=crates/bellows-lab/fixtures/cases.csv
for q in 512 256 128 64 32; do
    for bypass in false true; do
        base=$out/q$q-$bypass
        lab=target/release/bellows-lab
        "$lab" replay "$cases" --chunk "$q" --bypass "$bypass" > "$base.csv"
        for trace in burst nemo; do
            for layout in TP4 2TP2; do
                "$lab" inspect "$cases" --case "$trace" --layout "$layout" --chunk "$q" --bypass "$bypass" > "$base-$trace-$layout.json"
            done
        done
    done
done
shasum -a 256 "$cases" "$out"/* > runs/l2/frozen.sha256
cargo run -p bellows-lab --release --locked --offline --example l2 > runs/l2/arms.jsonl
shasum -a 256 runs/l2/arms.jsonl > runs/l2/arms.sha256
cargo run -p bellows-lab --release --locked --offline --example l2 -- --smoke > runs/l2/smoke.jsonl
shasum -a 256 runs/l2/smoke.jsonl > runs/l2/smoke.sha256
cargo run -p bellows-lab --release --locked --offline --example l2 -- --mid > runs/l2/mid.jsonl
shasum -a 256 runs/l2/mid.jsonl > runs/l2/mid.sha256
cargo run -p bellows-lab --release --locked --offline --example l2 -- --fine > runs/l2/fine.jsonl
shasum -a 256 runs/l2/fine.jsonl > runs/l2/fine.sha256
cargo run -p bellows-lab --release --locked --offline --example l2 -- --partial > runs/l2/partial.jsonl
shasum -a 256 runs/l2/partial.jsonl > runs/l2/partial.sha256
