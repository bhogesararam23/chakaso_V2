#!/usr/bin/env bash
# E2637: six native runs (seeds 7, 13, 17; 8 and 2 key/value heads), each followed by its test evaluations.
# The order and every setting are declared in experiments/E2637/record.md. A finished run is skipped, and an
# interrupted one resumes from its last checkpoint, so the script can simply be started again.
set -euo pipefail
cd "$(dirname "$0")/.."

data=data/experiments/E2637/data
runs=data/experiments/E2637/runs
results=experiments/E2637/results
vocab=experiments/E2620/vocabulary-4a47f0281c81a9e5.json
mkdir -p "$runs" "$results"

for seed in 7 13 17; do
  for kv in 8 2; do
    name="seed${seed}-kv${kv}"
    [ -f "$results/$name.json" ] && continue
    # A finished training run is not repeated: a restart after an interrupted evaluation keeps its report.
    if ! grep -qs '"steps": 2400,' "$runs/$name/report.json"; then
      ./target/release/chakaso-rs train --corpus "$data/train.jsonl" --validation "$data/validation.jsonl" \
        --vocab "$vocab" --preset reference --kv-heads "$kv" --batch-size 32 --steps 2400 --lr 6e-4 \
        --weight-decay 0.01 --warmup 200 --decay-to 0.1 --clip 1.0 --eval-every 400 --seed "$seed" \
        --max-train-tokens 14033424 --log-every 100 --out "$runs/$name" --resume >"$runs/$name.stdout"
    fi
    {
      printf '{"seed": %s, "kv_heads": %s, "report": ' "$seed" "$kv"
      cat "$runs/$name/report.json"
      printf ', "test": {'
      separator=''
      for side in test test-prose test-science test-technology test-medicine test-mathematics; do
        printf '%s"%s": ' "$separator" "$side"
        ./target/release/chakaso-rs evaluate --model "$runs/$name/best" --data "$data/$side.jsonl"
        separator=', '
      done
      printf '}}\n'
    } >"$results/$name.json.partial"
    python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$results/$name.json.partial"
    mv "$results/$name.json.partial" "$results/$name.json"
    echo "finished $name"
  done
done
