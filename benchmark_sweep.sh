#!/usr/bin/env bash
# Usage: bash benchmark_sweep.sh [storage-root]
set -euo pipefail

ROOT=${1:-/workspace/dakshai/fineweb-2b}
PRESET=${PRESET:-1b}
COST_ARGS=()
if [[ -n "${GPU_HOURLY_USD:-}" ]]; then
    COST_ARGS=(--gpu-cost-per-hour "$GPU_HOURLY_USD")
fi
TRAINER="$(dirname "${BASH_SOURCE[0]}")/train.py"
if [[ ! -r "$ROOT/data/dataset_state.json" ]]; then
    echo "Missing manifest at $ROOT/data/dataset_state.json. Check the volume mount." >&2
    exit 1
fi
mkdir -p "$ROOT/benchmark-sweep"
RESULTS=$(mktemp -d "$ROOT/benchmark-sweep/$(date -u +%Y%m%d-%H%M%SZ)-XXXXXX")
echo "Results directory: $RESULTS"
failed=0

for config in \
    "512 16 8" "512 32 4" "512 64 2" \
    "1024 8 8" "1024 16 4" "1024 32 2" \
    "2048 4 8" "2048 8 4" "2048 16 2"
do
    read -r SEQ BS ACC <<< "$config"
    NAME="seq${SEQ}-bs${BS}-acc${ACC}"
    DIR="$RESULTS/$NAME"
    mkdir -p "$DIR"
    echo "Running $PRESET $NAME"

    if python -u "$TRAINER" \
        --storage-root "$ROOT" \
        --preset "$PRESET" --device cuda --precision bf16 --optimizer adamw \
        "${COST_ARGS[@]}" \
        --seq-len "$SEQ" --batch-size "$BS" --grad-accum-steps "$ACC" \
        --prefetch-batches 3 --scheduler cosine \
        --total-tokens 2000000000 --warmup-tokens 40000000 \
        --lr 3e-4 --min-lr 3e-5 \
        --benchmark 500 --benchmark-warmup 25 \
        --metrics basic --metrics-dir "$DIR" --log-every 25 \
        > "$DIR/run.log" 2>&1
    then
        echo "Completed $NAME"
        tail -35 "$DIR/run.log"
        if [[ -n "${GPU_HOURLY_USD:-}" ]]; then
            python -c 'import json, sys
cost = json.load(open(sys.argv[1]))["cost_per_billion_usd"]
if cost is not None:
    print(f"2B training GPU estimate: ${2*cost:.2f} (excludes sweep and overhead)")' "$DIR"/benchmarks/summary-*.json
        fi
    else
        echo "Failed $NAME" >&2
        tail -15 "$DIR/run.log" >&2
        failed=$((failed + 1))
    fi
done

echo "Results saved to $RESULTS ($failed failed)"
exit "$((failed > 0))"
