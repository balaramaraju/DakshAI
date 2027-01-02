#!/usr/bin/env bash
# Run on a single H100. Keep full and chunked loss comparisons separate.
set -euo pipefail
ROOT=${1:-/workspace/dakshai/fineweb-2b}
RATE=${GPU_HOURLY_USD:-4.39}
TRAINER="$(dirname "${BASH_SOURCE[0]}")/train.py"
[[ -r "$ROOT/data/dataset_state.json" ]] || { echo "Missing dataset under $ROOT/data" >&2; exit 1; }
mkdir -p "$ROOT/benchmark-confirm"
OUT=$(mktemp -d "$ROOT/benchmark-confirm/$(date -u +%Y%m%d-%H%M%SZ)-XXXXXX")
echo "Results: $OUT"
failed=0
for config in "1024 16 4 0" "2048 8 4 0" "2048 8 4 4096" "2048 16 2 4096"; do
    read -r seq batch accum chunk <<< "$config"
    name="seq$seq-bs$batch-acc$accum-chunk$chunk"
    echo "Running $name"
    mkdir -p "$OUT/$name"
    if ! python -u "$TRAINER" --storage-root "$ROOT" --preset 1b --device cuda \
        --precision bf16 --optimizer adamw --seq-len "$seq" --batch-size "$batch" \
        --grad-accum-steps "$accum" --loss-chunk-size "$chunk" --prefetch-batches 3 \
        --scheduler cosine --total-tokens 2000000000 --warmup-tokens 40000000 \
        --lr 3e-4 --min-lr 3e-5 --benchmark 50 --benchmark-warmup 5 \
        --metrics basic --log-every 5 --metrics-dir "$OUT/$name" \
        --gpu-cost-per-hour "$RATE" 2>&1 | tee "$OUT/$name/run.log"; then
        echo "Failed $name. See $OUT/$name/run.log" >&2
        failed=1
    fi
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print("Configuration | timed updates | tokens/s | MFU % | peak GiB | USD/1B")
for path in sorted(root.glob("*/benchmarks/summary-*.json")):
    row = json.loads(path.read_text())
    if row["measured_steps"] != 45 or row["tokens"] != 2949120:
        sys.exit(f"Unexpected measurement window in {path}")
    mfu = row["mfu_percent"]
    print(path.parents[1].name, 45, round(row["tokens_per_sec"]),
          round(mfu, 2) if mfu is not None else "unknown",
          round(row["peak_vram_gib"], 2), round(row["cost_per_billion_usd"], 2), sep=" | ")
PY
exit "$failed"
