#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash benchmark_sweep.sh [--profile auto|24gb|80gb] [--steps N] [storage-root]"
    echo "Defaults: auto profile, 50 optimizer updates per configuration"
}
ROOT=""
STEPS=50
PROFILE=auto
while (( $# )); do
    case "$1" in
        --profile)
            case "${2:-}" in
                auto|24gb|80gb) PROFILE=$2 ;;
                *) usage >&2; exit 2 ;;
            esac
            shift 2 ;;
        --steps)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer after --steps" >&2; exit 2; }
            STEPS=$2
            shift 2 ;;
        -h|--help) usage; exit 0 ;;
        -*) usage >&2; exit 2 ;;
        *)
            [[ -z "$ROOT" ]] || { usage >&2; exit 2; }
            ROOT=$1
            shift ;;
    esac
done
ROOT=${ROOT:-/workspace/dakshai/fineweb-2b}
WARMUP=$((STEPS / 10))
if (( WARMUP > 25 )); then WARMUP=25; fi
LOG_EVERY=$((WARMUP > 0 ? WARMUP : 1))
echo "Per configuration: $STEPS updates, $WARMUP warmup, $((STEPS - WARMUP)) measured"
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
PROFILE=$(python - "$PROFILE" <<'PY'
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("CUDA unavailable. Check the GPU and PyTorch installation.")
gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
if not torch.cuda.is_bf16_supported(including_emulation=False):
    sys.exit(f"{gpu.name} lacks native BF16 support for this sweep.")
gib = gpu.total_memory / 2**30
print(f"Detected {gpu.name} with {gib:.1f} GiB VRAM", file=sys.stderr)
profile = sys.argv[1]
if profile == "auto":
    if gib < 22:
        sys.exit("Below the automatic 24gb profile threshold. Use --profile 24gb to try explicitly.")
    profile = "80gb" if gib >= 74 else "24gb"
print(profile)
PY
)
echo "Selected profile: $PROFILE"
if [[ "$PROFILE" == 24gb ]]; then
    configs=("512 1 128" "512 2 64" "512 4 32"
             "1024 1 64" "1024 2 32" "1024 4 16"
             "2048 1 32" "2048 2 16" "2048 4 8")
else
    configs=("512 16 8" "512 32 4" "512 64 2"
             "1024 8 8" "1024 16 4" "1024 32 2"
             "2048 4 8" "2048 8 4" "2048 16 2")
fi
mkdir -p "$ROOT/benchmark-sweep"
RESULTS=$(mktemp -d "$ROOT/benchmark-sweep/$(date -u +%Y%m%d-%H%M%SZ)-XXXXXX")
echo "Results directory: $RESULTS"
echo "preset=$PRESET profile=$PROFILE steps=$STEPS warmup=$WARMUP" > "$RESULTS/sweep.txt"
failed=0

for config in "${configs[@]}"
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
        --benchmark "$STEPS" --benchmark-warmup "$WARMUP" \
        --metrics basic --metrics-dir "$DIR" --log-every "$LOG_EVERY" \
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
