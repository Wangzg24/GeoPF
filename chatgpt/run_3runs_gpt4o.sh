#!/usr/bin/env bash
set -euo pipefail

DATASET=${1:-../data/test_fewrel.json}
LABEL_MAP=${2:-../data/pid2name.json}
MODEL=${OPENAI_MODEL:-gpt-4o}
WAY=${3:-5}
N_EPISODES=2000
SEEDS=(42 43 44)
ROOT="$(cd "$(dirname "$0")" && pwd)"
NAME="$(basename "$DATASET" .json)"
OUT_DIR=${OUT_DIR:-"runs/${NAME}_${WAY}way_1shot_${N_EPISODES}"}
PREDS=()

for seed in "${SEEDS[@]}"; do
    python "$ROOT/make_episodes.py" --dataset "$DATASET" --label_map "$LABEL_MAP" \
        --n_episodes "$N_EPISODES" --way "$WAY" --shot 1 --seed "$seed" \
        --episodes_out "$OUT_DIR/episodes_seed$seed.jsonl" \
        --prompts_out "$OUT_DIR/prompts_seed$seed.jsonl"
done

for seed in "${SEEDS[@]}"; do
    pred="$OUT_DIR/pred_seed$seed.jsonl"
    python "$ROOT/run_eval_responses.py" --prompts_file "$OUT_DIR/prompts_seed$seed.jsonl" \
        --output_file "$pred" --model "$MODEL" --batch_size 2 --temperature 0
    PREDS+=("$pred")
done

python "$ROOT/summarize_runs.py" "${PREDS[@]}"
