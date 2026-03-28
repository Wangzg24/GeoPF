#!/usr/bin/env bash
set -e

DATASET=${1:-../data/test_fewrel.json}
LABEL_MAP=${2:-../data/pid2name.json}
MODEL=${OPENAI_MODEL:-gpt-4o}

python make_episodes.py --dataset "$DATASET" --label_map "$LABEL_MAP" --n_episodes 1000 --way 5 --shot 1 --seed 42 --episodes_out episodes_seed42.jsonl --prompts_out prompts_seed42.jsonl
python make_episodes.py --dataset "$DATASET" --label_map "$LABEL_MAP" --n_episodes 1000 --way 5 --shot 1 --seed 43 --episodes_out episodes_seed43.jsonl --prompts_out prompts_seed43.jsonl
python make_episodes.py --dataset "$DATASET" --label_map "$LABEL_MAP" --n_episodes 1000 --way 5 --shot 1 --seed 44 --episodes_out episodes_seed44.jsonl --prompts_out prompts_seed44.jsonl

python run_eval_responses.py --prompts_file prompts_seed42.jsonl --output_file pred_seed42.jsonl --model "$MODEL" --batch_size 2 --temperature 0
python run_eval_responses.py --prompts_file prompts_seed43.jsonl --output_file pred_seed43.jsonl --model "$MODEL" --batch_size 2 --temperature 0
python run_eval_responses.py --prompts_file prompts_seed44.jsonl --output_file pred_seed44.jsonl --model "$MODEL" --batch_size 2 --temperature 0

python summarize_runs.py pred_seed42.jsonl pred_seed43.jsonl pred_seed44.jsonl
