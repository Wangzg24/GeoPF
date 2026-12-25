**This is the relevant code for the model GPT-4o.**
The scripts evaluate GPT-4o on N-way-1-shot tasks (N = 3, 5, 7, or 9) with 2,000 episodes per seed. Each episode contains one support example and one query per relation. Relation IDs are converted to human-readable label names using an external id-to-name mapping file. Each query is presented separately with the same support set and candidate relations for that episode. The model is asked to choose exactly one candidate relation at temperature 0. Accuracy is computed over all 2,000 × N queries per seed. We report the mean and sample standard deviation of the three seed-level accuracies.

**Document description:**
  1. make_episodes.py          sample episodes and build prompts using id->name mapping；
  2. run_eval_responses.py     call OpenAI Responses API and score predictions；
  3. summarize_runs.py         report mean/std across runs；
  4. make_batch_requests.py    build and submit Batch API requests；
  5. compute_accuracy.py       compute accuracy from one prediction file；
  6. run_3runs_gpt4o.sh        one-command 3-run evaluation script；
  7. requirements.txt          dependency list。

**Step 0 : Prepare the environment**
**Install:**
```
pip install -r requirements.txt
```
Environment Variables: export OPENAI_API_KEY=your_api_key

**Step 1 : Sampling episode & constructing prompt**
```
python make_episodes.py \
    --dataset ../data/test_fewrel.json \
    --label_map ../data/pid2name.json \
    --n_episodes 2000 \
    --way 5 \
    --shot 1 \
    --seed 42 \
    --episodes_out episodes_seed42.jsonl \
    --prompts_out prompts_seed42.jsonl
```
**Step 2 : Run benchmarks using GPT-4o**
```
python run_eval_responses.py \
    --prompts_file prompts_seed42.jsonl \
    --output_file pred_seed42.jsonl \
    --model gpt-4o \
    --batch_size 2 \
    --temperature 0
```
**Step 3: Calculate the accuracy of a single test**
```
python compute_accuracy.py pred_seed42.jsonl
```

**Three independent runs**
```
bash run_3runs_gpt4o.sh ../data/test_fewrel.json ../data/pid2name.json
```
This will run seeds 42/43/44 and report mean ± std. The default is 5-way. To select a different task size, pass `3`, `7`, or `9` as the third argument. The example above saves its outputs in `runs/test_fewrel_5way_1shot_2000/`.