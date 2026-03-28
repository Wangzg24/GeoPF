**HDN** (the comparison Model)
*Liang Zhang, Chulun Zhou, Fandong Meng, Jinsong Su, Yidong Chen, and Jie Zhou. 2023. HyperNetwork-based Decoupling to Improve Model Generalization for Few-Shot Relation Extraction. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 6213–6223, Singapore. Association for Computational Linguistics.*


**This is the relevant code for the model GPT-4o.**
We evaluate GPT-4o in the 5-way-1-shot task (1000 episodes). For each episode, we provide 5 support examples and 1 query, where relation ids are converted to human-readable label names using an external id-to-name mapping file. The model is asked to choose exactly one candidate relation, and the final result is reported as the average accuracy over 1000 episodes. We further report the mean and standard deviation over 3 independent runs with different episode-sampling seeds.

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
    --n_episodes 1000 \
    --way 5 \
    --shot 1 \
    --seed 42 \
    --episodes_out episodes_seed42.jsonl \
    --prompts_out prompts_seed42.jsonl \
```
**Step 2 : Run benchmarks using GPT-4o**
```
python run_eval_responses.py \
    --prompts_file prompts_seed42.jsonl \
    --output_file pred_seed42.jsonl \
    --model gpt-4o \
    --batch_size 2 \
    --temperature 0 \
```
**Step 3: Calculate the accuracy of a single test**
```
python compute_accuracy.py pred_seed42.jsonl
```

**Three independent runs**
```
bash run_3runs_gpt4o.sh ../data/test_fewrel.json ../data/pid2name.json
```
This will run seeds 42/43/44 and report mean ± std.
