import json
import os
from pathlib import Path

from openai import OpenAI

from run_eval_responses import load_prompts

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
PROMPTS_PATH = Path(os.getenv("PROMPTS_PATH", "prompts_seed42.jsonl"))
BATCH_INPUT = Path(os.getenv("BATCH_INPUT", "batch_requests.jsonl"))

items = load_prompts(PROMPTS_PATH)
with BATCH_INPUT.open("w", encoding="utf-8") as f:
    for item in items:
        req = {
            "custom_id": item["request_id"],
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": MODEL,
                "input": item["prompt"],
                "temperature": 0,
                "max_output_tokens": 24,
            },
        }
        f.write(json.dumps(req, ensure_ascii=False) + "\n")

client = OpenAI()
with BATCH_INPUT.open("rb") as f:
    uploaded = client.files.create(file=f, purpose="batch")
batch = client.batches.create(
    input_file_id=uploaded.id,
    endpoint="/v1/responses",
    completion_window="24h",
)
print("input_file_id:", uploaded.id)
print("batch_id:", batch.id)
print("status:", batch.status)
