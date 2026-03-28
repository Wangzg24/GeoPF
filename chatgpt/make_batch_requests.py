import json
import os
from pathlib import Path
from openai import OpenAI

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
PROMPTS_PATH = Path(os.getenv("PROMPTS_PATH", "prompts_5way_1shot_1000.jsonl"))
BATCH_INPUT = Path(os.getenv("BATCH_INPUT", "batch_requests.jsonl"))

client = OpenAI()
items = [json.loads(line) for line in PROMPTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

with BATCH_INPUT.open("w", encoding="utf-8") as f:
    for item in items:
        req = {
            "custom_id": str(item["episode_id"]),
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

uploaded = client.files.create(file=open(BATCH_INPUT, "rb"), purpose="batch")
batch = client.batches.create(
    input_file_id=uploaded.id,
    endpoint="/v1/responses",
    completion_window="24h",
)
print("input_file_id:", uploaded.id)
print("batch_id:", batch.id)
print("status:", batch.status)
