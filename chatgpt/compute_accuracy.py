import json
import sys
from pathlib import Path

pred_path = Path(sys.argv[1] if len(sys.argv) > 1 else "predictions.jsonl")
rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
acc = sum(int(r["correct"]) for r in rows) / len(rows)
print(f"episodes={len(rows)}")
print(f"accuracy={acc:.6f}")
