import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI


client = AsyncOpenAI()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FewRel prompt evaluation with Responses API.")
    parser.add_argument("--prompts_file", type=Path, required=True, help="Prompt JSONL file.")
    parser.add_argument("--output_file", type=Path, required=True, help="Prediction JSONL file.")
    parser.add_argument("--model", type=str, default=os.getenv("OPENAI_MODEL", "gpt-4o"), help="Model name.")
    parser.add_argument("--batch_size", type=int, default=int(os.getenv("BATCH_SIZE", "2")), help="Concurrent batch size.")
    parser.add_argument("--temperature", type=float, default=float(os.getenv("TEMPERATURE", "0")), help="Sampling temperature.")
    parser.add_argument("--max_output_tokens", type=int, default=24, help="Max output tokens.")
    parser.add_argument("--max_retries", type=int, default=5, help="Max retries per request.")
    return parser.parse_args()


def _clean(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    text = text.splitlines()[0].strip()
    text = text.strip().strip('"').strip("'").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def build_alias_map(candidates: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    alias_map: Dict[str, Dict[str, str]] = {}
    for c in candidates:
        rid = c["id"]
        name = c["name"]
        display = c["display"]
        aliases = {
            rid,
            name,
            display,
            name.lower(),
            rid.lower(),
            display.lower(),
            f"{name} ({rid})",
            f"{name.lower()} ({rid.lower()})",
        }
        for a in aliases:
            alias_map[_clean(a).lower()] = {"id": rid, "name": name, "display": display}
    return alias_map


def normalize_prediction(text: str, candidates: List[Dict[str, str]]) -> Dict[str, Optional[str]]:
    raw = _clean(text)
    raw_low = raw.lower()
    alias_map = build_alias_map(candidates)

    if raw_low in alias_map:
        return alias_map[raw_low]

    m = re.search(r"\bP\d+\b", raw, flags=re.IGNORECASE)
    if m:
        pid = m.group(0).upper()
        if pid.lower() in alias_map:
            return alias_map[pid.lower()]

    for alias, canon in alias_map.items():
        if alias and alias in raw_low:
            return canon

    return {"id": None, "name": None, "display": None}


async def request_with_retry(prompt: str, model: str, temperature: float, max_output_tokens: int, max_retries: int) -> str:
    delay = 1.0
    for attempt in range(max_retries):
        try:
            response = await client.responses.create(
                model=model,
                input=prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
            return response.output_text
        except Exception:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(delay)
            delay *= 2.0
    raise RuntimeError("Unreachable retry state.")


async def infer_one(item: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    raw = await request_with_retry(
        prompt=item["prompt"],
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        max_retries=args.max_retries,
    )
    pred = normalize_prediction(raw, item["candidate_relations"])
    ok = int(pred["id"] == item["gold_relation_id"])
    return {
        "episode_id": item["episode_id"],
        "seed": item.get("seed"),
        "model": args.model,
        "gold_relation_id": item["gold_relation_id"],
        "gold_relation_name": item.get("gold_relation_name"),
        "pred_relation_id": pred["id"],
        "pred_relation_name": pred["name"],
        "correct": ok,
        "raw_output": raw,
    }


async def main() -> None:
    args = parse_args()
    items = [json.loads(line) for line in args.prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    for i in range(0, len(items), args.batch_size):
        batch = items[i:i + args.batch_size]
        batch_results = await asyncio.gather(*(infer_one(x, args) for x in batch))
        results.extend(batch_results)
        done = len(results)
        acc = sum(r["correct"] for r in results) / done
        print(f"{done}/{len(items)} done | running acc = {acc:.4f}")

    with args.output_file.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    final_acc = sum(r["correct"] for r in results) / len(results)
    print(f"Final accuracy over {len(results)} episodes: {final_acc:.4f}")
    print(f"Saved predictions to: {args.output_file}")


if __name__ == "__main__":
    asyncio.run(main())
