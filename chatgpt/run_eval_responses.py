import argparse
import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI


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


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if not items or "query_id" not in items[0]:
        raise ValueError("Expected prompts with per-query IDs.")
    n, way = items[0]["n_episodes"], items[0]["way"]
    if n < 1 or way not in (3, 5, 7, 9) or len(items) != n * way:
        raise ValueError(f"Expected {n * way} queries, found {len(items)}.")
    if len({item["request_id"] for item in items}) != len(items):
        raise ValueError("Duplicate request ID.")
    keys = ("dataset", "seed", "n_episodes", "way")
    for eid in range(n):
        group = items[eid * way:(eid + 1) * way]
        candidates = group[0]["candidate_relations"]
        ids = {c["id"] for c in candidates}
        if len(ids) != way or {row["gold_relation_id"] for row in group} != ids:
            raise ValueError(f"Invalid query classes in episode {eid}.")
        for qid, row in enumerate(group):
            if (any(row[k] != items[0][k] for k in keys)
                    or row["episode_id"] != eid or row["query_id"] != qid
                    or row["candidate_relations"] != candidates):
                raise ValueError(f"Inconsistent prompt in episode {eid}, query {qid}.")
    return items


async def request_with_retry(client: AsyncOpenAI, prompt: str, model: str, temperature: float,
                             max_output_tokens: int, max_retries: int) -> str:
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


async def infer_one(client: AsyncOpenAI, item: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    raw = await request_with_retry(
        client=client,
        prompt=item["prompt"],
        model=args.model,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        max_retries=args.max_retries,
    )
    pred = normalize_prediction(raw, item["candidate_relations"])
    ok = int(pred["id"] == item["gold_relation_id"])
    return {
        "dataset": item["dataset"],
        "n_episodes": item["n_episodes"],
        "way": item["way"],
        "episode_id": item["episode_id"],
        "query_id": item["query_id"],
        "request_id": item["request_id"],
        "prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(),
        "max_output_tokens": args.max_output_tokens,
        "seed": item["seed"],
        "model": args.model,
        "temperature": args.temperature,
        "gold_relation_id": item["gold_relation_id"],
        "gold_relation_name": item.get("gold_relation_name"),
        "pred_relation_id": pred["id"],
        "pred_relation_name": pred["name"],
        "correct": ok,
        "raw_output": raw,
    }


async def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.max_retries < 1:
        raise ValueError("Batch size and retry count must be positive.")
    items = load_prompts(args.prompts_file)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    correct = done = 0
    if args.output_file.exists():
        with args.output_file.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if done >= len(items) or not line.endswith("\n"):
                    raise ValueError("Invalid prediction file.")
                item = items[done]
                keys = ("dataset", "n_episodes", "way", "seed", "episode_id", "query_id", "request_id", "gold_relation_id")
                if (any(row.get(k) != item[k] for k in keys)
                        or row.get("prompt_sha256") != hashlib.sha256(item["prompt"].encode()).hexdigest()
                        or row.get("model") != args.model or row.get("temperature") != args.temperature
                        or row.get("max_output_tokens") != args.max_output_tokens):
                    raise ValueError(f"Incompatible predictions in {args.output_file}.")
                correct += row["correct"]
                done += 1
    if done == len(items):
        print(f"Final accuracy over {done} queries: {correct / done:.4f}")
        return
    async with AsyncOpenAI() as client:
        with args.output_file.open("a", encoding="utf-8") as f:
            for i in range(done, len(items), args.batch_size):
                batch = items[i:i + args.batch_size]
                results = await asyncio.gather(*(infer_one(client, x, args) for x in batch))
                for row in results:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    correct += row["correct"]
                f.flush()
                done += len(results)
                print(f"{done}/{len(items)} done | running acc = {correct / done:.4f}")

    print(f"Final accuracy over {done} queries: {correct / done:.4f}")
    print(f"Saved predictions to: {args.output_file}")


if __name__ == "__main__":
    asyncio.run(main())
