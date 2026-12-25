import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample FewRel episodes and build GPT prompts with id->label mapping.")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to FewRel-style test json.")
    parser.add_argument("--label_map", type=Path, required=True, help="Path to relation id -> label name json.")
    parser.add_argument("--n_episodes", type=int, default=2000, help="Number of episodes.")
    parser.add_argument("--way", type=int, choices=(3, 5, 7, 9), default=5, help="Number of candidate relations per episode.")
    parser.add_argument("--shot", type=int, default=1, choices=(1,), help="Number of support examples per relation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--episodes_out", type=Path, required=True, help="Output JSONL for sampled episodes.")
    parser.add_argument("--prompts_out", type=Path, required=True, help="Output JSONL for prompts.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_dataset(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    data = load_json(path)
    if not isinstance(data, dict) or not data:
        raise ValueError("Dataset must be a non-empty dict mapping relation_id -> examples.")
    return data


def load_label_map(path: Path) -> Dict[str, Dict[str, str]]:
    raw = load_json(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Label map must be a non-empty dict mapping relation_id -> label info.")
    out: Dict[str, Dict[str, str]] = {}
    for rid, val in raw.items():
        if isinstance(val, list) and val:
            name = str(val[0]).strip()
            desc = str(val[1]).strip() if len(val) > 1 else ""
        elif isinstance(val, str):
            name, desc = val.strip(), ""
        else:
            name, desc = rid, ""
        out[rid] = {
            "id": rid,
            "name": name if name else rid,
            "desc": desc,
            "display": f"{name} ({rid})" if name and name != rid else rid,
        }
    return out


def get_first_span(pos_field: Any) -> List[int]:
    if not isinstance(pos_field, list) or not pos_field:
        raise ValueError(f"Invalid position field: {pos_field!r}")
    first = pos_field[0]
    if isinstance(first, list):
        return list(first)
    raise ValueError(f"Unexpected position format: {pos_field!r}")


def mark_entities(tokens: List[str], h_pos: List[int], t_pos: List[int]) -> str:
    h_start, h_end = min(h_pos), max(h_pos)
    t_start, t_end = min(t_pos), max(t_pos)
    markers: Dict[int, List[str]] = {}
    markers.setdefault(h_start, []).append("[HEAD]")
    markers.setdefault(h_end + 1, []).append("[/HEAD]")
    markers.setdefault(t_start, []).append("[TAIL]")
    markers.setdefault(t_end + 1, []).append("[/TAIL]")

    out: List[str] = []
    for i in range(len(tokens) + 1):
        if i in markers:
            out.extend(markers[i])
        if i < len(tokens):
            out.append(tokens[i])
    return " ".join(out)


def format_example(example: Dict[str, Any]) -> Dict[str, str]:
    tokens = example["tokens"]
    head_name = example["h"][0]
    tail_name = example["t"][0]
    h_pos = get_first_span(example["h"][2])
    t_pos = get_first_span(example["t"][2])
    sentence = mark_entities(tokens, h_pos, t_pos)
    return {"sentence": sentence, "head": head_name, "tail": tail_name}


def build_prompt(episode: Dict[str, Any], query: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"You are given {len(episode['supports'])} support examples, each corresponding to a different relation.")
    lines.append("")
    for i, support in enumerate(episode["supports"], start=1):
        lines.append(f"Support {i}:")
        lines.append(f"Sentence: {support['sentence']}")
        lines.append(f"Head entity: {support['head']}")
        lines.append(f"Tail entity: {support['tail']}")
        lines.append(f"Relation: {support['relation_display']}")
        lines.append("")
    lines.append("Query:")
    lines.append(f"Sentence: {query['sentence']}")
    lines.append(f"Head entity: {query['head']}")
    lines.append(f"Tail entity: {query['tail']}")
    lines.append("")
    lines.append("Choose exactly one relation from the following candidate list:")
    for cand in episode["candidate_relations"]:
        lines.append(f"- {cand['display']}")
    lines.append("")
    lines.append("Answer with the relation name or relation id only.")
    return "\n".join(lines)


def sample_episode(data: Dict[str, List[Dict[str, Any]]], label_map: Dict[str, Dict[str, str]],
                   way: int, episode_id: int, rng: random.Random) -> Dict[str, Any]:
    relation_ids = rng.sample(list(data.keys()), way)
    supports, queries, candidates = [], [], []

    for rid in relation_ids:
        examples = data[rid]
        rel = label_map.get(rid, {"id": rid, "name": rid, "desc": "", "display": rid})
        candidates.append(rel)
        idx_support, idx_query = rng.sample(range(len(examples)), 2)
        fields = {
            "relation_id": rid,
            "relation_name": rel["name"],
            "relation_display": rel["display"],
        }
        supports.append({**fields, "index": idx_support, **format_example(examples[idx_support])})
        queries.append({**fields, "index": idx_query, **format_example(examples[idx_query])})

    rng.shuffle(queries)
    return {
        "episode_id": episode_id,
        "relation_ids": relation_ids,
        "candidate_relations": candidates,
        "supports": supports,
        "queries": queries,
    }


def main() -> None:
    args = parse_args()
    data = load_dataset(args.dataset)
    label_map = load_label_map(args.label_map)
    rng = random.Random(args.seed)
    if args.n_episodes < 1 or len(data) < args.way:
        raise ValueError("Invalid episode count or insufficient relations.")
    for rid, examples in data.items():
        if len(examples) < 2:
            raise ValueError(f"Relation {rid} has fewer than two examples.")

    meta = {
        "dataset": args.dataset.stem,
        "seed": args.seed,
        "way": args.way,
        "n_episodes": args.n_episodes,
    }
    args.episodes_out.parent.mkdir(parents=True, exist_ok=True)
    args.prompts_out.parent.mkdir(parents=True, exist_ok=True)

    with args.episodes_out.open("w", encoding="utf-8") as fe, args.prompts_out.open("w", encoding="utf-8") as fp:
        for eid in range(args.n_episodes):
            episode = sample_episode(data, label_map, args.way, eid, rng)
            fe.write(json.dumps({**meta, **episode}, ensure_ascii=False) + "\n")
            for qid, query in enumerate(episode["queries"]):
                prompt_record = {
                    **meta,
                    "episode_id": eid,
                    "query_id": qid,
                    "request_id": f"{args.dataset.stem}-{args.way}-{args.seed}-{eid}-{qid}",
                    "gold_relation_id": query["relation_id"],
                    "gold_relation_name": query["relation_name"],
                    "candidate_relations": episode["candidate_relations"],
                    "prompt": build_prompt(episode, query),
                }
                fp.write(json.dumps(prompt_record, ensure_ascii=False) + "\n")

    print(f"Saved {args.n_episodes} episodes to: {args.episodes_out}")
    print(f"Saved {args.n_episodes * args.way} prompts to: {args.prompts_out}")


if __name__ == "__main__":
    main()
