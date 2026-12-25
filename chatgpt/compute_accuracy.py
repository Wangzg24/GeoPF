import argparse
import json
from collections import defaultdict


def read_run(path):
    config = None
    queries = defaultdict(set)
    labels = defaultdict(set)
    correct = total = 0
    with open(path, encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            loc = f"{path}:{line_no}"
            try:
                row = json.loads(line)
                dataset, model, seed = row["dataset"], row["model"], row["seed"]
                n, way = row["n_episodes"], row["way"]
                temperature, max_output_tokens = row["temperature"], row["max_output_tokens"]
                e, q = row["episode_id"], row["query_id"]
                gold, pred, flag = row["gold_relation_id"], row["pred_relation_id"], row["correct"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{loc}: invalid record: {exc}") from exc
            if not all(isinstance(x, str) and x.strip() for x in (dataset, model)):
                raise ValueError(f"{loc}: invalid dataset or model")
            if not all(type(x) is int for x in (seed, n, way, e, q)) or not (0 <= e < n and 0 <= q < way):
                raise ValueError(f"{loc}: invalid run dimensions or indices")
            run = (dataset, model, n, way, temperature, max_output_tokens, seed)
            if config is None:
                config = run
            elif config != run:
                raise ValueError(f"{loc}: inconsistent run metadata")
            if not valid_id(gold) or (pred is not None and not valid_id(pred)):
                raise ValueError(f"{loc}: invalid relation ID")
            if q in queries[e] or gold in labels[e]:
                raise ValueError(f"{loc}: duplicate query or gold relation in episode {e}")
            if type(flag) not in (int, bool) or flag not in (0, 1) or flag != (pred == gold):
                raise ValueError(f"{loc}: inconsistent correct flag")
            queries[e].add(q)
            labels[e].add(gold)
            correct += flag
            total += 1
    if config is None:
        raise ValueError(f"{path}: empty predictions")
    if total != n * way:
        raise ValueError(f"{path}: expected {n * way} queries, found {total}")
    return config[:-1], seed, correct, total


def valid_id(value):
    return type(value) is int or (isinstance(value, str) and bool(value.strip()))


def print_score(seed, correct, total):
    print(f"Seed {seed}: {correct}/{total} ({correct / total:.2%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction_file", nargs="?", default="predictions.jsonl")
    args = parser.parse_args()
    try:
        _, seed, correct, total = read_run(args.prediction_file)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print_score(seed, correct, total)
