import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from typing import List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize multiple FewRel evaluation runs.")
    parser.add_argument("prediction_files", nargs="+", type=Path, help="Prediction JSONL files from different runs.")
    return parser.parse_args()


def compute_accuracy(path: Path) -> float:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Empty prediction file: {path}")
    return sum(int(r["correct"]) for r in rows) / len(rows)


def main() -> None:
    args = parse_args()
    accs: List[float] = []
    for path in args.prediction_files:
        acc = compute_accuracy(path)
        accs.append(acc)
        print(f"{path.name}: {acc:.4f}")
    avg = mean(accs)
    std = stdev(accs) if len(accs) > 1 else 0.0
    print("-" * 40)
    print(f"Runs: {len(accs)}")
    print(f"Mean accuracy: {avg:.4f}")
    print(f"Std (sample): {std:.4f}")
    print(f"Report: {avg:.4f} ± {std:.4f}")


if __name__ == "__main__":
    main()
