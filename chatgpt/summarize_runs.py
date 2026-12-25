import argparse
from statistics import mean, stdev

from compute_accuracy import print_score, read_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction_files", nargs=3)
    args = parser.parse_args()
    try:
        runs = [read_run(path) for path in args.prediction_files]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if len({config for config, *_ in runs}) != 1:
        parser.error("Evaluation settings must match across runs")
    if len({seed for _, seed, _, _ in runs}) != 3:
        parser.error("Expected three distinct seeds")
    scores = []
    for _, seed, correct, total in runs:
        print_score(seed, correct, total)
        scores.append(100 * correct / total)
    print(f"Accuracy (mean ± SD): {mean(scores):.2f} ± {stdev(scores):.2f}%")
