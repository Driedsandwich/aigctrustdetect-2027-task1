"""Fold-0 validation scores of each member and of their equal-weight mean."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .common import LABELS


def f1_by_class(truth: np.ndarray, predicted: np.ndarray) -> list[float]:
    scores = []
    for label in LABELS:
        hits = ((truth == label) & (predicted == label)).sum()
        size = (truth == label).sum() + (predicted == label).sum()
        scores.append(float(2 * hits / size) if size else 0.0)
    return scores


def macro_f1(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(f1_by_class(truth, predicted)))


def main(argv: Sequence[str] | None = None) -> None:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("runs", type=Path, nargs="+", help="output directories of detector.train_encoder")
    args = command.parse_args(argv)
    rows, members = [], []
    for directory in args.runs:
        with (directory / "validation_rows.json").open(encoding="utf-8") as stream:
            rows.append([(row["id"], row["label"], row["language"]) for row in json.load(stream)])
        members.append(np.load(directory / "valid_probabilities.npy").astype(float))
    if any(member != rows[0] for member in rows):
        raise ValueError("runs must share one validation split")
    truth = np.array([label for _, label, _ in rows[0]])
    language = np.array([name for _, _, name in rows[0]])
    systems = {str(path): member for path, member in zip(args.runs, members)}
    if len(members) > 1:
        systems["mean"] = sum(members) / len(members)
    for name, probabilities in systems.items():
        predicted = probabilities.argmax(axis=1)
        print(f"{name}: macro-F1 {macro_f1(truth, predicted):.4f} "
              f"by class {[round(score, 4) for score in f1_by_class(truth, predicted)]}")
        for code in sorted(set(language)):
            mask = language == code
            print(f"  {code}: n={mask.sum()} macro-F1 {macro_f1(truth[mask], predicted[mask]):.4f}")


if __name__ == "__main__":
    main()
