"""Equal-weight mean of the class probabilities of several frozen classifiers."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .common import write_json


def average_labels(members: Sequence[np.ndarray]) -> list[int]:
    if len({member.shape for member in members}) != 1 or not all(np.isfinite(m).all() for m in members):
        raise ValueError("members must share one shape and hold finite probabilities")
    mean = sum(member.astype(float) for member in members) / len(members)
    return [int(label) for label in mean.argmax(axis=1)]


def main(argv: Sequence[str] | None = None) -> None:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("members", type=Path, nargs="+", help="output directories of detector.predict")
    command.add_argument("--out", type=Path, required=True, help="prediction.json to write")
    args = command.parse_args(argv)
    ids = []
    for directory in args.members:
        with (directory / "prediction.json").open(encoding="utf-8") as stream:
            ids.append([row["id"] for row in json.load(stream)])
    if any(member != ids[0] for member in ids):
        raise ValueError("members must cover the same test ids in the same order")
    labels = average_labels([np.load(directory / "probabilities.npy") for directory in args.members])
    if len(labels) != len(ids[0]):
        raise ValueError("one probability row per test id is required")
    write_json(args.out, [{"id": key, "label": label} for key, label in zip(ids[0], labels)])


if __name__ == "__main__":
    main()
