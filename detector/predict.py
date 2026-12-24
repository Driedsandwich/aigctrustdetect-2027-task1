"""Score each test text on its own with one frozen, locally trained classifier.

Texts are read one at a time. Nothing is computed across test texts: no batching
over texts, no retrieval, no pseudo-labels, no threshold or prior adjustment.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from .common import read_records, text_field, write_json


def read_test_texts(path: Path) -> Iterator[tuple[str, str]]:
    """Yield (id, text) in file order and reject duplicate ids."""
    seen = set()
    for row in read_records(path):
        identifier = row.get("id")
        if type(identifier) not in (str, int):
            raise ValueError("test id must be a string or integer")
        key = str(identifier)
        if key in seen:
            raise ValueError(f"duplicate test id: {key}")
        seen.add(key)
        yield key, text_field(row, "text")


def main(argv: Sequence[str] | None = None) -> None:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--input", type=Path, required=True, help="official test JSON (id, text)")
    command.add_argument("--model", type=Path, required=True, help="the model/ directory written by train_encoder")
    command.add_argument("--out", type=Path, required=True, help="output directory")
    command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = command.parse_args(argv)

    from .train_encoder import EncoderModel, select_device

    model = EncoderModel.load(args.model, select_device(args.device))
    ids, probabilities = [], []
    for key, text in read_test_texts(args.input):
        ids.append(key)
        probabilities.append(model.predict_proba([text])[0])
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "probabilities.npy", np.stack(probabilities), allow_pickle=False)
    write_json(args.out / "prediction.json", [
        {"id": key, "label": int(row.argmax())} for key, row in zip(ids, probabilities)
    ])


if __name__ == "__main__":
    main()
