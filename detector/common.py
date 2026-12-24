"""Data loading, group folds, and training-time perturbations for Task 1.

Only the official training file is read here. Every augmentation is derived
from an official training text; no external text is used.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import subprocess
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import regex

FOLDS = 5
TASK1_FIELDS = ("human_written_text", "llm_generated_text", "llm_refined_text")
TASK1_LANGS = ("ar", "ru", "zh", "en", "fr", "de", "pt", "es")
LABELS = (0, 1, 2)  # human-written, LLM-generated, LLM-refined

# Validation splits only. The inferred language is never a model input.
FUNCTION_WORDS = {
    "en": "the and of to in is for with that from by are was this as at on an be it",
    "fr": "le la les des une un et en dans pour avec sont est était du que ce ses sur",
    "de": "der die das den dem des und ist sind im ein eine einer für mit auf von zu",
    "pt": "o a os as um uma uns não de do da das dos em para com pelo pela são foi ao",
    "es": "el la los las un una unos y en del por con para que se son fue al sus su",
}
FUNCTION_WEIGHTS = {
    lang: {word: 1 / sum(word in words.split() for words in FUNCTION_WORDS.values())
           for word in vocabulary.split()}
    for lang, vocabulary in FUNCTION_WORDS.items()
}
SCRIPT = {
    name: regex.compile(r"[\p{L}&&\p{Script=" + script + r"}]", regex.V1)
    for name, script in (("ar", "Arabic"), ("ru", "Cyrillic"), ("zh", "Han"), ("latin", "Latin"))
}
WORDS = regex.compile(r"\p{L}[\p{L}\p{M}]*")
SENTENCE_BREAK = regex.compile(r"(?<=[.!?。！？؟…])(?=\s|\p{L})|\r?\n+")


@dataclass(frozen=True, slots=True)
class Row:
    id: str
    text: str
    label: int
    group_id: str
    fold: int
    language: str


def read_records(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError(f"{path}: expected a JSON array of objects")
    return records


def write_json(path: Path | str, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def md5_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8"), usedforsecurity=False).hexdigest()


def fold_of(key: str) -> int:
    return int(md5_text(key), 16) % FOLDS


def task1_language(human_text: str) -> str:
    counts = {lang: len(pattern.findall(human_text)) for lang, pattern in SCRIPT.items()}
    dominant = max(counts, key=counts.get)
    if counts[dominant] and dominant != "latin":
        return dominant
    words = Counter(WORDS.findall(human_text.casefold()))
    scores = {
        lang: sum(words[word] * weight for word, weight in weights.items())
        for lang, weights in FUNCTION_WEIGHTS.items()
    }
    return max(scores, key=scores.get)


def text_field(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{key}: expected a string")
    return value


def load_train(path: Path | str) -> list[Row]:
    """Expand each official training record into its three labelled texts."""
    rows = []
    ids = set()
    for record in read_records(path):
        key = text_field(record, "group_id")
        if key in ids:
            raise ValueError(f"duplicate training identifier: {key}")
        ids.add(key)
        language = task1_language(text_field(record, TASK1_FIELDS[0]))
        fold = fold_of(key)
        rows.extend(
            Row(f"{key}:{label}", text_field(record, field), label, key, fold, language)
            for label, field in enumerate(TASK1_FIELDS)
        )
    return rows


def split_fold(
    rows: Sequence[Row], fold: int = 0, *, holdout_lang: str | None = None,
) -> tuple[list[Row], list[Row]]:
    """Group-disjoint split; holdout_lang removes one language from training and validates on it."""
    if fold not in range(FOLDS):
        raise ValueError("fold must be between 0 and 4")
    train = [row for row in rows if row.fold != fold]
    valid = [row for row in rows if row.fold == fold]
    if holdout_lang is not None:
        train = [row for row in train if row.language != holdout_lang]
        valid = [row for row in valid if row.language == holdout_lang]
    if not train or not valid:
        raise ValueError("the requested split needs both training and validation rows")
    return train, valid


LOOKALIKES = {
    "a": "а", "c": "с", "e": "е", "i": "і", "o": "о", "p": "р", "x": "х", "y": "у",
    "A": "А", "E": "Е", "O": "О", "C": "С", "P": "Р", "X": "Х",
    "0": "０", "1": "１", "2": "２", "ا": "أ", "ي": "ى", "己": "已", "未": "末",
    "Α": "A", "Β": "B", "Ε": "E", "Ο": "O", "ο": "o", "ν": "v",
}
LOOKALIKES.update({target: source for source, target in tuple(LOOKALIKES.items())
                   if target not in LOOKALIKES})
PUNCT_VARIANTS = {
    ".": "．。", ",": "，、", "?": "？", "!": "！", ":": "：", ";": "；",
    '"': "“”＂", "'": "‘’＇", "。": "｡．", "，": ",、", "、": "､，", "؟": "?", "،": ",",
    ";": ";", "“": '"＂', "”": '"＂',
}


def sentences(text: str) -> list[str]:
    return [part for value in SENTENCE_BREAK.split(text) if (part := value.strip())]


def perturb_characters(text: str, rng: random.Random) -> str:
    result = list(text)
    maximum = int(len(text) * 0.05)
    if maximum == 0:
        return text
    target = round(len(text) * rng.uniform(0.02, 0.05))
    remaining = min(maximum, max(math.ceil(len(text) * 0.02), target))
    positions = list(range(len(text)))
    rng.shuffle(positions)
    used = set()
    for i in positions:
        if i in used:
            continue
        swap = (
            remaining >= 2 and i + 1 < len(text) and i + 1 not in used
            and text[i] != text[i + 1] and text[i].isalnum() and text[i + 1].isalnum()
        )
        similar = LOOKALIKES.get(text[i])
        if swap and (not similar or rng.random() < 0.5):
            result[i], result[i + 1] = result[i + 1], result[i]
            used.update((i, i + 1))
            remaining -= 2
        elif similar:
            result[i] = similar
            used.add(i)
            remaining -= 1
        if remaining == 0:
            break
    return "".join(result)


def perturbed_text(text: str, attack: str, seed: int, row_id: str = "") -> str:
    rng = random.Random(f"{seed}:{attack}:{row_id}")
    if attack == "characters":
        return perturb_characters(text, rng)
    if attack == "spacing_punctuation":
        def replace(match: regex.Match) -> str:
            value = match[0]
            if rng.random() >= 0.30:
                return value
            if value.isspace():
                return rng.choice(("", "  ", "\t", "\u00a0", "\u3000"))
            return rng.choice(PUNCT_VARIANTS[value])

        return PUNCT_OR_SPACE.sub(replace, text)
    if attack == "sentence_order":
        parts = sentences(text)
        if len(set(parts)) < 2:
            return text
        shuffled = rng.sample(parts, len(parts))
        if shuffled == parts:
            first_difference = next(i for i, part in enumerate(parts) if part != parts[0])
            shuffled[0], shuffled[first_difference] = shuffled[first_difference], shuffled[0]
        return " ".join(shuffled)
    raise ValueError(f"unknown perturbation: {attack}")


PUNCT_OR_SPACE = regex.compile(r"\s+|[" + regex.escape("".join(PUNCT_VARIANTS)) + "]")


def validation_index(rows: Sequence[Row]) -> list[dict]:
    return [{key: value for key, value in asdict(row).items() if key != "text"} for row in rows]


def record_environment(out: Path, arguments: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run.json", {
        "python": sys.version, "platform": platform.platform(),
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in arguments.items()},
    })
    for filename, command in {
        "pip-freeze.txt": [sys.executable, "-m", "pip", "freeze"],
        "nvidia-smi.txt": ["nvidia-smi"],
    }.items():
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)
            value = result.stdout + result.stderr
            if result.returncode:
                value = f"unavailable (exit {result.returncode})\n" + value
        except (OSError, subprocess.TimeoutExpired) as error:
            value = f"unavailable: {error}\n"
        (out / filename).write_text(value, encoding="utf-8")
