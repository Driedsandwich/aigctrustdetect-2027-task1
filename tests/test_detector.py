"""Checks on synthetic text. No official data and no model download."""

import json
import random

import numpy as np
import pytest

from detector import common, ensemble, evaluate
from detector.predict import read_test_texts
from detector.train_encoder import TRAIN_PERTURBATIONS, TokenWindows, learning_rate_factor


class StubTokenizer:
    model_max_length = 100000

    def num_special_tokens_to_add(self, pair):
        return 0


@pytest.fixture
def train_file(tmp_path):
    records = [{
        "group_id": f"g{i}",
        "human_written_text": f"The river and the hills of valley {i} are quiet. People walk to the bridge.",
        "llm_generated_text": f"Valley {i} offers a serene landscape. Visitors enjoy the bridge.",
        "llm_refined_text": f"The river and hills of valley {i} are quiet; people walk to the bridge.",
    } for i in range(60)]
    path = tmp_path / "train.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def test_groups_never_cross_the_split(train_file):
    rows = common.load_train(train_file)
    assert len(rows) == 180 and {row.language for row in rows} == {"en"}
    train, valid = common.split_fold(rows, 0)
    assert len(train) + len(valid) == 180
    assert not {row.group_id for row in train} & {row.group_id for row in valid}
    with pytest.raises(ValueError):
        common.split_fold(rows, 0, holdout_lang="en")


@pytest.mark.parametrize("kind", TRAIN_PERTURBATIONS)
def test_perturbations_are_seeded_and_change_text(kind):
    text = "One small stone, two rivers. Three hills; four roads! Five birds sing: again and again. " * 3
    first = common.perturbed_text(text, kind, 1, "row")
    assert first == common.perturbed_text(text, kind, 1, "row") != text


def test_windows():
    windows = TokenWindows(StubTokenizer(), 256)
    ids = list(range(1000))
    assert [w[0] for w in windows.inference_windows(ids)] == [0, 372, 744]
    assert windows.inference_windows(ids[:256]) == [ids[:256]]
    rng = random.Random(0)
    lengths = [len(windows.training_window(ids, rng)) for _ in range(500)]
    assert min(lengths) >= 128 and max(lengths) <= 256


def test_learning_rate_schedule():
    factors = [learning_rate_factor(step, 100, 0.06, True) for step in range(100)]
    assert factors[5] == 1.0 and factors[0] == pytest.approx(1 / 6)
    assert factors[6] == 1.0 and factors[-1] == pytest.approx(1 / 94)


def test_ensemble_is_the_equal_weight_mean():
    a = np.array([[0.6, 0.4, 0.0], [0.5, 0.3, 0.2]])
    b = np.array([[0.1, 0.8, 0.1], [0.5, 0.3, 0.2]])
    assert ensemble.average_labels([a, b]) == [1, 0]
    with pytest.raises(ValueError):
        ensemble.average_labels([a, b[:1]])


def test_macro_f1():
    truth, predicted = np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 1, 1, 2, 0])
    assert evaluate.f1_by_class(truth, predicted) == pytest.approx([0.5, 0.8, 2 / 3])


def test_duplicate_test_ids_are_rejected(tmp_path):
    path = tmp_path / "test.json"
    path.write_text(json.dumps([{"id": 1, "text": "a"}, {"id": "1", "text": "b"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        list(read_test_texts(path))
