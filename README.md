# AIGCTrustDetect 2027, Task 1: human-written, LLM-generated or LLM-refined?

Code and technical report behind the Phase 2 submission of team **unknowingsolver** to
[Task 1 of the AIGCTrustDetect @ COLING 2027 shared tasks](https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks/track1).
Given one text in one of eight languages, the system returns one label:
`0` human-written, `1` LLM-generated, `2` human-written then refined by an LLM.

The system is Qwen3-1.7B-Base fine-tuned with LoRA as a three-way classifier, trained twice with
different seeds. The class probabilities of the two models (called members below) are averaged with equal weight.

| System | Fold-0 validation macro-F1 | Phase 1 macro-F1 (Codabench) |
|---|---|---|
| Seed 42 | 0.9720 | 0.9410 |
| Seed 43 | 0.9741 | not submitted |
| **Mean of both (Phase 2 system)** | **0.9750** | **0.9454** |

Phase 1 returned scores for development. Phase 2 decides the ranking, and its scores are withheld until
submissions close, so they are not reported here.
The full description is in [technical_report.pdf](technical_report.pdf).

## Reproduce the prediction

You need Linux, Python 3.12, two CUDA GPUs with 15 GB of memory each for training (one is enough
for prediction), and about 25 GB of disk. We ran it on a Kaggle notebook with 2 x Tesla T4.
Run everything from the root of this repository.

```bash
# 1. Environment
python3.12 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0
pip install -r requirements.txt

# 2. Official data, downloaded from the organisers and checked by sha256
scripts/fetch_data.sh

# 3. Train both members (about 3.2 h each on 2 x T4, plus about 20 min of validation)
scripts/train.sh 42
scripts/train.sh 43

# 4. Score the Phase 2 test set text by text, then average
scripts/predict.sh            # writes runs/prediction.json

# Optional: the fold-0 table above
python -m detector.evaluate runs/seed42 runs/seed43
```

`environment/pip-freeze-linux-cuda.txt` lists every package version of the machine that made the
prediction. The trained weights are not distributed, so a rerun trains the models again. GPU arithmetic is
not fully deterministic: expect close scores, not an identical `prediction.json`.

## Data

This repository contains no competition data, no trained weights and no predictions.
Get the data from the organisers and follow their terms:

- [Official repository](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect)
- [Training data release (`train.json`)](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-training-v1)
- [Phase 2 test release (`testp2.json`)](https://github.com/NLP2CT/COLING-2027-Workshop-AIGCTrustDetect/releases/tag/task1-phase2-v1)

Training uses the official training file only. Test texts are never used for training, pseudo-labels or
threshold setting, and each text is scored on its own. The scores returned in Phase 1 were used to choose
between systems, as the rules allow; the report says where.

## Layout

| Path | What it does |
|---|---|
| `detector/common.py` | Reads the training file, builds group-disjoint folds, applies the training perturbations |
| `detector/train_encoder.py` | LoRA fine-tuning, three-window scoring, fold-0 validation |
| `detector/predict.py` | Scores a test file one text at a time with one member |
| `detector/ensemble.py` | Averages the members and writes `prediction.json` |
| `detector/evaluate.py` | Macro-F1 of each member and of the mean on the validation fold |
| `tests/` | Checks on synthetic text (`python -m pytest`) |
| `report/` | LaTeX source of the technical report |

The files in `detector/` are the ones we ran, cut down to the options this system uses. We checked the
shortened code against the original in two ways. On the full training file, both gave identical rows and folds.
On a tiny randomly initialised Qwen3 model trained for a few steps, both gave identical probabilities and labels.

## Licence

Code: [MIT](LICENSE). The base model,
[Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base), is released by its authors under Apache-2.0.
