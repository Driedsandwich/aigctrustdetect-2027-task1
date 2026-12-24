#!/usr/bin/env bash
# Train one member. Usage: scripts/train.sh SEED   (the submission uses 42 and 43)
# Needs two CUDA GPUs with 15 GB each; about 3.2 hours on 2 x Tesla T4, plus validation.
set -euo pipefail
seed=${1:?usage: scripts/train.sh SEED}
python -m detector.train_encoder \
  --train data/train.json --out "runs/seed$seed" --seed "$seed" --fold 0 \
  --model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 \
  --lora 16 --lr 2e-4 --warmup 0.06 --decay --augment 0.5 \
  --max_len 256 --epochs 3 --max_steps 2200 --bs 16 --grad_accum 2 --eval_bs 32 \
  --device cuda --gpus 2 --fp16 --gradient_checkpointing
