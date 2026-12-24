"""Fine-tune a sequence classifier on the official Task 1 training data."""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from array import array
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

from .common import (
    LABELS, TASK1_LANGS, Row, load_train, perturbed_text, record_environment, split_fold,
    validation_index, write_json,
)

LOGGER = logging.getLogger(__name__)
TOKENIZE_BATCH = 128
TRAIN_PERTURBATIONS = ("characters", "spacing_punctuation", "sentence_order")


class TokenWindows:
    def __init__(self, tokenizer, max_len: int):
        self.tokenizer = tokenizer
        limit = min(max_len, tokenizer.model_max_length)
        self.capacity = limit - tokenizer.num_special_tokens_to_add(pair=False)
        if self.capacity < 1:
            raise ValueError("max_len must leave room for at least one content token")

    def tokenize(self, texts: Sequence[str]) -> list[array]:
        result = []
        for start in range(0, len(texts), TOKENIZE_BATCH):
            batch = self.tokenizer(
                list(texts[start:start + TOKENIZE_BATCH]), add_special_tokens=False,
                truncation=False, verbose=False, return_attention_mask=False, return_token_type_ids=False,
            )
            result.extend(array("I", ids) for ids in batch["input_ids"])
        return result

    def training_window(self, ids: Sequence[int], rng: random.Random) -> Sequence[int]:
        upper = min(len(ids), self.capacity)
        length = rng.randint(min(128, upper), upper)
        start = rng.randint(0, len(ids) - length)
        return ids[start:start + length]

    def inference_windows(self, ids: Sequence[int]) -> list[Sequence[int]]:
        last = len(ids) - self.capacity
        if last <= 0:
            return [ids]
        starts = (0, last // 2, last)
        return [ids[start:start + self.capacity] for start in starts]

    def tensor_batch(self, windows: Sequence[Sequence[int]], device: torch.device) -> dict:
        features = [
            self.tokenizer.prepare_for_model(
                list(ids), add_special_tokens=True, return_attention_mask=False, verbose=False,
            )
            for ids in windows
        ]
        padded = self.tokenizer.pad(features, padding=True, return_attention_mask=True, return_tensors="pt")
        return {name: value.to(device) for name, value in padded.items()}


class EncoderModel:
    def __init__(self, model, windows: TokenWindows, device: torch.device,
                 *, eval_bs: int = 24, fp16: bool = False):
        self.model = model
        self.windows = windows
        self.device = device
        self.eval_bs = eval_bs
        self.fp16 = fp16

    @torch.inference_mode()
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        self.model.eval()
        result = np.empty((len(texts), len(LABELS)), dtype=np.float32)
        for begin in range(0, len(texts), TOKENIZE_BATCH):
            tokens = self.windows.tokenize(texts[begin:begin + TOKENIZE_BATCH])
            windows_by_text = [self.windows.inference_windows(ids) for ids in tokens]
            packed = [window for windows in windows_by_text for window in windows]
            probabilities = []
            for start in range(0, len(packed), self.eval_bs):
                batch = self.windows.tensor_batch(packed[start:start + self.eval_bs], self.device)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
                    logits = self.model(**batch).logits
                probabilities.append(logits.float().softmax(dim=-1).cpu().numpy())
            window_probs = np.concatenate(probabilities)
            offset = 0
            for i, windows in enumerate(windows_by_text, begin):
                end = offset + len(windows)
                result[i] = window_probs[offset:end].mean(axis=0)
                offset = end
        return result

    @classmethod
    def load(cls, directory: Path, device: torch.device) -> EncoderModel:
        with (directory / "encoder.json").open(encoding="utf-8") as stream:
            state = json.load(stream)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        tokenizer.padding_side = "right"
        model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.float16 if state.get("fp16") and device.type == "cuda" else torch.float32,
        ).to(device)
        if model.config.num_labels != len(LABELS):
            raise ValueError("encoder metadata and classifier label count disagree")
        return cls(model, TokenWindows(tokenizer, state["max_len"]), device)


def learning_rate_factor(step: int, total: int, warmup: float, decay: bool) -> float:
    """Linear warmup over the first share of updates, then constant or linear decay to zero."""
    ramp = round(total * warmup)
    if step < ramp:
        return (step + 1) / ramp
    return max(0.0, (total - step) / max(1, total - ramp)) if decay else 1.0


def fit(
    model: nn.Module, windows: TokenWindows, rows: Sequence[Row],
    args: argparse.Namespace, device: torch.device,
) -> int:
    tokens = windows.tokenize([row.text for row in rows])
    targets = torch.tensor([row.label for row in rows], device=device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=args.fp16)
    rng = random.Random(args.seed)
    step = 0
    total = args.epochs * -(-len(rows) // (args.bs * args.grad_accum))
    total = min(total, args.max_steps) if args.max_steps is not None else total
    started = time.monotonic()
    model.train()
    for epoch in range(args.epochs):
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        update_size = args.bs * args.grad_accum
        for start in range(0, len(indices), update_size):
            update = indices[start:start + update_size]
            for group in optimizer.param_groups:
                group["lr"] = args.lr * learning_rate_factor(step, total, args.warmup, args.decay)
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(update), args.bs):
                members = update[offset:offset + args.bs]
                sources = [tokens[index] for index in members]
                if args.augment:
                    for place, index in enumerate(members):
                        if rng.random() < args.augment:
                            changed = perturbed_text(rows[index].text, rng.choice(TRAIN_PERTURBATIONS),
                                                    rng.getrandbits(32), f"train:{rows[index].id}")
                            sources[place] = windows.tokenize([changed])[0]
                crops = [windows.training_window(ids, rng) for ids in sources]
                batch = windows.tensor_batch(crops, device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=args.fp16):
                    logits = model(**batch).logits
                    loss = nn.functional.cross_entropy(logits, targets[members], reduction="sum") / len(update)
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(parameters, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step == 1 or step % 50 == 0:
                LOGGER.info("epoch %d, update %d, %.1f s elapsed", epoch + 1, step, time.monotonic() - started)
            if args.max_steps is not None and step >= args.max_steps:
                return step
    return step


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--train", type=Path, required=True, help="official Task 1 training JSON")
    command.add_argument("--model", required=True)
    command.add_argument("--revision", help="pin the pretrained checkpoint to a Hub commit")
    command.add_argument("--fold", type=int, choices=range(5), default=0)
    command.add_argument("--holdout_lang", choices=TASK1_LANGS)
    command.add_argument("--max_len", type=int, default=512)
    command.add_argument("--epochs", type=int, default=1)
    command.add_argument("--lr", type=float, default=2e-5)
    command.add_argument("--bs", type=int, default=8, help="total training microbatch across GPUs")
    command.add_argument("--grad_accum", type=int, default=2)
    command.add_argument("--eval_bs", type=int, default=24, help="inference windows per batch across GPUs")
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--fp16", action="store_true")
    command.add_argument("--gradient_checkpointing", action="store_true")
    command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    command.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    command.add_argument("--augment", type=float, default=0.0,
                         help="share of training texts perturbed on the fly (official training data only)")
    command.add_argument("--warmup", type=float, default=0.0, help="share of updates used for linear warmup")
    command.add_argument("--decay", action="store_true", help="decay the learning rate linearly to zero")
    command.add_argument("--lora", type=int, default=0, help="LoRA rank; 0 fine-tunes every weight")
    command.add_argument("--max_steps", type=int, help="cap on optimizer updates")
    command.add_argument("--save_weights", action=argparse.BooleanOptionalAction, default=True)
    return command


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return torch.device(requested)


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not 0 <= args.augment <= 1 or not 0 <= args.warmup < 1 or args.lora < 0:
        raise ValueError("augment and warmup are shares and lora is a rank")
    if not 1 <= args.max_len <= 2048:
        raise ValueError("max_len must be between 1 and 2048")
    if (min(args.bs, args.eval_bs, args.grad_accum, args.epochs) < 1
            or (args.max_steps is not None and args.max_steps < 1)
            or not 0 <= args.seed < 2**32 or not 0 < args.lr < float("inf")):
        raise ValueError("invalid optimizer, batching, or seed settings")

    device = select_device(args.device)
    if args.fp16 and device.type != "cuda":
        raise ValueError("fp16 is supported on CUDA only")
    if args.gpus == 2 and (device.type != "cuda" or torch.cuda.device_count() < 2):
        raise ValueError("--gpus 2 requires two visible CUDA devices")
    if args.bs < args.gpus or args.eval_bs < args.gpus:
        raise ValueError("training and inference batch sizes must cover the requested GPUs")

    set_seed(args.seed)
    train, valid = split_fold(
        load_train(args.train), args.fold, holdout_lang=args.holdout_lang,
    )
    if set(row.label for row in train) != set(LABELS):
        raise ValueError("the training fold must contain every label")
    record_environment(args.out, {**vars(args), "resolved_device": device.type})
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.padding_side = "right"
    windows = TokenWindows(tokenizer, args.max_len)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=len(LABELS),
        ignore_mismatched_sizes=True, use_safetensors=True,
        torch_dtype=torch.float16 if args.lora and args.fp16 else torch.float32,
    ).to(device)
    if base_model.config.pad_token_id is None:
        base_model.config.pad_token_id = tokenizer.pad_token_id
    if args.lora:
        from peft import LoraConfig, get_peft_model

        base_model = get_peft_model(base_model, LoraConfig(
            task_type="SEQ_CLS", r=args.lora, lora_alpha=2 * args.lora, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ))
        for parameter in base_model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
        base_model.print_trainable_parameters()
    if args.gradient_checkpointing:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = nn.DataParallel(base_model, device_ids=[0, 1]) if args.gpus == 2 else base_model
    LOGGER.info("training rows: %d; validation rows: %d", len(train), len(valid))
    started = time.monotonic()
    steps = fit(model, windows, train, args, device)
    training_seconds = time.monotonic() - started

    if args.save_weights:
        directory = args.out / "model"
        if args.lora:
            base_model = base_model.merge_and_unload()
            if args.fp16:
                base_model = base_model.half()
            model = nn.DataParallel(base_model, device_ids=[0, 1]) if args.gpus == 2 else base_model
        base_model.save_pretrained(directory, safe_serialization=True)
        tokenizer.save_pretrained(directory)
        write_json(directory / "encoder.json", {
            "max_len": args.max_len, "fp16": bool(args.lora and args.fp16),
        })

    LOGGER.info("validation")
    started = time.monotonic()
    predictor = EncoderModel(model, windows, device, eval_bs=args.eval_bs, fp16=args.fp16)
    probabilities = predictor.predict_proba([row.text for row in valid])
    np.save(args.out / "valid_probabilities.npy", probabilities, allow_pickle=False)
    write_json(args.out / "validation_rows.json", validation_index(valid))
    write_json(args.out / "timing.json", {
        "optimizer_updates": steps, "training_seconds": training_seconds,
        "validation_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    main()
