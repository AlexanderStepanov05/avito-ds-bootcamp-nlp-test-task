"""Fine-tune a Transformer ranker over buyer price spans."""

import argparse
import csv
import hashlib
import json
import random
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from baseline import (
    FOLDS,
    SEED,
    clean_indices,
    decode,
    dialogue_keys,
    groups,
    is_price,
    load_chats,
    report,
    score,
    threshold_for,
    write_answer,
)
from candidates import candidates, mask_placeholders, surface
from eda import NO_PRICE, Chat
from features import CandidateSpan
from sklearn.model_selection import StratifiedGroupKFold


MODEL = "DeepPavlov/rubert-base-cased-conversational"
REVISION = "adcef1f96fcd01a251690eb44bfd11d8e2a093dc"


@dataclass
class Examples:
    texts: list[str]
    spellings: list[str]
    offsets: list[int]
    labels: list[int]
    weights: list[float]


def marked_text(chat: Chat, span: CandidateSpan, *, roberta: bool = False) -> str:
    turn, start, end = span.turn, span.start, span.end
    clean = mask_placeholders(chat.messages[turn][1])
    price = clean[start:end]
    left = clean[max(0, start - 100):start]
    right = clean[end:end + 100]
    opening, closing, separator = ("«", "»", " </s> ") if roberta else ("[unused1]", "[unused2]", " [SEP] ")
    parts = [f"{chat.vertical} Покупатель: {left} {opening} {price} {closing} {right}"]
    # Keep the scored mention first when truncating a long conversation.
    for offset in (-1, 1, -2, 2):
        index = turn + offset
        if 0 <= index < len(chat.messages):
            seller, text = chat.messages[index]
            role = "Продавец" if seller else "Покупатель"
            position = "До" if offset < 0 else "После"
            context = mask_placeholders(text)
            excerpt = context[:155] if offset > 0 else context[-155:]
            parts.append(f"{position}, {role}: {excerpt}")
    return separator.join(parts)


def build_examples(chats: list[Chat], training: bool = False, *, roberta: bool = False) -> Examples:
    rows = Examples([], [], [0], [], [])
    for chat in chats:
        spans = candidates(chat)
        spellings = [surface(chat, span) for span in spans]
        labels = [int(text == chat.target) for text in spellings]
        positives = sum(labels)
        if training and chat.target != NO_PRICE and not positives:
            rows.offsets.append(len(rows.texts))
            continue
        if spans:
            negative_weight = 1 / sqrt(len(spans))
            rows.texts.extend(marked_text(chat, span, roberta=roberta) for span in spans)
            rows.spellings.extend(spellings)
            rows.labels.extend(labels)
            rows.weights.extend(1 / positives if label else negative_weight for label in labels)
        rows.offsets.append(len(rows.texts))
    return rows


class EncodedCandidates(Dataset):
    def __init__(self, examples: Examples, tokenizer, max_length: int, training: bool):
        self.encoded = tokenizer(examples.texts, truncation=True, max_length=max_length) if examples.texts else {}
        self.size = len(examples.texts)
        self.labels = examples.labels if training else None
        self.weights = examples.weights if training else None

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        row = {key: values[index] for key, values in self.encoded.items()}
        if self.labels is not None:
            row["target_label"] = self.labels[index]
            row["target_weight"] = self.weights[index]
        return row


class LengthBatches:
    def __init__(self, lengths: list[int], batch_size: int):
        self.buckets = defaultdict(list)
        self.batch_size = batch_size
        for index, length in enumerate(lengths):
            self.buckets[(length - 1) // 24].append(index)

    def __len__(self) -> int:
        return sum(ceil(len(bucket) / self.batch_size) for bucket in self.buckets.values())

    def __iter__(self):
        batches = []
        for bucket in self.buckets.values():
            order = random.sample(bucket, len(bucket))
            batches.extend(order[start:start + self.batch_size] for start in range(0, len(order), self.batch_size))
        random.shuffle(batches)
        yield from batches


def loader(examples, tokenizer, max_length, batch_size, device, *, training=False):
    dataset = EncodedCandidates(examples, tokenizer, max_length, training)

    def collate(examples):
        if training:
            labels = torch.tensor([row.pop("target_label") for row in examples], dtype=torch.long)
            weights = torch.tensor([row.pop("target_weight") for row in examples], dtype=torch.float32)
        packed = tokenizer.pad(examples, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        if training:
            packed["labels"] = labels
            packed["weights"] = weights
        return packed

    options = dict(pin_memory=device.type == "cuda", collate_fn=collate)
    if training:
        lengths = [len(tokens) for tokens in dataset.encoded.get("input_ids", [])]
        return DataLoader(dataset, batch_sampler=LengthBatches(lengths, batch_size), **options)
    return DataLoader(dataset, batch_size=batch_size, **options)


def move(batch, device):
    return {key: value.to(device, non_blocking=device.type == "cuda") for key, value in batch.items()}


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Attach a GPU to the Kaggle notebook.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable.")
    return torch.device(requested)


def mixed_precision(device: torch.device):
    dtype = torch.bfloat16 if device.type == "mps" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type in {"cuda", "mps"})


@torch.inference_mode()
def predict_scores(model, data, examples: Examples, device: torch.device) -> np.ndarray:
    model.eval()
    chunks = []
    for batch in data:
        with mixed_precision(device):
            logits = model(**move(batch, device)).logits.float()
        chunks.append((logits[:, 1] - logits[:, 0]).cpu().numpy())
    scores = np.concatenate(chunks) if chunks else np.empty(0)
    if len(scores) != len(examples.spellings) or not np.isfinite(scores).all():
        raise ValueError("Non-finite or incomplete RuBERT prediction scores")
    return scores


def best_prices(scores: np.ndarray, examples: Examples) -> list[tuple[str, float]]:
    best = []
    for left, right in zip(examples.offsets, examples.offsets[1:]):
        if left == right:
            best.append((NO_PRICE, float("-inf")))
            continue
        index = left + int(np.argmax(scores[left:right]))
        best.append((examples.spellings[index], float(scores[index])))
    return best


def predict(model, data, examples: Examples, device: torch.device) -> list[tuple[str, float]]:
    return best_prices(predict_scores(model, data, examples, device), examples)


def fold_indices(chats: list[Chat], fold: int):
    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    strata = [f"{chat.vertical}/{is_price(chat.target)}" for chat in chats]
    return list(splitter.split(chats, strata, groups(chats)))[fold]


def training_split(chats: list[Chat], fold: int, holdout: list[int] | None = None) -> tuple[list[Chat], list[Chat]]:
    if holdout is None:
        fit, holdout = fold_indices(chats, fold)
    else:
        if not holdout or len(set(holdout)) != len(holdout) or not all(0 <= i < len(chats) for i in holdout):
            raise ValueError("Invalid calibration indices in the frozen split")
        calibration = set(holdout)
        fit = [i for i in range(len(chats)) if i not in calibration]
        group_ids = groups(chats)
        if {group_ids[i] for i in fit} & {group_ids[i] for i in calibration}:
            raise ValueError("Frozen split separates duplicate-linked dialogues")
    return [chats[index] for index in clean_indices(chats, fit)], [chats[index] for index in holdout]


def save_checkpoint(root: Path, epoch: int, model, tokenizer, metadata: dict, *, selected: bool = True) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"epoch-{epoch:02d}"
    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")
    with tempfile.TemporaryDirectory(prefix=".saving-", dir=root) as temporary:
        staging = Path(temporary) / "model"
        model.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        if not (staging / "model.safetensors").is_file():
            raise RuntimeError("Hugging Face model weights were not saved")
        (staging / "training.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(destination)
        if selected:
            pointer = Path(temporary) / "best.json"
            pointer.write_text(json.dumps({"checkpoint": destination.name}) + "\n", encoding="utf-8")
            pointer.replace(root / "best.json")
    print(f"Saved checkpoint: {destination}", flush=True)
    return destination


def read_checkpoint(root: Path) -> tuple[Path, dict]:
    path = root / json.loads((root / "best.json").read_text(encoding="utf-8"))["checkpoint"]
    return path, json.loads((path / "training.json").read_text(encoding="utf-8"))


def train(args, model, tokenizer, train_chats, calibration, device, model_info):
    roberta = model_info["roberta"]
    train_examples = build_examples(train_chats, training=True, roberta=roberta)
    calibration_examples = build_examples(calibration, roberta=roberta)
    batches = loader(train_examples, tokenizer, args.max_length, args.batch_size, device, training=True)
    calibrate = loader(calibration_examples, tokenizer, args.max_length, args.batch_size * 2, device)
    if not batches or not any(train_examples.labels) or all(train_examples.labels):
        raise ValueError("The training split must contain positive and negative candidates")
    accumulation = args.gradient_accumulation
    steps = ceil(len(batches) / accumulation) * args.epochs
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimiser = torch.optim.AdamW(trainable.values(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimiser, max(1, ceil(0.06 * steps)), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print(f"Training candidates={len(train_examples.texts):,}; calibration candidates="
          f"{len(calibration_examples.texts):,}; steps={steps:,}", flush=True)

    best_f1 = -1.0
    best_threshold = float("inf")
    best_epoch = 0
    history = []
    step = 0
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_index, batch in enumerate(batches):
            offset = batch_index % accumulation
            microbatches = min(accumulation, len(batches) - batch_index + offset)
            if offset == 0:
                optimiser.zero_grad(set_to_none=True)
            batch = move(batch, device)
            labels, weights = batch.pop("labels"), batch.pop("weights")
            with mixed_precision(device):
                logits = model(**batch).logits
                loss = (cross_entropy(logits.float(), labels, reduction="none") * weights).sum() / weights.sum()
            scaler.scale(loss / microbatches).backward()
            if offset + 1 < microbatches:
                continue
            old_scale = scaler.get_scale()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(trainable.values(), max_norm=1.0)
            scaler.step(optimiser)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()
            step += 1
            if step == 1 or step % 100 == 0:
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Non-finite training loss at step {step}")
                elapsed = perf_counter() - started
                peak = f", peak CUDA={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if device.type == "cuda" else ""
                print(f"Step {step}/{steps}, loss={loss.item():.4f}, elapsed={elapsed:.0f}s{peak}", flush=True)

        ranked = predict(model, calibrate, calibration_examples, device)
        threshold = threshold_for(calibration, ranked)
        prices = decode(ranked, threshold)
        value, by_vertical = score(calibration, prices)
        report(f"Train calibration epoch {epoch}, threshold={threshold:.5f}", calibration, prices)
        history.append({"epoch": epoch, "threshold": threshold if np.isfinite(threshold) else None,
                        "calibration_macro_f1": value, "calibration_F1_C_P_T": by_vertical})
        improved = np.isfinite(threshold) and value > best_f1
        if improved or (np.isfinite(threshold) and epoch == args.keep_epoch):
            saved = save_checkpoint(args.checkpoint_dir, epoch, model, tokenizer,
                                    dict(model_info, **history[-1]), selected=improved)
            if improved:
                best_f1, best_threshold, best_epoch, checkpoint = value, threshold, epoch, saved
        if args.train_only:
            args.metrics.write_text(json.dumps({"epochs": history, "best_epoch": best_epoch,
                                                **model_info}, indent=2) + "\n", encoding="utf-8")
    if not np.isfinite(best_threshold):
        raise RuntimeError("Calibration produced no finite threshold")
    if not args.train_only and best_epoch != args.epochs:
        model.load_state_dict(load_file(checkpoint / "model.safetensors"))
    return best_threshold, best_epoch, best_f1


def run(args) -> None:
    csv.field_size_limit(16 * 1024 * 1024)
    if args.predict_only or args.evaluate_only:
        checkpoint, metadata = read_checkpoint(args.checkpoint_dir)
        if args.epoch is not None:
            checkpoint = args.checkpoint_dir / f"epoch-{args.epoch:02d}"
            metadata = json.loads((checkpoint / "training.json").read_text(encoding="utf-8"))
        device = choose_device(args.device)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, local_files_only=True, use_safetensors=True
        ).to(device)
        def prices(chats):
            examples = build_examples(chats, roberta=metadata.get("roberta", False))
            batches = loader(examples, tokenizer, metadata["max_length"], metadata["batch_size"] * 2, device)
            return decode(predict(model, batches, examples, device), metadata["threshold"])

        if args.evaluate_only:
            val = load_chats(args.data_dir / "val.csv", labeled=True)
            val_prices = prices(val)
            macro, by_vertical = score(val, val_prices)
            report(f"Official VAL epoch {metadata['epoch']}", val, val_prices)
            args.metrics.write_text(json.dumps(dict(metadata, official_val_macro_f1=macro,
                                                     official_val_F1_C_P_T=by_vertical), indent=2) + "\n")
        else:
            test = load_chats(args.data_dir / "test.csv", labeled=False)
            write_answer(args.output, test, prices(test))
        return
    if args.checkpoint_dir.exists() and any(args.checkpoint_dir.iterdir()):
        raise FileExistsError(f"Choose an empty checkpoint directory: {args.checkpoint_dir}")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = choose_device(args.device)
    print(f"PyTorch {torch.__version__}; device={device}; model={args.model}; revision={args.revision}", flush=True)
    if device.type == "cuda":
        print(f"CUDA GPU: {torch.cuda.get_device_name(device)}", flush=True)
    source = args.data_dir / "train.csv"
    train_chats = load_chats(source, labeled=True)
    train_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    split = json.loads(args.split_file.read_text(encoding="utf-8")) if args.split_file else None
    if split and (split["train_sha256"] != train_hash or split["fold"] != args.fold):
        raise ValueError("Frozen split does not match train.csv or the requested fold")
    training, calibration = training_split(train_chats, args.fold, split["holdout"] if split else None)
    print(f"Group fold {args.fold + 1}/{FOLDS}: training={len(training):,}, calibration={len(calibration):,}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, use_safetensors=True, num_labels=2, output_loading_info=True
    )
    missing_encoder = [key for key in loading["missing_keys"] if key.startswith(f"{model.base_model_prefix}.encoder.")]
    if missing_encoder:
        raise ValueError(f"Pretrained checkpoint is missing encoder tensors: {missing_encoder[:5]}")
    if args.freeze_word_embeddings:
        model.get_input_embeddings().requires_grad_(False)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    info = {"model": args.model, "revision": args.revision, "seed": SEED, "fold": args.fold,
            "batch_size": args.batch_size, "max_length": args.max_length, "train_sha256": train_hash,
            "freeze_word_embeddings": args.freeze_word_embeddings, "roberta": model.config.model_type == "roberta",
            "gradient_accumulation": args.gradient_accumulation}
    threshold, best_epoch, calibration_f1 = train(args, model, tokenizer, training, calibration, device, info)
    if args.train_only:
        return

    val = load_chats(args.data_dir / "val.csv", labeled=True)
    test = load_chats(args.data_dir / "test.csv", labeled=False)
    val_examples = build_examples(val, roberta=info["roberta"])
    val_loader = loader(val_examples, tokenizer, args.max_length, args.batch_size * 2, device)
    val_prices = decode(predict(model, val_loader, val_examples, device), threshold)
    macro, by_vertical = score(val, val_prices)
    report("Official VAL RuBERT", val, val_prices)
    train_ids, train_text = dialogue_keys(train_chats)
    clean = [(chat, text) for chat, text in zip(val, val_prices)
             if chat.chat_id not in train_ids and not (dialogue_keys([chat])[1] & train_text)]
    clean_macro, _ = score([chat for chat, _ in clean], [text for _, text in clean])
    report(f"Official VAL RuBERT excluding {len(val) - len(clean)} overlaps",
           [chat for chat, _ in clean], [text for _, text in clean])

    test_examples = build_examples(test, roberta=info["roberta"])
    test_loader = loader(test_examples, tokenizer, args.max_length, args.batch_size * 2, device)
    test_prices = decode(predict(model, test_loader, test_examples, device), threshold)
    write_answer(args.output, test, test_prices)
    metrics = {
        **info,
        "device": str(device), "torch": torch.__version__, "batch_size": args.batch_size,
        "max_length": args.max_length, "freeze_word_embeddings": args.freeze_word_embeddings,
        "epoch": best_epoch, "threshold": threshold, "calibration_macro_f1": calibration_f1,
        "official_val_macro_f1": macro, "official_val_without_overlaps_macro_f1": clean_macro,
        "official_val_F1_C_P_T": by_vertical, "submission_rows": len(test_prices),
        "predicted_prices": sum(price != NO_PRICE for price in test_prices),
    }
    args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("answer_rubert.csv"))
    parser.add_argument("--metrics", type=Path, default=Path("rubert_metrics.json"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/rubert-base"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--split-file", type=Path)
    parser.add_argument("--keep-epoch", type=int)
    parser.add_argument("--epoch", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predict-only", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument("--train-only", action="store_true")
    parser.add_argument("--fold", type=int, default=0, choices=range(FOLDS))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--freeze-word-embeddings", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    options = parser.parse_args()
    if min(options.epochs, options.batch_size, options.max_length, options.gradient_accumulation) < 1 or options.learning_rate <= 0:
        parser.error("Training sizes and learning rate must be positive")
    if options.keep_epoch is not None and not 1 <= options.keep_epoch <= options.epochs:
        parser.error("--keep-epoch must be between 1 and --epochs")
    run(options)
