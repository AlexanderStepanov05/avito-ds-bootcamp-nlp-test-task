"""Learn exact start and end offsets in role-tagged dialogue windows."""

import argparse
from bisect import bisect_right, bisect_left
import csv
from dataclasses import dataclass
import hashlib
import json
from math import ceil
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

from baseline import decode, load_chats, score, threshold_for
from candidates import candidates, mask_placeholders
from eda import NO_PRICE, VERTICALS
from rubert import MODEL, REVISION, SEED, choose_device, mixed_precision, training_split


WIDTH = 190
OVERLAP = 48
MAX_SPAN = 10


@dataclass
class Window:
    chat: int
    ids: list[int]
    starts: list[int]
    ends: list[int]
    turns: list[int]
    gold: list[tuple[int, int]]


def window_offsets(size):
    last = max(0, size - WIDTH)
    for start in range(0, last, WIDTH - OVERLAP):
        yield start
    yield last


def encode(chat, index, tokenizer):
    parts = [chat.vertical]
    cursor = len(parts[0])
    buyer = []
    gold = []
    for turn, (seller, original) in enumerate(chat.messages):
        prefix = " [SEP] Продавец: " if seller else " [SEP] Покупатель: "
        position = cursor + len(prefix)
        text = mask_placeholders(original)
        parts.append(prefix + text)
        cursor = position + len(text)
        if seller:
            continue
        buyer.append((position, cursor, turn))
        if chat.target and chat.target != NO_PRICE:
            start = text.find(chat.target)
            while start >= 0:
                stop = start + len(chat.target)
                gold.append((position + start, position + stop))
                start = text.find(chat.target, start + 1)
    if not buyer:
        return []
    encoded = tokenizer("".join(parts), add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = encoded["input_ids"]
    starts, ends = map(list, zip(*encoded["offset_mapping"]))
    turns = [-1] * len(ids)
    for first, last, turn in buyer:
        for token in range(bisect_left(starts, first), bisect_left(starts, last)):
            if starts[token] < ends[token] <= last:
                turns[token] = turn
    start_tokens = {start: i for i, start in enumerate(starts) if turns[i] >= 0}
    end_tokens = {stop: i for i, stop in enumerate(ends) if turns[i] >= 0}
    gold_tokens = []
    for start, stop in gold:
        left = start_tokens.get(start)
        right = end_tokens.get(stop)
        if left is not None and right is not None and 0 <= right - left < MAX_SPAN:
            gold_tokens.append((left, right))
    if chat.target not in (None, NO_PRICE) and not gold_tokens:
        return []
    windows = []
    for offset in window_offsets(len(ids)):
        limit = offset + WIDTH
        if all(turn < 0 for turn in turns[offset:limit]):
            continue
        targets = [(left - offset + 1, right - offset + 1)
                   for left, right in gold_tokens if offset <= left <= right < limit]
        windows.append(Window(index, [tokenizer.cls_token_id, *ids[offset:limit], tokenizer.sep_token_id],
                              [-1, *starts[offset:limit], -1], [-1, *ends[offset:limit], -1],
                              [-1, *turns[offset:limit], -1], targets or [(0, 0)]))
    return windows


def load_windows(chats, tokenizer, training=False):
    windows = []
    uncovered = 0
    for i, chat in enumerate(chats):
        # Inference must use the same representation for labeled and unlabeled inputs.
        view = chat if training else type(chat)(chat.chat_id, chat.vertical, chat.messages, None)
        rows = encode(view, i, tokenizer)
        uncovered += training and not rows and chat.target != NO_PRICE
        windows.extend(rows)
    if training:
        print(f"Training spans outside token boundaries or missing from buyer text: {uncovered}", flush=True)
    return windows


def collate(batch, pad):
    width = max(len(row.ids) for row in batch)
    ids = torch.full((len(batch), width), pad, dtype=torch.long)
    visible = torch.zeros_like(ids)
    turns = torch.full_like(ids, -1)
    gold = torch.zeros((len(batch), width, MAX_SPAN), dtype=torch.bool)
    for i, row in enumerate(batch):
        count = len(row.ids)
        ids[i, :count] = torch.tensor(row.ids)
        visible[i, :count] = 1
        turns[i, :count] = torch.tensor(row.turns)
        for first, last in row.gold:
            gold[i, first, last - first] = True
    return batch, ids, visible, turns, gold


def span_scores(start, end, turns):
    start, end = start.float(), end.float()
    width = start.shape[1]
    stops = (torch.arange(width, device=start.device)[:, None]
             + torch.arange(MAX_SPAN, device=start.device)[None, :])
    clipped = stops.clamp(max=width - 1)
    valid = ((turns[:, :, None] == turns[:, clipped]) & (turns[:, :, None] >= 0)
             & (stops < width))
    valid[:, 0, 0] = True
    return (start[:, :, None] + end[:, clipped]).masked_fill(~valid, -torch.inf)


def loader(windows, tokenizer, batch_size, training=False):
    combine = lambda batch: collate(batch, tokenizer.pad_token_id)
    if not training:
        order = sorted(windows, key=lambda row: len(row.ids))
        return DataLoader(order, batch_size=batch_size, collate_fn=combine)
    rng = np.random.default_rng(SEED)
    order = []
    shuffled = rng.permutation(len(windows)).tolist()
    bucket_size = 40 * batch_size
    for offset in range(0, len(shuffled), bucket_size):
        bucket = sorted(shuffled[offset:offset + bucket_size], key=lambda i: len(windows[i].ids))
        order.extend(bucket[i:i + batch_size] for i in range(0, len(bucket), batch_size))
    batches = [order[i] for i in rng.permutation(len(order))]
    return DataLoader(windows, batch_sampler=batches, collate_fn=combine)


def sources(chat):
    parts = [chat.vertical]
    for seller, text in chat.messages:
        parts.append((" [SEP] Продавец: " if seller else " [SEP] Покупатель: ") + text)
    return "".join(parts)


def is_surface(text):
    return bool(text and text == text.strip() and "\n" not in text and "\r" not in text
                and text[0] not in ".,?!:;-" and text[-1] not in ",?!:;")


@torch.inference_mode()
def infer(model, tokenizer, chats, windows, device, batch_size):
    model.eval()
    options = [{} for _ in chats]
    originals = [sources(chat) for chat in chats]
    for rows, ids, mask, turns, _ in loader(windows, tokenizer, batch_size):
        ids, mask, turns = [value.to(device) for value in (ids, mask, turns)]
        with mixed_precision(device):
            output = model(input_ids=ids, attention_mask=mask)
        scores = span_scores(output.start_logits, output.end_logits, turns)
        scores = scores - scores[:, :1, :1]
        raw, locations = scores.flatten(1).topk(min(8, scores.shape[1] * MAX_SPAN), dim=1)
        for row, values, positions in zip(rows, raw.cpu().numpy(), locations.cpu().numpy()):
            original = originals[row.chat]
            choices = options[row.chat]
            for value, position in zip(values, positions):
                a, width = divmod(int(position), MAX_SPAN)
                if a == 0 or not np.isfinite(value):
                    continue
                text = original[row.starts[a]:row.ends[a + width]]
                if is_surface(text) and mask_placeholders(text) == text:
                    choices[text] = max(choices.get(text, -np.inf), float(value))
    return [sorted(choices.items(), key=lambda item: (-item[1], item[0]))[:8] for choices in options]


def rankings(choices):
    return [row[0] if row else (NO_PRICE, -np.inf) for row in choices]


def save_scores(path, chats, choices):
    result = [{"chat_id": chat.chat_id, "options": row} for chat, row in zip(chats, choices)]
    path.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")


def get_train(args):
    source = args.data / "train.csv"
    split = json.loads(args.split.read_text())
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != split["train_sha256"]:
            raise ValueError("Frozen split does not match train.csv")
    return training_split(load_chats(source, labeled=True), split["fold"], split["holdout"])


def train(args, device):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    train, cal = get_train(args)
    active_verticals = args.verticals or list(VERTICALS)
    if args.verticals:
        train = [chat for chat in train if chat.vertical in args.verticals]
        cal = [chat for chat in cal if chat.vertical in args.verticals]
    if args.easy_negative_keep < 1:
        rng = random.Random(SEED)
        train = [chat for chat in train if chat.target != NO_PRICE or candidates(chat)
                 or rng.random() < args.easy_negative_keep]
    if args.contrast_examples:
        from qa_offer_augmentation import augment

        added = augment(train, args.contrast_examples, SEED)
        train.extend(added)
        print(f"Added {len(added):,} contrast dialogues to training", flush=True)
    init = str(args.initial) if args.initial else MODEL
    revision = args.revision if args.initial else REVISION
    tokenizer = AutoTokenizer.from_pretrained(init, revision=revision, use_fast=True)
    attention = {"attn_implementation": "eager"} if device.type == "mps" else {}
    model = AutoModelForQuestionAnswering.from_pretrained(init, revision=revision, **attention).to(device)
    model.base_model.embeddings.requires_grad_(False)
    model.base_model.encoder.layer[:args.freeze_layers].requires_grad_(False)
    train_windows = load_windows(train, tokenizer, training=True)
    cal_windows = load_windows(cal, tokenizer)
    batches = loader(train_windows, tokenizer, args.batch_size, training=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate)
    total = len(batches) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, ceil(total * .06), total)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    args.checkpoint.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    best = -1
    history = []
    step = 0
    print(f"{len(train_windows):,} fit windows, {len(cal_windows):,} cal windows, {total:,} steps", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for _, ids, mask, turns, gold in batches:
            ids, mask, turns, gold = [value.to(device) for value in (ids, mask, turns, gold)]
            optimizer.zero_grad(set_to_none=True)
            with mixed_precision(device):
                output = model(input_ids=ids, attention_mask=mask)
            spans = span_scores(output.start_logits, output.end_logits, turns).flatten(1)
            accepted = spans.masked_fill(~gold.flatten(1), -torch.inf)
            loss = (spans.logsumexp(1) - accepted.logsumexp(1)).mean()
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            step += 1
            if step == 1 or step % 100 == 0:
                if not torch.isfinite(loss).item():
                    raise ValueError("QA loss is not finite")
                print(f"step {step}/{total} loss={loss.item():.4f} elapsed={perf_counter()-started:.0f}s", flush=True)
        choices = infer(model, tokenizer, cal, cal_windows, device, args.batch_size)
        ranked = rankings(choices)
        thresholds = {v: threshold_for([chat for chat in cal if chat.vertical == v],
                                       [row for chat, row in zip(cal, ranked) if chat.vertical == v])
                      for v in active_verticals}
        answers = [decode([row], thresholds[chat.vertical])[0] for chat, row in zip(cal, ranked)]
        macro, by = score(cal, answers)
        if args.verticals:
            by = {v: by[v] for v in args.verticals}
            macro = sum(values[0] for values in by.values()) / len(by)
        history.append({"epoch": epoch, "macro": macro, "verticals": by, "thresholds": thresholds,
                        "seconds": perf_counter() - started, "initial": init, "revision": revision,
                        "learning_rate": args.learning_rate, "freeze_layers": args.freeze_layers,
                        "easy_negative_keep": args.easy_negative_keep, "seed": SEED,
                        "split": json.loads(args.split.read_text())["fold"],
                        "verticals_trained": active_verticals, "contrast_examples": args.contrast_examples})
        (args.output / "qa-training.json").write_text(json.dumps(history, indent=2) + "\n")
        print(f"epoch {epoch} QA macro F1={macro:.5f}", by, flush=True)
        if macro > best:
            output = args.checkpoint / f"epoch-{epoch:02d}"
            model.save_pretrained(output, state_dict={k: p.detach().cpu().half() for k, p in model.state_dict().items()})
            tokenizer.save_pretrained(output)
            (output / "training.json").write_text(json.dumps(history[-1], indent=2) + "\n")
            (args.checkpoint / "best.json").write_text(json.dumps({"checkpoint": output.name}))
            save_scores(args.output / "qa-cal.json", cal, choices)
            best = macro


def export(args, device):
    attention = {"attn_implementation": "eager"} if device.type == "mps" else {}
    if args.stream_kaggle:
        model, tokenizer = stream_kaggle_checkpoint(args.kaggle_kernel, attention)
    else:
        if args.kaggle_kernel and not (args.checkpoint / "best.json").exists():
            fetch_kaggle_checkpoint(args.kaggle_kernel, args.checkpoint)
        path = args.checkpoint / json.loads((args.checkpoint / "best.json").read_text())["checkpoint"]
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForQuestionAnswering.from_pretrained(path, local_files_only=True, **attention)
    model.to(device)
    for part in args.parts:
        chats = get_train(args)[1] if part == "cal" else load_chats(args.data / f"{part}.csv", part == "val")
        indices = [i for i, chat in enumerate(chats) if not args.verticals or chat.vertical in args.verticals]
        selected = [chats[i] for i in indices]
        windows = load_windows(selected, tokenizer)
        predictions = infer(model, tokenizer, selected, windows, device, args.batch_size)
        scores = [[] for _ in chats]
        for i, prediction in zip(indices, predictions, strict=True):
            scores[i] = prediction
        args.output.mkdir(parents=True, exist_ok=True)
        save_scores(args.output / f"qa-{part}.json", chats, scores)
        print(f"QA {part}: scored {len(selected):,} / {len(chats):,} chats", flush=True)


def fetch_kaggle_checkpoint(kernel, root):
    import requests
    from zipfile import ZipFile
    from stream_kaggle_roberta import RemoteArchive, archive_url

    root.mkdir(parents=True, exist_ok=True)
    url = archive_url(kernel, "qa-checkpoint.zip")
    with requests.Session() as session, RemoteArchive(session, url) as remote, ZipFile(remote) as archive:
        name = json.loads(archive.read("best.json"))["checkpoint"]
        if name not in {f"epoch-{n:02d}" for n in range(1, 11)}:
            raise ValueError("Unexpected Kaggle QA checkpoint directory")
        with TemporaryDirectory(prefix=".fetch-qa-", dir=root) as temp:
            staging = Path(temp) / name
            staging.mkdir()
            files = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                     "special_tokens_map.json", "vocab.txt", "added_tokens.json", "training.json")
            members = set(archive.namelist())
            for file in files:
                member = f"{name}/{file}"
                if member in members:
                    with archive.open(member) as source, (staging / file).open("wb") as destination:
                        shutil.copyfileobj(source, destination, length=2 * 1024**2)
            if not (staging / "model.safetensors").is_file() or not (staging / "config.json").is_file():
                raise ValueError("Incomplete Kaggle QA checkpoint")
            staging.rename(root / name)
            marker = Path(temp) / "best.json"
            marker.write_text(json.dumps({"checkpoint": name}))
            marker.replace(root / "best.json")
    print(f"Saved Kaggle QA model to {root / name}", flush=True)


def stream_kaggle_checkpoint(kernel, attention):
    import requests
    from transformers import AutoConfig
    from zipfile import ZipFile
    from stream_kaggle_roberta import RemoteArchive, archive_url, load_weights

    url = archive_url(kernel, "qa-checkpoint.zip")
    with requests.Session() as session, RemoteArchive(session, url) as remote, ZipFile(remote) as archive:
        name = json.loads(archive.read("best.json"))["checkpoint"]
        if name not in {f"epoch-{n:02d}" for n in range(1, 11)}:
            raise ValueError("Unexpected Kaggle QA checkpoint directory")
        with TemporaryDirectory(prefix="qa-tokenizer-") as temporary:
            path = Path(temporary)
            for file in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                         "vocab.txt", "vocab.json", "merges.txt", "added_tokens.json"):
                member = f"{name}/{file}"
                if member in archive.namelist():
                    (path / file).write_bytes(archive.read(member))
            config = AutoConfig.from_pretrained(path, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForQuestionAnswering.from_config(config, **attention)
        with archive.open(f"{name}/model.safetensors") as weights:
            load_weights(weights, model)
    print(f"Loaded Kaggle QA checkpoint {name}; the archived weights remain on Kaggle", flush=True)
    return model, tokenizer


def main():
    csv.field_size_limit(16 * 1024 * 1024)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--split", type=Path, default=Path("splits/rubert-fold0.json"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--freeze-layers", type=int, default=5)
    parser.add_argument("--easy-negative-keep", type=float, default=1.)
    parser.add_argument("--contrast-examples", type=int, default=0,
                        help="Budget of training-only counteroffers and seller-price echoes")
    parser.add_argument("--verticals", nargs="+", choices=VERTICALS, help="Restrict training or scoring to these categories")
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    parser.add_argument("--parts", nargs="+", choices=("cal", "val", "test"))
    parser.add_argument("--kaggle-kernel")
    parser.add_argument("--stream-kaggle", action="store_true")
    args = parser.parse_args()
    if args.contrast_examples < 0 or (args.parts and args.contrast_examples):
        parser.error("--contrast-examples requires a nonnegative training budget")
    if args.verticals and len(set(args.verticals)) != len(args.verticals):
        parser.error("--verticals requires distinct categories")
    if not 0 <= args.easy_negative_keep <= 1:
        parser.error("--easy-negative-keep must be between 0 and 1")
    if args.kaggle_kernel and not args.parts:
        parser.error("--kaggle-kernel is only supported for local inference")
    if args.stream_kaggle and not args.kaggle_kernel:
        parser.error("--stream-kaggle requires --kaggle-kernel")
    device = choose_device(args.device)
    (export if args.parts else train)(args, device)


if __name__ == "__main__":
    main()
