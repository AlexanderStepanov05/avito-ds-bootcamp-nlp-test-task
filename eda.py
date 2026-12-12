"""Audit the Avito dialogue splits with Python 3.10+ and no dependencies."""

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from math import ceil
from pathlib import Path


SPLITS = ("train", "val", "test")
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NO_PRICE = "NONE"
DIGITS = re.compile(r"\d+")
DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")
CYRILLIC = re.compile(r"[\u0400-\u052f]")
LATIN = re.compile(r"[A-Za-z]")
URL = re.compile(r"https?://|www\.", re.IGNORECASE)

Message = tuple[bool, str]  # True means seller.


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None


def parse_messages(payload: str) -> tuple[Message, ...]:
    messages = json.loads(payload)
    if not isinstance(messages, list):
        raise ValueError("payload must be a JSON array")
    for msg in messages:
        if (
            not isinstance(msg, dict)
            or type(msg.get("side")) is not bool
            or not isinstance(msg.get("text"), str)
        ):
            raise ValueError("message must have a boolean side and a string text")
    return tuple((msg["side"], msg["text"]) for msg in messages)


def read_split(directory: Path, split: str) -> tuple[list[Chat], Counter]:
    labeled = split != "test"
    required = {"chat_id", "vertical", "payload"}
    if labeled:
        required.add("target")
    checks = Counter(dict.fromkeys([
        "malformed_csv_rows", "blank_chat_id", "unknown_vertical", "blank_payload",
        "invalid_payload", "blank_target",
    ], 0))
    chats = []
    with (directory / f"{split}.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if required - set(reader.fieldnames or []):
            raise ValueError(f"{split}.csv requires columns {sorted(required)}")
        for row in reader:
            checks["malformed_csv_rows"] += None in row or None in row.values()
            chat_id = row["chat_id"] or ""
            vertical = row["vertical"] or ""
            payload = row["payload"] or ""
            target = row["target"] if labeled else None
            checks["blank_chat_id"] += not chat_id.strip()
            checks["unknown_vertical"] += vertical not in VERTICALS
            checks["blank_payload"] += not payload.strip()
            checks["blank_target"] += labeled and not (target or "").strip()
            try:
                messages = parse_messages(payload) if payload.strip() else ()
            except ValueError:
                checks["invalid_payload"] += 1
                messages = ()
            chats.append(Chat(chat_id, vertical, messages, target))
    return chats, checks


def lengths(values: list[int]) -> str:
    if not values:
        return "—"
    ordered = sorted(values)
    cuts = [ordered[ceil(q * len(ordered)) - 1] for q in (0.50, 0.95, 0.99)]
    return "/".join(map(str, [*cuts, ordered[-1]]))


def is_price(target: str | None) -> bool:
    return bool(target and target.strip()) and target != NO_PRICE


def target_location(chat: Chat, price: str) -> str:
    if any(price in text for side, text in chat.messages if not side):
        return "buyer"
    if any(price in text for side, text in chat.messages if side):
        return "seller_only"
    return "nowhere"


def report_split(split: str, chats: list[Chat], checks: Counter) -> None:
    print(f"\n{split.upper()} | rows={len(chats)} | input checks={dict(checks)}")
    print("vertical | rows (% split) | prices (% labeled) | messages p50/p95/p99/max")
    by_vertical = defaultdict(list)
    for chat in chats:
        by_vertical[chat.vertical].append(chat)
    for vertical in [*VERTICALS, *sorted(by_vertical.keys() - set(VERTICALS))]:
        group = by_vertical[vertical]
        labeled = [chat for chat in group if chat.target and chat.target.strip()]
        price_count = sum(is_price(chat.target) for chat in labeled)
        price_rate = f"{price_count} ({price_count / len(labeled):.1%})" if labeled else "—"
        share = len(group) / max(len(chats), 1)
        print(f"{vertical or '<blank>'} | {len(group)} ({share:.1%}) | {price_rate} | "
              f"{lengths([len(chat.messages) for chat in group])}")

    texts = [text for chat in chats for _, text in chat.messages]
    print("dialogues | no_messages={} | no_buyer={} | no_seller={}".format(
        sum(not chat.messages for chat in chats),
        sum(not any(not side for side, _ in chat.messages) for chat in chats),
        sum(not any(side for side, _ in chat.messages) for chat in chats),
    ))
    scripts = Counter((bool(CYRILLIC.search(text)), bool(LATIN.search(text))) for text in texts)
    multiline = sum("\n" in text for text in texts)
    replacement_chars = sum("\ufffd" in text for text in texts)
    print(f"messages | chars p50/p95/p99/max={lengths([len(text) for text in texts])} | "
          f"blank={sum(not text.strip() for text in texts)} | multiline={multiline} | "
          f"unicode_replacement={replacement_chars} | url={sum(bool(URL.search(text)) for text in texts)} | "
          f"cyrillic_only={scripts[True, False]} | latin_only={scripts[False, True]} | "
          f"both_scripts={scripts[True, True]} | neither_script={scripts[False, False]}")
    if split == "test":
        return
    prices = [(chat, chat.target) for chat in chats if chat.target is not None and is_price(chat.target)]
    locations = Counter(target_location(chat, price) for chat, price in prices)
    print(f"targets | NONE={sum(chat.target == NO_PRICE for chat in chats)} | "
          f"price={len(prices)} | buyer_substring={locations['buyer']} | "
          f"seller_only={locations['seller_only']} | nowhere={locations['nowhere']}")
    print(f"price spelling | no_decimal_digit={sum(not DIGITS.search(p) for _, p in prices)} | "
          f"outer_whitespace={sum(p != p.strip() for _, p in prices)} | "
          f"comma_between_digits={sum(bool(DECIMAL_COMMA.search(p)) for _, p in prices)}")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprints(chat: Chat):
    if chat.chat_id.strip():
        yield "id", chat.chat_id
    if chat.messages:
        normalized_messages = tuple((side, normalized(text)) for side, text in chat.messages)
        yield "exact_dialogue", chat.messages
        yield "normalized_dialogue", normalized_messages
        yield "digits_masked_dialogue", tuple(
            (side, DIGITS.sub("#", text)) for side, text in normalized_messages
        )


def report_duplicates(data: dict[str, list[Chat]]) -> None:
    indexes = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for split, chats in data.items():
        for chat in chats:
            for kind, key in fingerprints(chat):
                indexes[kind][split][key].append(chat)

    print("\nDUPLICATES | same key, message order and speaker preserved for dialogue keys")
    for kind, index in indexes.items():
        print(kind)
        for split in SPLITS:
            groups = [rows for rows in index[split].values() if len(rows) > 1]
            conflicts = sum(
                len({row.target for row in rows if row.target and row.target.strip()}) > 1
                for rows in groups
            )
            print(f"  {split} | groups={len(groups)} | rows={sum(map(len, groups))} | "
                  f"groups_with_different_labels={conflicts}")
        for left, right in combinations(SPLITS, 2):
            shared = index[left].keys() & index[right].keys()
            left_count = sum(len(index[left][key]) for key in shared)
            right_count = sum(len(index[right][key]) for key in shared)
            print(f"  {left}–{right} | shared_keys={len(shared)} | rows={left_count}/{right_count}")
        shared_labeled = index["train"].keys() & index["val"].keys()
        disagreements = sum(
            len({row.target for row in index["train"][key] + index["val"][key]
                 if row.target and row.target.strip()}) > 1
            for key in shared_labeled
        )
        print(f"  train–val | shared_keys_with_different_labels={disagreements}")


def report_examples(data: dict[str, list[Chat]], count: int, seed: int) -> None:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for chat in data["train"]:
        if chat.target and chat.target.strip():
            groups[(chat.vertical, "price" if is_price(chat.target) else NO_PRICE)].append(chat)
    for split in ("train", "val"):
        for chat in data[split]:
            price = chat.target
            if price and is_price(price):
                location = target_location(chat, price)
                if location != "buyer":
                    groups[(split, location)].append(chat)

    print("\nLOCAL EXAMPLES | original text | up to 12 messages per dialogue")
    for group, chats in sorted(groups.items()):
        print(" / ".join(group))
        for chat in rng.sample(chats, min(count, len(chats))):
            print(f"  id={chat.chat_id!r}, target={chat.target!r}, messages={len(chat.messages)}")
            for side, text in chat.messages[:12]:
                excerpt = text[:300] + ("…" if len(text) > 300 else "")
                print(f"    {'seller' if side else 'buyer'} {excerpt!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--examples", type=int, default=0,
                        help="raw local examples per group from labeled files (default: 0)")
    parser.add_argument("--seed", type=int, default=42, help="seed for example sampling")
    args = parser.parse_args()
    if args.examples < 0:
        parser.error("--examples must be non-negative")
    csv.field_size_limit(16 * 1024 * 1024)
    data = {}
    try:
        for split in SPLITS:
            data[split], checks = read_split(args.data_dir, split)
            report_split(split, data[split], checks)
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Could not read the dataset: {exc}\n")
    report_duplicates(data)
    if args.examples:
        report_examples(data, args.examples, args.seed)


if __name__ == "__main__":
    main()
