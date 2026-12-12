"""Console audit of Avito train.csv and optional test.csv. Python 3.10+."""

import argparse
import csv
import heapq
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from functools import lru_cache
from math import ceil, log2, sqrt
from pathlib import Path
from statistics import median

from eda import Chat, NO_PRICE, URL, is_price, normalized, parse_messages, target_location


TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|[\r\n]+")
HTML = re.compile(r"</?[a-z][a-z0-9:-]*(?:\s+[^<>]*)?\s*/?>", re.I)
PLACEHOLDER_NAMES = (
    "address_flat", "address_house", "bank_info", "email", "file", "geo", "image",
    "imei", "inn", "item", "item_id", "login", "military_id", "ogrn", "order_id",
    "passport_info", "person_name", "phone", "property_info", "url", "vehicle_id", "video",
    "vin", "voice",
)
PLACEHOLDER = re.compile(r"<(" + "|".join(PLACEHOLDER_NAMES) + r")(?:-#\d+)?>", re.I)
EMOJI = re.compile(r"[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u26FF\u2700-\u27BF]")
TIME_NAME = re.compile(r"timestamp|date|(?:^|_)time(?:_|$)|_(?:at|ts)$", re.I)
GROUP_NAME = re.compile(r"(?:author|user|buyer|seller|listing|item|ad|group|account)(?:_id)?$", re.I)
AMOUNT = re.compile(
    r"(?P<number>[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?P<fraction>[,.][0-9]+)?\s*"
    r"(?P<scale>[кk]|тыс\.?|тысяч(?:а|и|у)?|млн\.?|миллион(?:а|ов)?)?\s*"
    r"(?P<currency>₽|р\.?|руб\.?|рубл(?:ь|я|ей)|rub)?"
)


@dataclass
class Dataset:
    name: str
    fields: tuple[str, ...]
    rows: list[dict[str, str | None]]
    chats: list[Chat]
    checks: Counter
    message_fields: Counter
    message_metadata: dict[str, set[str]]
    first_message_times: dict[str, list[tuple[int, float]]]


@dataclass
class TextStats:
    chars: int
    words: int
    sentences: int
    turns: int
    buyer_chars: int
    buyer_turns: int
    counts: Counter
    markers: dict[bool, frozenset[str]]


def present(value: str | None) -> bool:
    return bool(value and value.strip())


def rate(numerator: int | float, denominator: int) -> str:
    return f"{numerator / denominator:.2%}" if denominator else "—"


def distribution(values) -> str:
    ordered = sorted(values)
    if not ordered:
        return "—"
    points = [ordered[0], median(ordered)]
    points.extend(ordered[ceil(q * len(ordered)) - 1] for q in (0.95, 0.99))
    points.append(ordered[-1])
    return "/".join(format(value, ",.10g") for value in points)


def load(path: Path, labeled: bool) -> Dataset:
    required = {"chat_id", "vertical", "payload"}
    if labeled:
        required.add("target")
    rows, chats = [], []
    checks, message_fields = Counter(), Counter()
    message_metadata = defaultdict(set)
    first_message_times = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        fields = tuple(reader.fieldnames or ())
        if missing := required - set(fields):
            raise ValueError(f"{path.name}: missing columns {', '.join(sorted(missing))}")
        if len(set(fields)) != len(fields):
            raise ValueError(f"{path.name}: duplicate column names")
        for row in reader:
            if None in row or None in row.values():
                checks["irregular_csv_rows"] += 1
            payload = row["payload"]
            messages = ()
            if present(payload):
                try:
                    messages = parse_messages(payload)
                except ValueError:
                    checks["invalid_payload"] += 1
                else:
                    checks["empty_dialogue"] += not messages
                    times = {}
                    for message in json.loads(payload):
                        message_fields.update(message.keys())
                        for key in message.keys() - {"side", "text"}:
                            value = message[key]
                            if value is None or isinstance(value, (dict, list, bool)):
                                continue
                            if GROUP_NAME.search(key) and present(str(value)):
                                message_metadata[key].add(str(value))
                            if key not in times and TIME_NAME.search(key):
                                time = timestamp(str(value))
                                if time is not None:
                                    times[key] = time
                    for key, time in times.items():
                        first_message_times[key].append((len(rows), time))
            rows.append({field: row[field] for field in fields})
            chats.append(Chat(row["chat_id"] or "", row["vertical"] or "", messages,
                              row["target"] if labeled else None))
    return Dataset(path.stem, fields, rows, chats, checks, message_fields,
                   message_metadata, first_message_times)


def report_schema(datasets: list[Dataset]) -> None:
    print("\n1. STRUCTURE AND MISSINGNESS | CSV decoded as UTF-8 (optional BOM)")
    kinds = {"chat_id": "string ID", "vertical": "category", "payload": "JSON text",
             "target": "exact price text or NONE"}
    for data in datasets:
        print(f"{data.name}: {len(data.rows):,} rows × {len(data.fields)} columns")
        print("  column | CSV type / meaning | unique nonblank | blank / missing | literal NA/NaN/NULL")
        for column in data.fields:
            values = Counter(row[column] for row in data.rows)
            nonblank = sum(present(value) for value in values)
            missing = sum(count for value, count in values.items() if not present(value))
            literals = sum(values[value] for value in values
                           if value and value.strip().casefold() in {"na", "nan", "null"})
            print(f"  {column} | str / {kinds.get(column, 'metadata')} | {nonblank:,} | "
                  f"{missing:,} ({rate(missing, len(data.rows))}) | {literals:,}")
        print(f"  irregular CSV rows={data.checks['irregular_csv_rows']}; "
              f"invalid payload={data.checks['invalid_payload']}; "
              f"valid empty dialogue={data.checks['empty_dialogue']}")
        print(f"  decoded message field counts: {dict(sorted(data.message_fields.items()))}")
    if len(datasets) == 2:
        train, test = datasets
        print("  Train → test blank rate delta (percentage points)")
        for column in train.fields:
            if column not in test.fields or not train.rows or not test.rows:
                continue
            delta = sum(not present(row[column]) for row in test.rows) / len(test.rows)
            delta -= sum(not present(row[column]) for row in train.rows) / len(train.rows)
            print(f"    {column}: {delta * 100:+.2f}")


def index_rows(data: Dataset, columns: tuple[str, ...], key_type: str) -> dict:
    groups = defaultdict(list)
    for row, chat in zip(data.rows, data.chats):
        if key_type == "columns":
            key = tuple(row[column] for column in columns)
            if not any(map(present, key)):
                continue
        elif not chat.messages:
            continue
        elif key_type == "text":
            key = tuple(text for _, text in chat.messages)
        elif key_type == "text_and_role":
            key = chat.messages
        elif key_type == "digits_masked":
            key = tuple((side, re.sub(r"\d+", "<NUM>", normalized(text)))
                        for side, text in chat.messages)
        else:
            key = tuple((side, normalized(text)) for side, text in chat.messages)
        groups[key].append(chat.target)
    return groups


def report_duplicates(train: Dataset, test: Dataset | None) -> None:
    print("\n2. DUPLICATES AND OVERLAP")
    print("  Duplicate rows count includes every member of each repeated group.")
    features = tuple(column for column in train.fields if column not in {"chat_id", "target"})
    checks = [
        ("entire CSV row", "columns", train.fields),
        ("chat_id", "columns", ("chat_id",)),
        ("all inputs except ID and target", "columns", features),
        ("raw payload", "columns", ("payload",)),
        ("ordered text only", "text", ()),
        ("ordered text and side", "text_and_role", ()),
        ("ordered normalized text and side", "normalized", ()),
        ("digits-masked dialogue templates (candidates, not exact duplicates)", "digits_masked", ()),
    ]
    for name, kind, columns in checks:
        datasets = [train, test] if test else [train]
        indexes = []
        for data in datasets:
            fields = data.fields if name == "entire CSV row" else columns
            if not set(fields).issubset(data.fields):
                print(f"  {name} | {data.name}: missing columns")
                continue
            index = index_rows(data, fields, kind)
            indexes.append(index)
            groups = [targets for targets in index.values() if len(targets) > 1]
            conflicts = sum(len({target for target in targets if present(target)}) > 1
                            for targets in groups)
            label_summary = "— (unlabeled)"
            if data is train:
                description = "groups with different labels" if kind == "digits_masked" else "label conflicts"
                label_summary = f"{conflicts:,} {description}"
            print(f"  {name} | {data.name}: {len(groups):,} groups, "
                  f"{sum(map(len, groups)):,} rows, {label_summary}")
        if len(indexes) == 2 and name != "entire CSV row":
            left, right = indexes
            shared = left.keys() & right.keys()
            print(f"    overlap: {len(shared):,} keys; "
                  f"train rows={sum(len(left[key]) for key in shared):,}; "
                  f"test rows={sum(len(right[key]) for key in shared):,}")
    metadata = [column for column in features if column != "payload"]
    group_fields = {column for column in metadata if GROUP_NAME.search(column)}
    for data in ([train, test] if test else [train]):
        group_fields.update(f"message.{key}" for key in data.message_fields if GROUP_NAME.search(key))
    print(f"  Author/group fields: {', '.join(sorted(group_fields)) or 'unavailable'}")
    if test:
        for column in metadata:
            if column not in test.fields:
                continue
            left = Counter(row[column] for row in train.rows if present(row[column]))
            right = Counter(row[column] for row in test.rows if present(row[column]))
            shared = left.keys() & right.keys()
            print(f"  {column} overlap: {len(shared):,} values (of {len(left):,}/{len(right):,}); "
                  f"rows={rate(sum(left[key] for key in shared), len(train.rows))}/"
                  f"{rate(sum(right[key] for key in shared), len(test.rows))}")
        for field in sorted(train.message_metadata.keys() & test.message_metadata.keys()):
            left, right = train.message_metadata[field], test.message_metadata[field]
            print(f"  message.{field} overlap: {len(left & right):,} values (of {len(left):,}/{len(right):,})")


def numeric_amount(text: str) -> tuple[str, Decimal] | None:
    match = AMOUNT.fullmatch(normalized(text))
    if not match:
        return None
    parts = match.groupdict()
    fraction = parts["fraction"] or ""
    scale = parts["scale"]
    # A single separator before three digits can indicate a thousands group.
    if len(fraction) == 4:
        return None
    value = Decimal(parts["number"].replace(" ", "") + fraction.replace(",", "."))
    if scale:
        multiplier = 1_000_000 if scale.startswith(("млн", "миллион")) else 1_000
        return "explicit_scale", value * multiplier
    return ("explicit_rub" if parts["currency"] else "bare_number"), value


def occurrence(chat: Chat, target: str) -> str:
    matches = [
        (side, text, match)
        for side, text in chat.messages
        for match in re.finditer(re.escape(target), text)
    ]
    buyer = [(text, match) for side, text, match in matches if not side]
    if buyer:
        for text, match in buyer:
            # Treat letters and digits as parts of the same written amount.
            left = match.start() == 0 or not text[match.start() - 1].isalnum()
            right = match.end() == len(text) or not text[match.end()].isalnum()
            if left and right:
                return "buyer_token_boundary"
        return "buyer_substring_only"
    return "seller_only" if matches else "nowhere"


def report_target(train: Dataset, top: int) -> Counter:
    print("\n3. TARGET | TRAIN")
    targets = Counter(chat.target for chat in train.chats if present(chat.target))
    labeled = targets.total()
    positives = [(chat, chat.target) for chat in train.chats if is_price(chat.target)]
    print(f"  NONE={targets[NO_PRICE]:,} ({rate(targets[NO_PRICE], labeled)}); "
          f"price={len(positives):,} ({rate(len(positives), labeled)}); "
          f"blank={len(train.rows) - labeled:,}; distinct={len(targets):,}; "
          f"singleton prices={sum(count == 1 for value, count in targets.items() if value != NO_PRICE):,}")
    print("  Common exact target strings:", targets.most_common(top))
    print("  Exact target location (token boundaries are only a text heuristic):",
          dict(Counter(occurrence(chat, target) for chat, target in positives)))
    position = Counter()
    for chat, target in positives:
        buyer = [text for side, text in chat.messages if not side]
        hits = [index for index, text in enumerate(buyer) if target in text]
        position["first_buyer_turn"] += bool(hits and hits[0] == 0)
        position["last_buyer_turn"] += bool(hits and hits[-1] == len(buyer) - 1)
        position["multiple_buyer_turns"] += len(hits) > 1
        position["both_roles"] += bool(hits and any(target in text for side, text in chat.messages if side))
    print("  Exact target position (substring matches, categories can overlap):", dict(position))
    no_digits = sum(not any(char.isdecimal() for char in target) for _, target in positives)
    outer_spaces = sum(target != target.strip() for _, target in positives)
    print(f"  Target spelling: no_digit={no_digits:,}; outer_whitespace={outer_spaces:,}")
    normalized_only = sum(
        target_location(chat, target) != "buyer"
        and any(normalized(target) in normalized(text) for side, text in chat.messages if not side)
        for chat, target in positives
    )
    print(f"  Buyer exact miss recovered by normalization: {normalized_only:,}")
    buckets = defaultdict(list)
    unparsed = 0
    for chat, target in positives:
        result = numeric_amount(target)
        if result is None:
            unparsed += 1
        else:
            kind, amount = result
            buckets[kind].append((amount, target, chat.vertical))
    print(f"  Heuristic amount parsing | unparsed/ambiguous={unparsed:,} | min/p50/p95/p99/max")
    for kind, entries in sorted(buckets.items()):
        print(f"    {kind}: n={len(entries):,} | {distribution(amount for amount, _, _ in entries)}")
        tail = heapq.nlargest(min(3, top), set(entries))
        print(f"      upper tail (heuristic amount, raw target, vertical): "
              f"{[(format(amount, ',f'), raw, vertical) for amount, raw, vertical in tail]}")
    return targets


def mutual_information(table: Counter) -> float:
    total = table.total()
    if not total:
        return 0.0
    left, right = Counter(), Counter()
    for (x, y), count in table.items():
        left[x] += count
        right[y] += count
    return sum(count / total * log2(count * total / (left[x] * right[y]))
               for (x, y), count in table.items() if count)


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2:
        return None
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    dx, dy = [v - mean_x for v in x], [v - mean_y for v in y]
    scale = sqrt(sum(v * v for v in dx) * sum(v * v for v in dy))
    return sum(a * b for a, b in zip(dx, dy)) / scale if scale else None


def timestamp(value: str | None) -> float | None:
    if not present(value):
        return None
    try:
        raw = value.strip()
        if re.fullmatch(r"[0-9]{10}|[0-9]{13}", raw):
            return int(raw) / (1000 if len(raw) == 13 else 1)
        date = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return (date if date.tzinfo else date.replace(tzinfo=timezone.utc)).timestamp()
    except (ValueError, OverflowError, OSError):
        return None


def report_order(train: Dataset) -> None:
    print("\n4. TARGET VS ROW ORDER, ID AND TIME | TRAIN")
    labeled = [(i, chat) for i, chat in enumerate(train.chats) if present(chat.target)]
    sequences = [("CSV row index", [(i, is_price(chat.target)) for i, chat in labeled])]
    sequences.append(("numeric chat_id", [(int(chat.chat_id), is_price(chat.target))
                                          for _, chat in labeled
                                          if re.fullmatch(r"[0-9]+", chat.chat_id)]))
    time_columns = [column for column in train.fields if TIME_NAME.search(column)]
    nested_fields = [f"message.{key}" for key in train.message_fields if TIME_NAME.search(key)]
    print(f"  Timestamp fields: {', '.join(time_columns + sorted(nested_fields)) or 'unavailable'}")
    for column in time_columns:
        pairs = [(timestamp(train.rows[i][column]), is_price(chat.target)) for i, chat in labeled]
        sequences.append((column, [(time, price) for time, price in pairs if time is not None]))
    labels = {i: is_price(chat.target) for i, chat in labeled}
    for field in sorted(train.first_message_times):
        pairs = [(time, labels[i]) for i, time in train.first_message_times[field] if i in labels]
        sequences.append((f"first message.{field}", pairs))
    print("  Quantile bins ordered by field; ties stay together. Cells show price count / labeled.")
    for name, pairs in sequences:
        ordered = sorted(value for value, _ in pairs)
        if not ordered:
            print(f"  {name}: no parseable values")
            continue
        edges = sorted({ordered[ceil(q / 10 * len(ordered)) - 1] for q in range(1, 10)}
                       - {ordered[-1]})
        table = Counter((sum(value > edge for edge in edges), label) for value, label in pairs)
        cells = []
        for group in range(len(edges) + 1):
            prices, none = table[group, True], table[group, False]
            cells.append(f"{prices}/{prices + none} ({rate(prices, prices + none)})")
        correlation = pearson([value for value, _ in pairs], [label for _, label in pairs])
        r = f"{correlation:+.4f}" if correlation is not None else "—"
        print(f"  {name}: n={len(pairs):,}; Pearson r={r}; MI={mutual_information(table):.5f} bits")
        print("    " + " | ".join(cells))


@lru_cache(maxsize=4096)
def char_type(char: str) -> tuple[str, str]:
    name = unicodedata.name(char, "")
    script = ("cyr" if name.startswith("CYRILLIC") else "lat" if name.startswith("LATIN") else "other")
    return unicodedata.category(char), script


def text_stats(chat: Chat) -> TextStats:
    texts = [text for _, text in chat.messages]
    combined = "\n".join(texts)
    counts = Counter()
    for char, count in Counter("".join(texts)).items():
        category, script = char_type(char)
        counts["letters"] += count * char.isalpha()
        counts["upper"] += count * (char.isalpha() and char.isupper())
        counts["digits"] += count * char.isdecimal()
        counts["punct"] += count * (category.startswith("P"))
        counts["symbols"] += count * (category.startswith("S"))
        counts["special"] += count * (category[0] in "SC" and not char.isspace())
        counts[script] += count * char.isalpha()
        counts["bang"] += count * (char == "!")
        counts["question"] += count * (char == "?")
        counts["nonprintable"] += count * (not char.isprintable() and char not in "\r\n\t")
    markers = {role: set() for role in (False, True)}
    for side, text in chat.messages:
        markers[side].update(match.casefold() for match in PLACEHOLDER.findall(text))
    counts.update({
        "ellipsis": bool(re.search(r"\.{3,}|…", combined)),
        "html": bool(HTML.search(combined)), "url": bool(URL.search(combined)),
        "emoji": bool(EMOJI.search(combined)), "newline": any("\n" in text or "\r" in text for text in texts),
        "replacement": "\ufffd" in combined,
        "mojibake_hint": bool(re.search(r"(?:[ÐÑ][\u0080-\u00bf]){2,}|(?:[РС][^\x00-\x7f]){5,}", combined)),
        "mixed_scripts": bool(counts["cyr"] and counts["lat"]),
        "latin_letters_only": bool(counts["lat"] and counts["letters"] == counts["lat"]),
        "no_letters": not counts["letters"],
        "empty_messages": sum(not text.strip() for text in texts),
        "placeholder": any(markers.values()),
    })
    buyer = [text for side, text in chat.messages if not side]
    return TextStats(sum(map(len, texts)), sum(len(TOKEN.findall(text)) for text in texts),
                     sum(sum(bool(part.strip()) for part in SENTENCE.split(text)) for text in texts),
                     len(texts), sum(map(len, buyer)), len(buyer), counts,
                     {role: frozenset(names) for role, names in markers.items()})


def report_text(name: str, stats: list[TextStats]) -> None:
    counts = Counter()
    for row in stats:
        counts.update(row.counts)
    chars = sum(row.chars for row in stats)
    print(f"  {name}: n={len(stats):,}")
    for field in ("chars", "words", "sentences", "turns", "buyer_chars"):
        print(f"    {field}: {distribution(getattr(row, field) for row in stats)}")
    print("    Character shares:",
          " | ".join(f"{key}={rate(counts[key], chars)}"
                     for key in ("digits", "punct", "symbols", "special", "bang", "question")),
          f"| uppercase/letters={rate(counts['upper'], counts['letters'])}")
    print("    Dialogue shares:",
          " | ".join(f"{key}={rate(counts[key], len(stats))}"
                     for key in ("ellipsis", "html", "placeholder", "url", "emoji", "newline",
                                 "replacement", "mojibake_hint", "mixed_scripts", "latin_letters_only",
                                 "no_letters")),
          f"| nonprintable/char={rate(counts['nonprintable'], chars)}")
    print(f"    Empty messages={counts['empty_messages']:,}; "
          f"without buyer turns={sum(row.buyer_turns == 0 for row in stats):,}")
    for role, label in ((False, "buyer"), (True, "seller")):
        tags = Counter(tag for row in stats for tag in row.markers[role])
        values = [f"{tag}={count:,} ({rate(count, len(stats))})" for tag, count in sorted(tags.items())]
        print(f"    Avito placeholders from {label}: {', '.join(values) or '—'}")


def report_metadata(data: Dataset, stats: list[TextStats]) -> None:
    print(f"\n6. METADATA × TEXT | {data.name.upper()}")
    verticals = defaultdict(list)
    for chat, row in zip(data.chats, stats):
        verticals[chat.vertical].append((chat, row))
    print("  vertical | share | price rate | mean chars total/buyer/seller | median words | % with placeholder")
    for vertical, rows in sorted(verticals.items()):
        n = len(rows)
        targets = [is_price(chat.target) for chat, _ in rows if present(chat.target)]
        chars = sum(row.chars for _, row in rows)
        buyer = sum(row.buyer_chars for _, row in rows)
        print(f"  {vertical!r} | {rate(n, len(stats))} | {rate(sum(targets), len(targets))} | "
              f"{chars / n:.1f}/{buyer / n:.1f}/{(chars - buyer) / n:.1f} | "
              f"{median(row.words for _, row in rows):g} | "
              f"{rate(sum(row.counts['placeholder'] for _, row in rows), n)}")
    labeled = [(chat, row) for chat, row in zip(data.chats, stats) if present(chat.target)]
    if not labeled:
        return
    table = Counter((chat.vertical, is_price(chat.target)) for chat, _ in labeled)
    print(f"  MI(vertical; price presence)={mutual_information(table):.5f} bits")
    extra = [field for field in data.fields if field not in {"chat_id", "vertical", "payload", "target"}]
    for field in extra:
        pairs = [(row[field], is_price(chat.target)) for row, chat in zip(data.rows, data.chats)
                 if present(row[field]) and present(chat.target)]
        if pairs:
            unique = len({value for value, _ in pairs})
            print(f"  MI({field}; price presence)={mutual_information(Counter(pairs)):.5f} bits "
                  f"(raw categories, distinct={unique:,}, n={len(pairs):,}; high cardinality can inflate MI)")
    labels = [is_price(chat.target) for chat, _ in labeled]
    print("  Pearson r with price presence (descriptive, unadjusted):")
    for field in ("chars", "words", "sentences", "turns", "buyer_chars", "buyer_turns"):
        r = pearson([getattr(row, field) for _, row in labeled], labels)
        print(f"    {field}: {r:+.4f}" if r is not None else f"    {field}: —")
    print("  Within vertical: feature frequency in PRICE/NONE, respectively")
    for vertical, rows in sorted(verticals.items()):
        by_label = {True: Counter(), False: Counter()}
        for chat, row in rows:
            if not present(chat.target):
                continue
            counts = by_label[is_price(chat.target)]
            counts["n"] += 1
            counts["placeholder"] += row.counts["placeholder"]
            token_lists = [word_tokens(PLACEHOLDER.sub(" ", text), keep_digits=False)
                           for side, text in chat.messages if not side]
            counts["buyer two numeric tokens"] += sum(tokens.count("<NUM>") for tokens in token_lists) >= 2
            counts["buyer 'за <NUM>'"] += any(("за", "<NUM>") in zip(tokens, tokens[1:])
                                               for tokens in token_lists)
        print(f"    {vertical!r}: " + " | ".join(
            f"{signal}={rate(by_label[True][signal], by_label[True]['n'])}/"
            f"{rate(by_label[False][signal], by_label[False]['n'])}"
            for signal in ("placeholder", "buyer two numeric tokens", "buyer 'за <NUM>'")
        ))


def word_tokens(text: str, keep_digits: bool) -> list[str]:
    tokens = TOKEN.findall(normalized(text))
    return [token if keep_digits or not token[0].isdecimal() else "<NUM>" for token in tokens]


def dialogue_ngrams(chat: Chat, seller: bool, keep_digits: bool) -> set[tuple[str, ...]]:
    grams = set()
    for side, text in chat.messages:
        if side == seller:
            tokens = word_tokens(text, keep_digits)
            for n in (1, 2, 3):
                grams.update(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    return grams


def rank_grams(overall: Counter, group: Counter, size: int, total: int, minimum: int, top: int) -> list:
    if not 0 < size < total:
        return [[], [], []]

    def candidates(n: int):
        for gram, inside in group.items():
            frequency = overall[gram]
            if len(gram) != n or frequency < minimum or inside * total <= frequency * size:
                continue
            outside = frequency - inside
            cells = (inside, size - inside, outside, total - size - outside)
            margins = (size * frequency, size * (total - frequency),
                       (total - size) * frequency, (total - size) * (total - frequency))
            mi = sum(cell / total * log2(cell * total / margin)
                     for cell, margin in zip(cells, margins) if cell)
            yield mi, inside, gram, outside

    return [heapq.nsmallest(top, candidates(n), key=lambda row: (-row[0], -row[1], row[2]))
            for n in (1, 2, 3)]


def format_grams(items: list) -> str:
    return "; ".join(f"{' '.join(gram)} [{weight:.5f}; {inside}/{outside}]"
                     for weight, inside, gram, outside in items) or "—"


def report_vocabulary(train: Dataset, test: Dataset | None, targets: Counter, args) -> None:
    print("\n7. VOCABULARY | enrichment by dialogue-level mutual information in bits")
    print("  Each result shows [MI; dialogues in class/outside class containing the n-gram].")
    print(f"  N-grams stay within a single message; min global document frequency={args.min_df}; "
          f"digits={'retained' if args.keep_digits else 'masked as <NUM>'}.")
    raw = [value for value, _ in targets.most_common() if value != NO_PRICE]
    chosen = set(raw if args.all_targets else raw[:args.top_targets]) | set(args.target_value)
    for value in sorted(chosen - targets.keys()):
        print(f"  Requested exact value {value!r} is absent from train.")
    chosen.intersection_update(targets)
    chosen.discard(NO_PRICE)
    labeled = [chat for chat in train.chats if present(chat.target)]
    total = len(labeled)
    for seller in (False, True):
        role = "seller" if seller else "buyer"
        overall, positive = Counter(), Counter()
        exact = defaultdict(Counter)
        verticals = defaultdict(Counter)
        for chat in labeled:
            grams = dialogue_ngrams(chat, seller, args.keep_digits)
            overall.update(grams)
            if is_price(chat.target):
                positive.update(grams)
            if chat.target in chosen:
                exact[chat.target].update(grams)
            verticals[chat.vertical].update(gram for gram in grams if len(gram) == 1)
        print(f"  {role}: {len(overall):,} unique n-grams")
        classes = [("PRICE", total - targets[NO_PRICE], positive),
                   (NO_PRICE, targets[NO_PRICE], overall - positive)]
        classes.extend((repr(value), targets[value], exact[value])
                       for value in sorted(chosen, key=lambda value: (-targets[value], value)))
        for name, count, group in classes:
            items = rank_grams(overall, group, count, total, args.min_df, args.top)
            print(f"    {name} (n={count:,})" + (" [low support]" if count < args.min_df else ""))
            for n, best in enumerate(items, start=1):
                print(f"      {n}-gram: {format_grams(best)}")
        vertical_counts = Counter(chat.vertical for chat in labeled)
        print(f"    {role} vocabulary by vertical (one vertical vs. all other train dialogues):")
        for vertical, counts in sorted(verticals.items()):
            best, _, _ = rank_grams(overall, counts, vertical_counts[vertical], total, args.min_df, args.top)
            print(f"      {vertical!r}: {format_grams(best)}")
        if test:
            train_words = document_words(train, seller, args.keep_digits)
            test_words = document_words(test, seller, args.keep_digits)
            combined = train_words + test_words
            size = len(test.chats)
            best, _, _ = rank_grams(combined, test_words, size, size + len(train.chats), args.min_df, args.top)
            print(f"    {role} vocabulary enriched in test vs train: {format_grams(best)}")
            best, _, _ = rank_grams(combined, train_words, len(train.chats),
                                    size + len(train.chats), args.min_df, args.top)
            print(f"    {role} vocabulary enriched in train vs test: {format_grams(best)}")


def document_words(data: Dataset, seller: bool, keep_digits: bool) -> Counter:
    counts = Counter()
    for chat in data.chats:
        counts.update({(token,) for side, text in chat.messages if side == seller
                       for token in word_tokens(text, keep_digits)})
    return counts


def report_examples(train: Dataset, stats: list[TextStats], limit: int) -> None:
    if not limit:
        return
    print(f"\n8. LOCAL EXAMPLES | up to {limit}, original train text, excerpts")
    used = set()
    selected = []

    def pick(label, indices):
        for index in indices:
            if index not in used:
                used.add(index)
                selected.append((label, index))
                break

    for label in (NO_PRICE, "PRICE"):
        group = [i for i, chat in enumerate(train.chats) if present(chat.target)
                 and is_price(chat.target) == (label == "PRICE")]
        by_length = sorted(group, key=lambda i: (stats[i].chars, i))
        pick(f"{label}: shortest", by_length)
        pick(f"{label}: longest", reversed(by_length))
        if by_length:
            middle = median(stats[i].chars for i in by_length)
            typical = sorted(by_length, key=lambda i: (abs(stats[i].chars - middle), i))
            pick(f"{label}: near median length", typical)
            if limit > 12:
                pick(f"{label}: another near median length", typical)
    price_rows = [(i, chat, chat.target) for i, chat in enumerate(train.chats) if is_price(chat.target)]
    for case in ("seller_only", "nowhere", "buyer_substring_only"):
        pick(f"PRICE: {case}", (i for i, chat, target in price_rows if occurrence(chat, target) == case))
    pick("PRICE: target without digits",
         (i for i, _, target in price_rows if not any(char.isdecimal() for char in target)))
    pick("Any label: no buyer turns", (i for i, row in enumerate(stats) if not row.buyer_turns))
    pick("Any label: mixed scripts", (i for i, row in enumerate(stats) if row.counts["mixed_scripts"]))
    while len(selected) < limit and len(used) < len(train.chats):
        pick("Additional train example", range(len(train.chats)))
    for label, i in selected[:limit]:
        chat = train.chats[i]
        print(f"\n  {label} | row={i + 1}, vertical={chat.vertical!r}, "
              f"target={chat.target!r}, turns={len(chat.messages)}, chars={stats[i].chars}")
        indices = set(range(min(4, len(chat.messages))))
        indices.update(range(max(0, len(chat.messages) - 2), len(chat.messages)))
        target_turns = [j for j, (_, text) in enumerate(chat.messages)
                        if is_price(chat.target) and chat.target in text]
        indices.update(target_turns[:2])
        for j in sorted(indices):
            side, text = chat.messages[j]
            offset = text.find(chat.target) if is_price(chat.target) else -1
            start = max(0, offset - 80)
            excerpt = ("…" if start else "") + text[start:start + 240]
            if start + 240 < len(text):
                excerpt += "…"
            print(f"    [{j + 1}] {'seller' if side else 'buyer'} {excerpt!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--top", type=int, default=8, help="number of items in each ranking")
    parser.add_argument("--min-df", type=int, default=15, help="minimum n-gram document frequency")
    parser.add_argument("--top-targets", type=int, default=3, help="number of exact price classes to rank")
    parser.add_argument("--target-value", action="append", default=[], help="extra exact target value to rank")
    parser.add_argument("--all-targets", action="store_true", help="rank every exact target (very long report)")
    parser.add_argument("--keep-digits", action="store_true", help="retain digit tokens in vocabulary audit")
    parser.add_argument("--examples", type=int, default=12, help="number of real train examples; use 0 to hide")
    args = parser.parse_args()
    if min(args.top, args.min_df) < 1 or args.top_targets < 0 or not 0 <= args.examples <= 15:
        parser.error("--top and --min-df must be positive; --top-targets ≥ 0; --examples between 0 and 15")
    csv.field_size_limit(16 * 1024 * 1024)
    try:
        train = load(args.data_dir / "train.csv", labeled=True)
        test_path = args.data_dir / "test.csv"
        test = load(test_path, labeled=False) if test_path.exists() else None
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"Could not read dataset: {exc}\n")
    if test is None:
        print("test.csv unavailable. Reporting train only.")
    datasets = [train, test] if test else [train]
    report_schema(datasets)
    report_duplicates(train, test)
    targets = report_target(train, args.top)
    report_order(train)
    profiles = {data.name: [text_stats(chat) for chat in data.chats] for data in datasets}
    print("\n5. TEXT MICROSCOPY | per dialogue, min/p50/p95/p99/max")
    print("  Words use regex tokens; sentences are estimated from punctuation and line breaks.")
    print("  Script and mojibake flags are heuristics; emoji uses broad Unicode ranges.")
    for data in datasets:
        report_text(data.name, profiles[data.name])
    for label in (NO_PRICE, "PRICE"):
        rows = [row for chat, row in zip(train.chats, profiles["train"])
                if present(chat.target) and is_price(chat.target) == (label == "PRICE")]
        report_text(f"train/{label}", rows)
    for data in datasets:
        report_metadata(data, profiles[data.name])
    report_vocabulary(train, test, targets, args)
    report_examples(train, profiles["train"], args.examples)


if __name__ == "__main__":
    main()
