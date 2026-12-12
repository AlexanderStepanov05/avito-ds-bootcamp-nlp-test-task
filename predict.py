"""Reproduce the submitted price extraction pipeline on the original Avito files."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from baseline import load_chats, score, write_answer
from candidates import mask_placeholders, surface
from eda import NO_PRICE
from features import CandidateSpan
from final_ranker import cutoff, decide, get_records, locate_buyer_span, ready, train, values
from offer_context import frozen


ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "replay"
FOLD = ROOT / "splits/rubert-fold0.json"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_replay(part):
    with gzip.open(REPLAY / f"{part}.json.gz", "rt", encoding="utf-8") as file:
        return json.load(file)


def literal(chat, coordinates):
    if coordinates is None:
        return NO_PRICE
    turn, start, end = coordinates
    seller, text = chat.messages[turn]
    if seller or not 0 <= start < end <= len(text):
        raise ValueError(f"Invalid buyer span for chat {chat.chat_id}")
    value = surface(chat, CandidateSpan(turn, start, end))
    if value != mask_placeholders(value) or value != value.strip():
        raise ValueError(f"Invalid price text for chat {chat.chat_id}")
    return value


def load_streams(chats, rows):
    if len(rows) != len(chats):
        raise ValueError("QA score row count differs from the original split")
    return [
        [dict((literal(chat, coords), value) for coords, value in options)
         for chat, options in zip(chats, stream, strict=True)]
        for stream in zip(*rows, strict=True)
    ]


def restore(chats, record):
    estimates = {i: literal(chats[i], bounds) for i, bounds in record["base"]}
    for index, bounds in record["review"]:
        if index not in estimates:
            raise ValueError("Review index is outside the prediction split")
        estimates[index] = literal(chats[index], bounds)
    return estimates


def run(args):
    with (REPLAY / "manifest.json").open(encoding="utf-8") as file:
        manifest = json.load(file)
    for part in ("train", "val", "test"):
        source = args.data_dir / f"{part}.csv"
        if part == "val" and not args.validate:
            continue
        if digest(source) != manifest["input_sha256"][part]:
            raise ValueError(f"{part}.csv differs from the original file used for the submission")

    _, _, cal = frozen(args.data_dir, FOLD)
    cached = load_streams(cal, read_replay("cal")["scores"])
    ranking = ready(cached)
    thresholds = cutoff(cal, ranking, range(len(cal)))
    training = get_records(cal, cached, ranking, thresholds, range(len(cal)))
    model = train(cal, training)

    def predict(part, chats):
        state = read_replay(part)
        previous = restore(chats, state)
        protected = set(state["protected"])
        eligible = [
            i for i in previous
            if i not in protected and chats[i].vertical in manifest["gate"]
        ]
        streams = load_streams(chats, state["scores"])
        candidates = get_records(chats, streams, ready(streams), thresholds, eligible, previous)
        return decide(chats, previous, values(model, candidates), manifest["gate"])

    if args.validate:
        val = load_chats(args.data_dir / "val.csv", labeled=True)
        predictions = predict("val", val)
        macro, by = score([val[i] for i in predictions], list(predictions.values()))
        print(f"Validation macro-F1 {macro:.8f}")
        print({category: round(stats[0], 6) for category, stats in by.items()})
        if abs(macro - manifest["local_macro_f1"]) > 1e-12:
            raise ValueError("Validation result differs from the submitted run")

    test = load_chats(args.data_dir / "test.csv", labeled=False)
    predictions = predict("test", test)
    if list(predictions) != list(range(len(test))):
        raise ValueError("Test predictions do not match test order")

    spans = {}
    for chat, price in zip(test, predictions.values(), strict=True):
        if price == NO_PRICE:
            continue
        span = locate_buyer_span(chat, price)
        if span is None:
            raise ValueError(f"Expected a literal buyer price in chat {chat.chat_id}")
        spans[chat.chat_id] = [span]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_answer(args.output, test, list(predictions.values()),
                 allowed_candidates=lambda chat: spans.get(chat.chat_id, []))
    checksum = digest(args.output)
    if checksum != manifest["answer_sha256"]:
        raise ValueError(f"Submission checksum differs from the reference: {checksum}")
    print(f"SHA-256 {checksum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--validate", action="store_true", help="Also reproduce the development validation score")
    csv.field_size_limit(16 * 1024 * 1024)
    with threadpool_limits(limits=1):
        run(parser.parse_args())


if __name__ == "__main__":
    main()
