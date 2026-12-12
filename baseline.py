"""Train the Avito extractive baseline, evaluate it, and write answer.csv."""

import argparse
import csv
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from math import sqrt
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MaxAbsScaler
from threadpoolctl import threadpool_limits

from candidates import RANGE_LEFT, RANGE_RIGHT, candidates, mask_placeholders, surface
from deep_eda import load
from eda import NO_PRICE, VERTICALS, Chat, is_price, normalized
from features import CandidateSpan, Features, FittedFeatures, dialogue_keys, fit_feature_fold, fit_features


SEED = 42
FOLDS = 5
DIGIT = re.compile(r"\d")
OTHER_NUMBERS = re.compile(r"\d+")
LEXICAL = "tfidf"
FULL = "tfidf_features"
Prediction = tuple[str, float]


@dataclass
class Rows:
    views: list[str]
    fields: list[Features]
    spellings: list[str]
    offsets: list[int]


@dataclass
class Model:
    word: TfidfVectorizer
    char: TfidfVectorizer
    vectorizer: DictVectorizer
    scaler: MaxAbsScaler
    estimators: dict[str, LogisticRegression]

    def best_predictions(self, rows: Rows) -> dict[str, list[Prediction]]:
        count = len(rows.offsets) - 1
        if not rows.views:
            return {name: [(NO_PRICE, float("-inf"))] * count for name in self.estimators}
        lexical = hstack([self.word.transform(rows.views), self.char.transform(rows.views)], format="csr")
        structural = self.scaler.transform(self.vectorizer.transform(rows.fields))
        matrices = {LEXICAL: lexical, FULL: hstack([lexical, structural], format="csr")}
        predictions = {}
        for name, estimator in self.estimators.items():
            scores = estimator.decision_function(matrices[name])
            best = []
            for start, end in zip(rows.offsets, rows.offsets[1:]):
                if start == end:
                    best.append((NO_PRICE, float("-inf")))
                    continue
                index = start + int(np.argmax(scores[start:end]))
                best.append((rows.spellings[index], float(scores[index])))
            predictions[name] = best
        return predictions


def groups(chats: list[Chat]) -> list[int]:
    parent = list(range(len(chats)))
    seen = {}

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, chat in enumerate(chats):
        keys = []
        if chat.chat_id.strip():
            keys.append(("id", chat.chat_id))
        if chat.messages:
            keys.append(("dialogue", tuple((side, normalized(text)) for side, text in chat.messages)))
        for key in keys:
            a, b = root(index), root(seen.setdefault(key, index))
            parent[max(a, b)] = min(a, b)
    return [root(index) for index in range(len(chats))]


def clean_indices(chats: list[Chat], indices) -> list[int]:
    exact = defaultdict(dict)
    for index in indices:
        chat = chats[index]
        if chat.target and chat.target.strip():
            exact[chat.vertical, chat.messages].setdefault(chat.target, index)
    # Keep one representative of exact duplicates. Skip contradictory exact inputs.
    return sorted(next(iter(labels.values())) for labels in exact.values() if len(labels) == 1)


def make_rows(
    chats: list[Chat], spans: list[list[CandidateSpan]], indices, fitted: FittedFeatures
) -> Rows:
    rows = Rows([], [], [], [0])
    for index in indices:
        chat, choices = chats[index], spans[index]
        structured = fitted.transform_candidates(chat, choices)
        masked = {}
        for span, fields in zip(choices, structured):
            raw = surface(chat, span)
            if span.turn not in masked:
                masked[span.turn] = mask_placeholders(chat.messages[span.turn][1])
            text = masked[span.turn]
            left = text[max(0, span.start - 72):span.start]
            right = text[span.end:span.end + 72]
            word_shape = DIGIT.sub("0", raw)
            context = f"{OTHER_NUMBERS.sub('0', left)} startprice {word_shape} endprice {OTHER_NUMBERS.sub('0', right)}"
            rows.views.append(normalized(context))
            rows.spellings.append(raw)
            fields = {
                name: float(np.sign(value) * np.log1p(abs(value))) if abs(value) > 1 else value
                for name, value in fields.items()
            }
            fields.update({
                "candidate_digit_count": float(sum(char.isdecimal() for char in raw)),
                "candidate_group_space": float(bool(re.search(r"\d[^\S\r\n]+\d", raw))),
                "candidate_decimal_separator": float(bool(re.search(r"\d[.,]\d", raw))),
                "candidate_ends_with_period": float(raw.endswith(".")),
                "candidate_left_alnum": float(bool(left and left[-1].isalnum())),
                "candidate_right_alnum": float(bool(right and right[0].isalnum())),
                "candidate_dash_range_upper": float(bool(RANGE_LEFT.search(left))),
                "candidate_dash_range_lower": float(bool(RANGE_RIGHT.search(right))),
            })
            rows.fields.append(fields)
        rows.offsets.append(len(rows.views))
    return rows


def train_models(rows: Rows, targets: list[str], names: tuple[str, ...]) -> Model:
    retained, labels, weights = [], [], []
    for target, start, end in zip(targets, rows.offsets, rows.offsets[1:]):
        exact = [rows.spellings[i] == target for i in range(start, end)]
        if start == end or (target != NO_PRICE and not any(exact)):
            continue
        positive = sum(exact)
        negative_weight = 1 / sqrt(end - start)
        for offset, label in enumerate(exact):
            retained.append(start + offset)
            labels.append(label)
            weights.append(1 / positive if label else negative_weight)
    if len(set(labels)) != 2:
        raise ValueError("Both positive and negative training candidates are required")

    text = [rows.views[index] for index in retained]
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=35_000,
                           token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=55_000,
                           sublinear_tf=True, dtype=np.float32)
    lexical = hstack([word.fit_transform(text), char.fit_transform(text)], format="csr")
    vectorizer = DictVectorizer(dtype=np.float32)
    scaler = MaxAbsScaler()
    structural = scaler.fit_transform(vectorizer.fit_transform([rows.fields[index] for index in retained]))
    matrices = {LEXICAL: lexical, FULL: hstack([lexical, structural], format="csr")}
    estimators = {}
    for name in names:
        estimator = LogisticRegression(solver="liblinear", C=5.0, max_iter=500, random_state=SEED)
        estimator.fit(matrices[name], labels, sample_weight=weights)
        estimators[name] = estimator
    return Model(word, char, vectorizer, scaler, estimators)


def decode(best: list[Prediction], threshold: float) -> list[str]:
    return [text if text != NO_PRICE and score >= threshold else NO_PRICE for text, score in best]


def f1(predicted: int, total: int, correct: int) -> float:
    return 2 * correct / (predicted + total) if predicted + total else 0.0


def score(chats: list[Chat], predictions: list[str]) -> tuple[float, dict]:
    if len(chats) != len(predictions):
        raise ValueError("Prediction count differs from reference count")
    totals, predicted, exact = Counter(), Counter(), Counter()
    for chat, text in zip(chats, predictions):
        totals[chat.vertical] += chat.target != NO_PRICE
        predicted[chat.vertical] += text != NO_PRICE
        exact[chat.vertical] += text != NO_PRICE and text == chat.target
    scores = {v: (f1(predicted[v], totals[v], exact[v]), exact[v], predicted[v], totals[v])
              for v in VERTICALS}
    return mean(row[0] for row in scores.values()), scores


def threshold_for(chats: list[Chat], best: list[Prediction]) -> float:
    totals = Counter(chat.vertical for chat in chats if chat.target != NO_PRICE)
    choices = sorted(((value, chat.vertical, text == chat.target)
                      for (text, value), chat in zip(best, chats) if text != NO_PRICE), reverse=True)
    predicted, exact = Counter(), Counter()
    best_threshold, best_score = float("inf"), 0.0
    for threshold, tied in groupby(choices, key=lambda row: row[0]):
        for _, vertical, correct in tied:
            predicted[vertical] += 1
            exact[vertical] += correct
        macro = mean(f1(predicted[v], totals[v], exact[v]) for v in VERTICALS)
        if macro > best_score:
            best_threshold, best_score = threshold, macro
    return best_threshold


def coverage(chats: list[Chat], spans: list[list[CandidateSpan]]) -> tuple[int, int]:
    positives = [(chat, choices) for chat, choices in zip(chats, spans) if is_price(chat.target)]
    return sum(any(surface(chat, span) == chat.target for span in choices) for chat, choices in positives), len(positives)


def report(name: str, chats: list[Chat], guesses: list[str]) -> None:
    macro, metrics = score(chats, guesses)
    parts = [f"{v}={value:.5f} (C={correct}, P={p}, T={t})"
             for v, (value, correct, p, t) in metrics.items()]
    print(f"{name}: macro-F1={macro:.5f} | " + " | ".join(parts), flush=True)


def report_error(val: list[Chat], spans: list[list[CandidateSpan]], predictions: list[str]) -> None:
    errors = Counter()
    for chat, choices, guess in zip(val, spans, predictions):
        if guess == chat.target:
            continue
        if chat.target == NO_PRICE:
            errors["false_offer"] += 1
        elif not any(surface(chat, span) == chat.target for span in choices):
            errors["gold_missing_from_candidates"] += 1
        elif guess == NO_PRICE:
            errors["abstained_with_gold_available"] += 1
        elif guess in chat.target or chat.target in guess:
            errors["wrong_span_with_substring_overlap"] += 1
        else:
            errors["another_amount"] += 1
    print(f"VAL errors by first matching category: {dict(sorted(errors.items()))}", flush=True)


def load_chats(path: Path, labeled: bool) -> list[Chat]:
    data = load(path, labeled)
    fatal_checks = ("irregular_csv_rows", "invalid_payload")
    if any(data.checks[key] for key in fatal_checks):
        raise ValueError(f"{path.name}: malformed inputs {dict(data.checks)}")
    for chat in data.chats:
        if not chat.chat_id.strip() or chat.vertical not in VERTICALS:
            raise ValueError(f"{path.name}: missing ID or unknown vertical")
        if labeled and not (chat.target or "").strip():
            raise ValueError(f"{path.name}: missing labeled target")
    return data.chats


def verify_answer(path: Path, test: list[Chat], *, allowed_candidates=candidates) -> tuple[int, int]:
    expected = {chat.chat_id: chat for chat in test}
    if len(expected) != len(test):
        raise ValueError("test.csv contains duplicate chat IDs")
    seen = set()
    prices = 0
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError("Submission header must be chat_id,target_price")
        for row in reader:
            if len(row) != 2:
                raise ValueError("A submission row has an unexpected number of fields")
            chat_id, price = row
            if chat_id in seen or chat_id not in expected or not price or price != price.strip():
                raise ValueError(f"Unexpected, duplicate or invalid submission row for {chat_id!r}")
            seen.add(chat_id)
            if price != NO_PRICE:
                if not any(price == surface(expected[chat_id], span) for span in allowed_candidates(expected[chat_id])):
                    raise ValueError(f"Price is not an allowed buyer span for {chat_id!r}")
                prices += 1
    if seen != expected.keys():
        raise ValueError("Some test IDs are missing from the submission")
    return len(seen), prices


def write_answer(path: Path, test: list[Chat], predictions: list[str], *, allowed_candidates=candidates) -> None:
    if len(test) != len(predictions):
        raise ValueError("Expected one prediction per test row")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("chat_id", "target_price"))
            writer.writerows((chat.chat_id, text) for chat, text in zip(test, predictions))
        count, prices = verify_answer(temporary, test, allowed_candidates=allowed_candidates)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {path}: {count:,} rows, {prices:,} prices, {count - prices:,} NONE", flush=True)


def run(data_dir: Path, output: Path) -> None:
    train = load_chats(data_dir / "train.csv", labeled=True)
    val = load_chats(data_dir / "val.csv", labeled=True)
    test = load_chats(data_dir / "test.csv", labeled=False)
    train_spans = [candidates(chat) for chat in train]
    val_spans = [candidates(chat) for chat in val]
    for title, chats, spans in (("TRAIN", train, train_spans), ("VAL", val, val_spans)):
        found, total = coverage(chats, spans)
        print(f"{title} exact candidate coverage: {found:,}/{total:,} ({found / max(total, 1):.2%})", flush=True)

    splitter = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    strata = [f"{chat.vertical}/{is_price(chat.target)}" for chat in train]
    oof = {name: [(NO_PRICE, float("-inf"))] * len(train) for name in (LEXICAL, FULL)}
    for fold, (subtrain, holdout) in enumerate(splitter.split(train, strata, groups(train)), 1):
        selected = clean_indices(train, subtrain)
        fitted = fit_feature_fold(train, selected, holdout)
        rows = make_rows(train, train_spans, selected, fitted)
        model = train_models(rows, [train[i].target for i in selected], (LEXICAL, FULL))
        predictions = model.best_predictions(make_rows(train, train_spans, holdout, fitted))
        for name, best in predictions.items():
            for index, value in zip(holdout, best):
                oof[name][index] = value
        print(f"Grouped fold {fold}/{FOLDS}: fit={len(selected):,}, holdout={len(holdout):,}", flush=True)

    thresholds = {name: threshold_for(train, best) for name, best in oof.items()}
    for name, threshold in thresholds.items():
        report(f"TRAIN OOF {name} (threshold selected on these OOF scores: {threshold:.5f})",
               train, decode(oof[name], threshold))

    selected = clean_indices(train, range(len(train)))
    fitted = fit_features(train[i] for i in selected)
    model = train_models(make_rows(train, train_spans, selected, fitted),
                         [train[i].target for i in selected], (LEXICAL, FULL))
    val_predictions = model.best_predictions(make_rows(val, val_spans, range(len(val)), fitted))
    train_ids, train_text = dialogue_keys(train)
    clean_val = []
    for index, chat in enumerate(val):
        ids, texts = dialogue_keys([chat])
        if not (ids & train_ids or texts & train_text):
            clean_val.append(index)
    for name, best in val_predictions.items():
        guesses = decode(best, thresholds[name])
        report(f"VAL {name}", val, guesses)
        report(f"VAL {name} excluding {len(val) - len(clean_val)} overlaps",
               [val[i] for i in clean_val], [guesses[i] for i in clean_val])
    report_error(val, val_spans, decode(val_predictions[FULL], thresholds[FULL]))

    # Freeze the model and OOF threshold before refitting on all labeled dialogues.
    labeled = train + val
    selected = clean_indices(labeled, range(len(labeled)))
    fitted = fit_features(labeled[i] for i in selected)
    model = train_models(make_rows(labeled, train_spans + val_spans, selected, fitted),
                         [labeled[i].target for i in selected], (FULL,))
    test_spans = [candidates(chat) for chat in test]
    best = model.best_predictions(make_rows(test, test_spans, range(len(test)), fitted))[FULL]
    write_answer(output, test, decode(best, thresholds[FULL]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    csv.field_size_limit(16 * 1024 * 1024)
    with threadpool_limits(limits=1):
        run(args.data_dir, args.output)


if __name__ == "__main__":
    main()
