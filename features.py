"""Fold-local, target-free features for Avito dialogues and buyer price spans.

Use fit_feature_fold(chats, train_indices, validation_indices) with fixed fold
indices. Call transform_dialogue and transform_candidates on both partitions
using that fold's returned transformer. Candidate offsets use Python slices on
the original text: a zero-based turn, inclusive start, and exclusive end.
"""

import re
import string
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from math import fsum, hypot, log, log1p
from statistics import median, quantiles
from typing import Iterable, Sequence

from deep_eda import PLACEHOLDER, PLACEHOLDER_NAMES, numeric_amount, word_tokens
from eda import CYRILLIC, LATIN, VERTICALS, Chat, normalized


AMOUNT_TOKEN = re.compile(r"\d+(?:[.,]\d+)*")
FOR_PRICE = re.compile(r"\bза\s*[:=]?\s*$", re.I)
LIMIT = re.compile(r"\b(?:максимум|бюджет|не\s+больше|не\s+выше|до)\s*[:=]?\s*$", re.I)
UPPER_RANGE = re.compile(r"\bот\s+\d.{0,28}\bдо\s*$", re.I)
OFFER = re.compile(
    r"\b(?:отдадите|отда[её]те|заберу|забрать|куплю|возьму|возьм[её]те|"
    r"уступите|договоримся|готов(?:а)?|предложить|рассмотрите)\b", re.I
)
ASK = re.compile(r"\bсколько\s+(?:стоит|будет(?:\s+стоить)?|по\s+цене)\b", re.I)
REFUSAL = re.compile(r"\b(?:нет|не\s+(?:отдам|интересно|подходит)|неинтересно|мало)\b", re.I)
OTHER_AMOUNT = {
    "delivery": re.compile(r"\b(?:доставк\w*|самовывоз\w*|пересылк\w*)\b", re.I),
    "discount": re.compile(r"\b(?:скидк\w*|скинете|сбросите)\b", re.I),
    "trade_in": re.compile(r"\b(?:обмен\w*|доплат\w*)\b", re.I),
}
PUNCTUATION = frozenset(string.punctuation)
GROUP_FIELDS = ("log_buyer_chars", "log_seller_chars", "log_turns", "buyer_numeric_turn_share")
Features = dict[str, float]


@dataclass(frozen=True)
class CandidateSpan:
    turn: int
    start: int
    end: int


@dataclass
class RoleText:
    turns: list[str]
    tokens: Counter
    markers: Counter


def fraction(numerator: int | float, denominator: int | float) -> float:
    return numerator / denominator if denominator else 0.0


def prepare_roles(chat: Chat) -> tuple[RoleText, RoleText]:
    roles = (RoleText([], Counter(), Counter()), RoleText([], Counter(), Counter()))
    for side, original in chat.messages:
        role = roles[int(side)]
        role.markers.update(name.casefold() for name in PLACEHOLDER.findall(original))
        clean = PLACEHOLDER.sub(" ", original).strip()
        role.turns.append(clean)
        role.tokens.update(word_tokens(clean, keep_digits=False))
    return roles


def role_fields(role: RoleText, prefix: str) -> Features:
    text = "".join(role.turns)
    chars = len(text)
    letters = sum(char.isalpha() for char in text)
    n = len(role.turns)
    params = {
        f"{prefix}_chars": float(chars),
        f"{prefix}_turns": float(n),
        f"{prefix}_words_per_turn": fraction(role.tokens.total(), n),
        f"{prefix}_letters_per_word": fraction(letters, role.tokens.total()),
        f"{prefix}_digit_share": fraction(sum(char.isdecimal() for char in text), chars),
        f"{prefix}_caps_share": fraction(sum(char.isalpha() and char.isupper() for char in text), letters),
        f"{prefix}_punct_share": fraction(sum(
            char in PUNCTUATION or unicodedata.category(char).startswith("P") for char in text
        ), chars),
        f"{prefix}_question_share": fraction(text.count("?"), chars),
        f"{prefix}_newline_share": fraction(text.count("\n"), chars),
        f"{prefix}_mixed_scripts": float(bool(CYRILLIC.search(text) and LATIN.search(text))),
        f"{prefix}_numeric_tokens": float(role.tokens["<NUM>"]),
        f"{prefix}_numeric_turn_share": fraction(sum(bool(AMOUNT_TOKEN.search(t)) for t in role.turns), n),
        f"{prefix}_has_marker": float(bool(role.markers)),
    }
    params.update({f"{prefix}_marker_{name}": float(role.markers[name]) for name in PLACEHOLDER_NAMES})
    return params


def group_fields(buyer: RoleText, seller: RoleText) -> Features:
    return {
        "log_buyer_chars": log1p(sum(map(len, buyer.turns))),
        "log_seller_chars": log1p(sum(map(len, seller.turns))),
        "log_turns": log1p(len(buyer.turns) + len(seller.turns)),
        "buyer_numeric_turn_share": fraction(
            sum(bool(AMOUNT_TOKEN.search(text)) for text in buyer.turns), len(buyer.turns)
        ),
    }


def robust_profile(samples: list[Features]) -> dict[str, tuple[float, float]]:
    profile = {}
    for name in GROUP_FIELDS:
        values = [sample[name] for sample in samples]
        spread = 0.0
        if len(values) >= 2:
            low, _, high = quantiles(values, n=4, method="inclusive")
            spread = high - low
        # A constant group has no meaningful scale, so use a unit scale.
        profile[name] = (median(values), spread if spread > 0 else 1.0)
    return profile


def fit_features(
    train: Iterable[Chat], *, min_df: int = 5, min_vertical_count: int = 20
) -> "FittedFeatures":
    """Fit IDF and vertical profiles using the supplied training dialogues."""
    if min_df < 1 or min_vertical_count < 1:
        raise ValueError("min_df and min_vertical_count must be positive")
    by_vertical = defaultdict(list)
    samples = []
    document_frequencies = Counter()
    for chat in train:
        buyer, seller = prepare_roles(chat)
        document_frequencies.update(buyer.tokens.keys() | seller.tokens.keys())
        values = group_fields(buyer, seller)
        by_vertical[chat.vertical].append(values)
        samples.append(values)
    if not samples:
        raise ValueError("At least one training dialogue is required")
    idf = {token: 1 + log((1 + len(samples)) / (1 + df))
           for token, df in document_frequencies.items() if df >= min_df}
    profiles = {vertical: robust_profile(items) for vertical, items in by_vertical.items()
                if len(items) >= min_vertical_count}
    return FittedFeatures(idf, profiles, robust_profile(samples))


def dialogue_keys(chats: Iterable[Chat]) -> tuple[set[str], set[tuple]]:
    ids, text_keys = set(), set()
    for chat in chats:
        if chat.chat_id.strip():
            ids.add(chat.chat_id)
        if chat.messages:
            text_keys.add(tuple((side, normalized(text)) for side, text in chat.messages))
    return ids, text_keys


def fit_feature_fold(
    chats: Sequence[Chat], train_indices: Iterable[int], validation_indices: Iterable[int],
    *, min_df: int = 5, min_vertical_count: int = 20
) -> "FittedFeatures":
    """Fit on training indices and check that duplicate groups respect the split."""
    train_indices, validation_indices = set(train_indices), set(validation_indices)
    if not train_indices or not validation_indices:
        raise ValueError("Training and validation partitions must both be nonempty")
    if train_indices & validation_indices:
        raise ValueError("Training and validation indices overlap")
    if any(not 0 <= index < len(chats) for index in train_indices | validation_indices):
        raise IndexError("Fold indices are outside the dataset")
    train = [chats[index] for index in sorted(train_indices)]
    train_ids, train_texts = dialogue_keys(train)
    val_ids, val_texts = dialogue_keys(chats[index] for index in sorted(validation_indices))
    if train_ids & val_ids or train_texts & val_texts:
        raise ValueError("A chat ID or normalized dialogue crosses the fold boundary")
    return fit_features(train, min_df=min_df, min_vertical_count=min_vertical_count)


@dataclass
class FittedFeatures:
    idf: dict[str, float]
    vertical_profiles: dict[str, dict[str, tuple[float, float]]]
    global_profile: dict[str, tuple[float, float]]

    def cosine(self, left: Counter, right: Counter) -> float:
        a = {token: (1 + log(count)) * self.idf[token] for token, count in left.items()
             if token in self.idf}
        b = {token: (1 + log(count)) * self.idf[token] for token, count in right.items()
             if token in self.idf}
        dot = fsum(a[token] * b[token] for token in a.keys() & b.keys())
        return fraction(dot, hypot(*a.values()) * hypot(*b.values()))

    def transform_dialogue(self, chat: Chat) -> Features:
        buyer, seller = prepare_roles(chat)
        fields = group_fields(buyer, seller)
        profile = self.vertical_profiles.get(chat.vertical, self.global_profile)
        result = {f"vertical_{name}": float(chat.vertical == name) for name in VERTICALS}
        result["vertical_unknown"] = float(chat.vertical not in VERTICALS)
        result.update(role_fields(buyer, "buyer"))
        result.update(role_fields(seller, "seller"))
        result.update({f"{name}_vs_vertical": (value - profile[name][0]) / profile[name][1]
                       for name, value in fields.items()})
        total_chars = result["buyer_chars"] + result["seller_chars"]
        result["buyer_char_share"] = fraction(result["buyer_chars"], total_chars)
        result["buyer_turn_share"] = fraction(len(buyer.turns), len(chat.messages))
        result["buyer_asks_cost"] = float(any(ASK.search(text) for text in buyer.turns))
        refusals = sum(bool(REFUSAL.search(text)) for text in seller.turns)
        result["seller_refusal_turn_share"] = fraction(refusals, len(seller.turns))
        result["role_word_cosine"] = self.cosine(buyer.tokens, seller.tokens)
        has_marker = bool(buyer.markers or seller.markers)
        for vertical in VERTICALS:
            result[f"marker_in_{vertical}"] = float(has_marker and chat.vertical == vertical)
        return result

    def transform_candidates(self, chat: Chat, spans: Sequence[CandidateSpan]) -> list[Features]:
        """Return dialogue and candidate features, in the order of the input spans."""
        if not spans:
            return []
        messages = chat.messages
        prepared = []
        for span in spans:
            if not 0 <= span.turn < len(messages):
                raise ValueError(f"Candidate has invalid turn: {span}")
            side, text = messages[span.turn]
            if side or not 0 <= span.start < span.end <= len(text):
                raise ValueError(f"Candidate must be a nonempty buyer text span: {span}")
            surface = text[span.start:span.end]
            if not surface.strip():
                raise ValueError(f"Candidate contains only whitespace: {span}")
            overlaps_marker = any(
                span.start < match.end() and match.start() < span.end for match in PLACEHOLDER.finditer(text)
            )
            parsed = None if overlaps_marker else numeric_amount(surface)
            prepared.append((span, surface, overlaps_marker, parsed))

        base = self.transform_dialogue(chat)
        by_unit: dict[str, set[Decimal]] = defaultdict(set)
        for _, _, _, parsed in prepared:
            if parsed:
                kind, amount = parsed
                by_unit["bare" if kind == "bare_number" else "explicit"].add(amount)
        ranked = {unit: {amount: i for i, amount in enumerate(sorted(amounts))}
                  for unit, amounts in by_unit.items()}

        results = []
        for span, surface, overlaps_marker, parsed in prepared:
            text = messages[span.turn][1]
            masked = PLACEHOLDER.sub(lambda match: " " * len(match.group()), text)
            before = masked[max(0, span.start - 72):span.start]
            after = masked[span.end:span.end + 72]
            context = before + " " + after
            earlier_seller = next((t for side, t in reversed(messages[:span.turn]) if side), None)
            later_seller = next((t for side, t in messages[span.turn + 1:] if side), None)
            tokens = Counter(word_tokens(masked, keep_digits=False))
            has_for = bool(FOR_PRICE.search(before))
            has_offer = bool(OFFER.search(context))
            has_limit = bool(LIMIT.search(before))
            position = fraction(span.turn, len(messages) - 1)
            candidate = dict(base)
            candidate.update({
                "candidate_count": float(len(spans)),
                "candidate_turn_position": position,
                "candidate_message_position": fraction(span.start, len(text)),
                "candidate_is_first_buyer_turn": float(all(side for side, _ in messages[:span.turn])),
                "candidate_chars": float(len(surface)),
                "candidate_no_digits": float(not AMOUNT_TOKEN.search(masked[span.start:span.end])),
                "candidate_inside_marker": float(overlaps_marker),
                "candidate_for_prefix": float(has_for),
                "candidate_limit_prefix": float(has_limit),
                "candidate_range_upper_cue": float(bool(UPPER_RANGE.search(before))),
                "candidate_offer_context": float(has_offer),
                "candidate_asked_cost": float(bool(ASK.search(context))),
                "candidate_for_and_offer": float(has_for and has_offer),
                "candidate_offer_in_first_half": float(has_offer and position < 0.5),
                "candidate_has_earlier_seller": float(earlier_seller is not None),
                "candidate_has_later_seller": float(later_seller is not None),
                "candidate_later_seller_refusal": float(bool(REFUSAL.search(later_seller or ""))),
            })
            for name, pattern in OTHER_AMOUNT.items():
                candidate[f"candidate_{name}_context"] = float(bool(pattern.search(context)))
            exact = None if overlaps_marker else re.compile(r"(?<!\w)" + re.escape(normalized(surface)) + r"(?!\w)")
            for label, reply in (("earlier", earlier_seller), ("later", later_seller)):
                clean = PLACEHOLDER.sub(" ", reply or "")
                repeats = exact is not None and exact.search(normalized(clean)) is not None
                candidate[f"candidate_{label}_seller_repeats_surface"] = float(repeats)
                candidate[f"candidate_{label}_seller_cosine"] = self.cosine(
                    tokens, Counter(word_tokens(clean, keep_digits=False))
                )
            for kind in ("bare_number", "explicit_rub", "explicit_scale"):
                candidate[f"candidate_amount_{kind}"] = float(parsed is not None and parsed[0] == kind)
            candidate["candidate_amount_log"] = 0.0
            candidate["candidate_amount_relative_rank"] = 0.0
            candidate["candidate_amount_comparable_count"] = 0.0
            candidate["candidate_is_largest_comparable"] = 0.0
            if parsed:
                kind, amount = parsed
                ranks = ranked["bare" if kind == "bare_number" else "explicit"]
                candidate["candidate_amount_log"] = float((amount + 1).ln())
                candidate["candidate_amount_relative_rank"] = fraction(ranks[amount], len(ranks) - 1)
                candidate["candidate_amount_comparable_count"] = float(len(ranks))
                is_largest = len(ranks) > 1 and ranks[amount] == len(ranks) - 1
                candidate["candidate_is_largest_comparable"] = float(is_largest)
            results.append(candidate)
        return results
