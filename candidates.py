"""Generate possible price spans from buyer messages, preserving original text."""

import re

from deep_eda import PLACEHOLDER
from eda import Chat
from features import CandidateSpan


HORIZONTAL = r"[^\S\r\n]"
NUMERIC = re.compile(r"(?<!\d)\d+(?:[.,]\d+)*")
GROUP_SEPARATOR = r"(?:[^\S\r\n]+|[^\S\r\n]*[.:][^\S\r\n]*)"
GROUPED = re.compile(r"(?<!\d)\d+(?:" + GROUP_SEPARATOR + r"\d{3})+(?:[.,]\d+)?(?!\d)")
MILLION = r"(?:млн\.?|миллион(?:а|ов)?|мильон|милион|лям(?:а|ов)?)"
COMPOUND = re.compile(r"(?<!\w)(?:\d+(?:[.,]\d+)?\s*)?" + MILLION + r"\s*\d+(?:[.,]\d+)?", re.I)
WORD = re.compile(r"[^\W\d_]+")
SCALE = re.compile(
    HORIZONTAL + r"*\.?" + HORIZONTAL + r"*(?:млн|миллион(?:а|ов)?|мильон|милион|мил|млрд|мл|лям(?:а|ов)?|"
    r"лимон|тыс(?:яч(?:а|и|у)?|ч)?|тыщ(?:а|у|и)?|кк|[kктм])(?![^\W\d_])", re.I
)
CURRENCY = re.compile(
    HORIZONTAL + r"*(?:₽|\$|€|(?:рубл(?:ей|я|ь)|руб|р|rub|usd|eur|"
    r"доллар(?:а|ов)?|евро|дирхам(?:а|ов)?|рэ)(?![^\W\d_]))", re.I
)
THOUSAND_RUBLES = re.compile(HORIZONTAL + r"*т\.?" + HORIZONTAL + r"*р(?![^\W\d_])", re.I)
MONTHLY = re.compile(HORIZONTAL + r"*/" + HORIZONTAL + r"*мес(?![^\W\d_])", re.I)
WORD_PHRASE = re.compile(r"\b(?:пол\s+цены|лям\s+чик)\b", re.I)
RANGE_LEFT = re.compile(r"(?:\d|\d\s*[kкт])\s*[-–—]\s*$", re.I)
RANGE_RIGHT = re.compile(r"^\s*[-–—]\s*\d", re.I)
NUMBER_WORDS = frozenset("""
ноль один одна одну одно два две двух три трёх трех четыре четырёх пять шесть семь восемь девять
десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать
девятнадцать двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто
сто сотня сотню сотку сотка двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот
трёхсот трехсот тыща тыщу тыщи тысяча тысячи тысячу тысяч тыс миллион миллиона миллионов
миллиончик милион мильон лям ляма лямов лямон лимон полмиллиона полтора полторы
полтинник пятёрку пятерку пятёрка десятку десятка единичку пару двестиписят пятьсят млн
""".split())


def mask_placeholders(text: str) -> str:
    return PLACEHOLDER.sub(lambda match: " " * len(match.group()), text)


def price_ends(text: str, end: int) -> set[int]:
    """Keep plausible competing endpoints, including abbreviated units."""
    ends = {end}
    for pattern in (SCALE, CURRENCY, THOUSAND_RUBLES, MONTHLY):
        match = pattern.match(text, end)
        if not match:
            continue
        stop = match.end()
        ends.add(stop)
        if text[stop:stop + 1] == ".":
            ends.add(stop + 1)
        if pattern is SCALE or pattern is THOUSAND_RUBLES:
            unit_end = stop + (text[stop:stop + 1] == ".")
            for position in {stop, unit_end}:
                currency = CURRENCY.match(text, position)
                if currency:
                    ends.add(currency.end())
                    if text[currency.end():currency.end() + 1] == ".":
                        ends.add(currency.end() + 1)
    return ends


def word_cores(text: str):
    words = list(WORD.finditer(text))
    for i, word in enumerate(words):
        if word.group().casefold() not in NUMBER_WORDS:
            continue
        yield word.start(), word.end()
        end = word.end()
        for following in words[i + 1:i + 6]:
            if not text[end:following.start()].isspace() or following.group().casefold() not in NUMBER_WORDS:
                break
            end = following.end()
            yield word.start(), end


def candidates(chat: Chat) -> list[CandidateSpan]:
    spans = set()
    for turn, (seller, original) in enumerate(chat.messages):
        if seller:
            continue
        text = mask_placeholders(original)
        cores = {(match.start(), match.end()) for pattern in (NUMERIC, GROUPED, COMPOUND, WORD_PHRASE)
                 for match in pattern.finditer(text)}
        cores.update(word_cores(text))
        markers = list(PLACEHOLDER.finditer(original))
        for start, end in cores:
            ends = price_ends(text, end)
            starts = {start}
            before = text[:start].rstrip()
            if before.endswith(("₽", "$", "€")):
                starts.add(len(before) - 1)
            for left in starts:
                for right in ends:
                    if not any(left < marker.end() and marker.start() < right for marker in markers):
                        spans.add((turn, left, right))
    return [CandidateSpan(*span) for span in sorted(spans)]


def surface(chat: Chat, span: CandidateSpan) -> str:
    return chat.messages[span.turn][1][span.start:span.end]
