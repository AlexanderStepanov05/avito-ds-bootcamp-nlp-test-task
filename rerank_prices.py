"""Extract numeric and dialogue-context features for the final ranker."""

import re

import numpy as np

from candidates import RANGE_LEFT, RANGE_RIGHT, mask_placeholders
from deep_eda import numeric_amount
from eda import VERTICALS
from features import FOR_PRICE, LIMIT, OFFER, OTHER_AMOUNT, UPPER_RANGE


ESCAPED = re.compile(r"\\(?:u[\da-fA-F]{4}|U[\da-fA-F]{8}|x[\da-fA-F]{2})")
NUMBERS = re.compile(r"\d+(?:[.,]\d+)*")
CUES = {
    "commit": r"заберу|куплю|закажу|возьму|готов\S*\s+(?:платить|дать|заплатить|купить)|устроит",
    "budget": r"бюджет|располагаю|максимум|потолок|уложи|не\s+(?:более|дороже|больше|выше)|хотел[а-я]*\s+бы",
    "counter": r"отдади|отдад[её]те|продад|согласны|уступ|договори|по\s+рукам|торг",
    "ask": r"сколько\s+(?:стоит|цена|будет)|какая\s+цена|за\s+сколько|ценник",
    "quote": r"мне\s+(?:сказали|назвали|предложили|посчитали)|(?:наш[её]л[аи]?|предлагают|назвали)\s+за|в\s+объявлен|у\s+вас\s+указан",
    "refuse": r"дорого|дешевле|не\s+(?:интересно|подходит|смогу|устраивает)|подумаю",
    "schedule": r"запис[ьи]|свободн\w*\s+окн|понедельник|вторник|среду|четверг|пятниц|суббот|воскресен|в\s+\d{1,2}:\d{2}",
    "thanks": r"спасибо|добр\w*\s+(?:день|вечер)|здравствуйте",
}
CUES = {name: re.compile(value, re.I) for name, value in CUES.items()}
UNITS = re.compile(r"^\s*(?:км|мм|см|м²|кв\b|градус|лет\b|шт\b|мест\b|мин\b|этаж|сот(?:ок|к)|фото|карточ)", re.I)
RATE = re.compile(r"\b(?:за|в)\s+(?:час|день|сутки|месяц|смену|квадрат)|/\s*(?:час|мес|км)", re.I)
CASH = re.compile(r"₽|€|\$|\bруб|в\s+налич|налом|\bндс\b", re.I)


def context_fields(chat, spans, texts):
    masked = [mask_placeholders(text) for _, text in chat.messages]
    parsed = [numeric_amount(text) for text in texts]
    amounts = [
        [p[1] for p in parsed if p and (p[0] == "bare_number") == bare]
        for bare in (False, True)
    ]
    result = []
    for span, text, amount in zip(spans, texts, parsed):
        line = masked[span.turn]
        left = line[max(0, span.start - 65):span.start]
        right = line[span.end:span.end + 65]
        nearest_before = next((masked[i] for i in range(span.turn - 1, -1, -1) if chat.messages[i][0]), "")
        nearest_after = next((masked[i] for i in range(span.turn + 1, len(masked)) if chat.messages[i][0]), "")
        related = amounts[int(amount[0] == "bare_number")] if amount else []
        count_occurrences = sum(t == text for t in texts)
        fields = [
            *(chat.vertical == v for v in VERTICALS), np.log1p(len(spans)), np.log1p(len(set(texts))),
            np.log1p(len(line)), np.log1p(len(text)), np.log1p(len(masked)), span.turn / max(1, len(masked) - 1),
            span.start / max(1, len(line)), len(NUMBERS.findall(left)), len(NUMBERS.findall(right)),
            sum(c.isdigit() for c in text), "?" in line, "?" in nearest_before,
            bool(FOR_PRICE.search(left)), bool(LIMIT.search(left)), bool(UPPER_RANGE.search(left)),
            bool(RANGE_LEFT.search(left)), bool(RANGE_RIGHT.search(right)), bool(OFFER.search(left + " " + right)),
            bool(UNITS.search(right)), bool(RATE.search(left[-22:] + " " + right[:24])),
            bool(CASH.search(text + " " + right[:16])), count_occurrences,
            bool(nearest_before and text in nearest_before), bool(nearest_after and text in nearest_after),
            any(span.start < m.end() and m.start() < span.end for m in ESCAPED.finditer(line)),
            *(bool(amount and amount[0] == kind) for kind in ("bare_number", "explicit_rub", "explicit_scale")),
            np.log1p(min(float(amount[1]), 1e15)) if amount else 0,
            len(set(related)), bool(related and amount[1] == max(related)),
            *(bool(pattern.search(left + " " + right)) for pattern in OTHER_AMOUNT.values()),
            *(bool(pattern.search(left + " " + right)) for pattern in CUES.values()),
            *(bool(CUES[name].search(nearest_before)) for name in ("ask", "budget", "quote", "schedule")),
            *(bool(CUES[name].search(nearest_after)) for name in ("refuse", "counter", "quote", "schedule")),
        ]
        result.append(fields)
    return np.asarray(result, dtype=float)
