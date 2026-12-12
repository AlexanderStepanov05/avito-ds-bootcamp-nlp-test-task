"""Build training-only contrasts for price order and rejected seller quotes."""

from dataclasses import replace
import re
from random import Random

from eda import NO_PRICE


AMOUNT = re.compile(r"(\d{2,7})([ \t]*(?:₽|р\.?|руб(?:л(?:ей|я|ь))?\.?|к|тр|тыс(?:яч[аи]?)?\.?)?)", re.I)
OFFER = re.compile(
    r"\b(?:готов\w*|могу предложить|рассчитыва\w*|бюджет|заберу|куплю|договоримся|"
    r"отдадите|продадите|уступите|возьму)\b",
    re.I,
)
REJECT = re.compile(r"\bне\s+(?:готов\w*|возьму|куплю|могу)|\b(?:дорого|доплат\w*|скидк\w*)\b", re.I)


def offer_turn(chat):
    match = AMOUNT.fullmatch(chat.target)
    if not match:
        return None
    pattern = re.compile(r"(?<!\d)" + re.escape(chat.target) + r"(?!\d)")
    for seller, text in reversed(chat.messages):
        hits = list(pattern.finditer(text))
        if seller or len(hits) != 1 or not OFFER.search(text) or REJECT.search(text):
            continue
        if not any(char.isdigit() for char in pattern.sub("", text)):
            return text, hits[0].span(), match
    return None


def augment(chats, budget, seed):
    rng = Random(seed)
    offers = [(chat, turn) for chat in chats if chat.target != NO_PRICE and (turn := offer_turn(chat))]
    prices = {}
    for chat, turn in offers:
        prices.setdefault(chat.vertical, []).append(chat.target)

    positive = []
    for chat, (line, (start, end), amount) in rng.sample(offers, min(budget * 3 // 4, len(offers))):
        value = int(amount[1])
        step = max(1, value // 10)
        larger = rng.choice((True, False))
        alternate = str(value + step if larger else value - step) + amount[2]
        changed = line[:start] + alternate + line[end:]
        if larger and rng.choice((True, False)):
            turns = ((False, changed),) + chat.messages
        else:
            turns = chat.messages + ((False, changed),)
        positive.append(replace(chat, chat_id=f"{chat.chat_id}/counteroffer",
                                messages=turns, target=alternate if larger else chat.target))

    negatives = [chat for chat in chats if chat.target == NO_PRICE and chat.vertical in prices]
    quoted = []
    reactions = ("{price}? Нет, для меня это дорого.", "Правильно понял, цена {price}?",
                 "Так {price} — это окончательная цена?")
    for chat in rng.sample(negatives, min(budget - len(positive), len(negatives))):
        price = rng.choice(prices[chat.vertical])
        question = rng.choice(reactions).format(price=price)
        turns = chat.messages + ((True, f"Цена {price}."), (False, question))
        quoted.append(replace(chat, chat_id=f"{chat.chat_id}/seller-quote", messages=turns))
    return positive + quoted
