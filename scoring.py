"""Выбор цены и настройка порогов точного совпадения на val."""

import math
import re
from dataclasses import dataclass

import numpy as np

from chats import NONE, VERTICALS

# Отдельные обозначения и сокращения, слитные с числом.
WORDS = re.compile(
    r"\d|[\s\xa0.,’\x27/₽$€+\-–—:*=]|\b(?:рублей|рубль|рубля|рубле|руб|рэ|р|"
    r"тысяч|тысячи|тысяча|тысяче|тысч|тыс|тыщ|тыщи|тыч|тым|тыр|тис|тисич|"
    r"тисяч|тсч|тч|т|тр|к|k|кк|м|мл|млн|мил|милион|миллион|миллиона|"
    r"миллионов|милиона|лям|ляма|лямов|лимона|в|месяц|месяца|мес|сутки|час|"
    r"кг|кв|за|куб|квадрат|ку|с|ндс|коммуналка|счетчики|нал|штук|л|лур|сот|о|"
    r"ҳазор|дирхам|доллар|евро)\b"
)
ATTACHED = re.compile(
    r"рублей|рубля|рубль|миллионов|миллиона|миллион|милион|милиона|млн|тысяч|"
    r"тысячи|тысч|тыс|тыщ|т\.р\.?|тр|руб|мл|мил|кг|мес|[рткkмл]"
)


def upper_range(text):
    match = re.fullmatch(r"\d+(?:[.,]\d+)?\s*[-–—]\s*(\d+(?:[.,]\d+)?\D*)", text)
    return match[1].strip() if match else text


def valid(text):
    if not text or len(text) > 70 or "\n" in text:
        return False
    if re.search(r"\d", text):
        return not ATTACHED.sub("", WORDS.sub("", text.lower()))
    return bool(re.fullmatch(r"[а-яёА-ЯЁ ]+", text)) and len(text.split()) <= 6


def amount(text):
    """Число для сравнения и признак указанной единицы. Исходная строка не меняется."""
    match = re.fullmatch(r"([0-9][0-9\s.,\x27’]*)\s*([^0-9]*)", text)
    if not match or "$" in text or "€" in text:
        return None
    raw, suffix = match[1].strip(), match[2].lower()
    scale = 1
    if re.search(r"млн|мил|лям|лимон|миль|^м\.?$", suffix):
        scale = 1e6
    elif re.search(r"тыс|тыщ|тыч|тис|тсч|^т|^к|^k", suffix):
        scale = 1e3
    parts = re.split(r"[\s.,\x27’]+", raw)
    if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]) and scale != 1e6:
        raw = "".join(parts)
    else:
        raw = re.sub(r"[\s\x27’]", "", raw).replace(",", ".")
        if raw.count(".") > 1:
            raw = raw.replace(".", "")
    try:
        return float(raw) * scale, scale != 1 or bool(re.search(r"руб|р|₽", suffix))
    except ValueError:
        return None


def normalize(scores, floor):
    result = {}
    for raw, score in scores.items():
        text = upper_range(raw)
        if valid(text):
            result[text] = max(score, result.get(text, floor))
    return result


def logit(p):
    return math.log(max(1e-6, p) / max(1e-6, 1 - p))


@dataclass(frozen=True)
class Parameters:
    epoch: int
    weight: float
    threshold: float
    delta: float


class Candidates:
    def __init__(self, qa, lexical):
        a, b = normalize(qa, -30), normalize(lexical, 0)
        self.features = {
            s: (a.get(s, -15) / 3, logit(b.get(s, 0.005))) for s in sorted(a.keys() | b.keys())
        }
        # Для повышения ставки нужно согласие обеих моделей по исходному фрагменту.
        self.amounts = {}
        for s in self.features:
            if qa.get(s, -30) >= 1 and lexical.get(s, 0) >= 0.15:
                parsed = amount(s)
                if parsed and parsed[0] > 0:
                    self.amounts[s] = parsed

    def rank(self, weight, delta=0):
        if not self.features:
            return NONE, -math.inf
        scores = {s: weight * a + (1 - weight) * b for s, (a, b) in self.features.items()}
        best = max(scores, key=scores.get)
        confidence = scores[best]
        if delta and best in self.amounts:
            choices = {
                s: pair for s, pair in self.amounts.items() if scores[s] >= confidence - delta
            }
            if len(choices) > 1:
                best = largest(choices, scores)
        return best, confidence


def largest(choices, scores):
    values = {s: v for s, (v, _) in choices.items()}
    explicit = [v for v, known in choices.values() if known]
    if explicit:
        # В одном торге полную сумму могут повторить без обозначения тысяч.
        ref = math.exp(sum(math.log(x) for x in explicit) / len(explicit))
        for s, (v, known) in choices.items():
            if not known:
                values[s] = min((v, v * 1e3, v * 1e6), key=lambda x: abs(math.log(x / ref)))
    elif max(values.values()) / min(values.values()) > 30 and 100 <= max(values.values()) <= 10000:
        values = {s: (v * 1000 if v < 15 else v) for s, v in values.items()}
    limit = max(values.values()) * 0.99999
    return max((s for s, v in values.items() if v >= limit), key=scores.get)


def predict(candidates, params):
    text, confidence = candidates.rank(params.weight, params.delta)
    return text if confidence > params.threshold else NONE


def counts(truth, predicted):
    if len(truth) != len(predicted):
        raise ValueError("Разное число оценок и ответов")
    p = sum(y != NONE for y in predicted)
    t = sum(y != NONE for y in truth)
    c = sum(y != NONE and y == target for y, target in zip(predicted, truth))
    return p, t, c, 2 * c / (p + t) if p + t else 0.0


def fit_epoch(epoch, examples, truth):
    # Сначала калибруем отказ от ответа, затем сравниваем близкие ставки.
    ts = np.arange(-4, 4.01, 0.125)
    positive = sum(y != NONE for y in truth)
    best = -1
    for w in np.linspace(0, 1, 11).tolist():
        ranked = [ex.rank(w) for ex in examples]
        above = np.array([s for _, s in ranked])[:, None] > ts
        right = np.array([s == y and s != NONE for (s, _), y in zip(ranked, truth)])
        f1 = 2 * above[right].sum(axis=0) / np.maximum(1, above.sum(axis=0) + positive)
        i = int(f1.argmax())
        if f1[i] > best:
            best, weight, threshold = f1[i], w, float(ts[i])

    trials = []
    for delta in (0, 0.15, 0.3, 0.5, 0.75, 1, 1.5):
        params = Parameters(epoch, weight, threshold, delta)
        predictions = [predict(ex, params) for ex in examples]
        trials.append((counts(truth, predictions)[-1], params))
    return max(trials, key=lambda pair: pair[0])


def calibrate(chats, qa, lexical):
    config = {}
    for category in VERTICALS:
        indices = [i for i, chat in enumerate(chats) if chat.vertical == category]
        if not indices:
            raise ValueError(f"В val нет категории {category}")
        truth = [chats[i].target for i in indices]
        trials = []
        for epoch, rows in qa.items():
            examples = [Candidates(rows[i], lexical[i]) for i in indices]
            trials.append(fit_epoch(epoch, examples, truth))
        config[category] = max(trials, key=lambda pair: pair[0])[1]
    return config


def predict_all(chats, qa, lexical, config):
    result = []
    for i, chat in enumerate(chats):
        p = config[chat.vertical]
        candidates = Candidates(qa[p.epoch][i], lexical[i])
        result.append(predict(candidates, p))
    return result
