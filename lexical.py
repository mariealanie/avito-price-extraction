"""Кандидаты из реплик покупателя и логистическая регрессия для их контекста."""

import math
import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MaxAbsScaler

from artifacts import ARTIFACTS
from chats import NONE, TAG, fingerprint

NUMBER = re.compile(r"\d+(?:(?:[ \xa0]\d{3})(?!\d))*(?:[.,]\d+)*")
SCALES = """
рублей руб руб. р р. ₽ т т. тыс тыс. тысяч тыщи тыщ к k млн миллион миллиона
млн. м мил т.р т.р. тр лям ляма лямов
"""
WORDS = """
сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот
тысячу тысяча тыщи тыщу миллион мильон мульён полмиллиона полтора половину
полцены лям косарь косаря сотку сотка два две три пять шесть десять двадцать
тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто
"""


def alternatives(words):
    return "|".join(re.escape(s) for s in sorted(words, key=lambda x: (-len(x), x)))


class PricePattern:
    def __init__(self, train):
        suffixes, words = set(SCALES.split()), set(WORDS.split())
        for chat in train:
            price = chat.target
            if price == NONE:
                continue
            match = re.match(r"^\d[\d\s.,]*", price)
            if match and match.end() < len(price):
                suffixes.add(price[match.end() :].lower())
            elif not re.search(r"\d", price):
                words.add(price.lower())
        suffix = alternatives(s for s in suffixes if s and not s[0].isdigit())
        self.suffix = re.compile(r"[ \xa0]*(?:" + suffix + r")(?![а-яёa-z])", re.I)
        self.words = re.compile(
            r"(?<![а-яёa-z])(?:" + alternatives(words) + r")(?![а-яёa-z])", re.I
        )

    def spans(self, text):
        clean = TAG.sub(lambda m: " " * len(m[0]), text)
        spans = {m.span() for m in self.words.finditer(clean)}
        for number in NUMBER.finditer(clean):
            spans.add(number.span())
            suffix = self.suffix.match(clean, number.end())
            if suffix:
                spans.add((number.start(), suffix.end()))
                if suffix[0].endswith("."):
                    spans.add((number.start(), suffix.end() - 1))
        return sorted(spans)


def magnitude(span):
    compact = span.lower().replace("\xa0", "").replace(" ", "")
    number = re.search(r"\d+(?:[.,]\d+)*", compact)
    if not number:
        return 0.0
    parts = re.split("[.,]", number[0])
    try:
        if len(parts) > 1 and all(len(p) == 3 for p in parts[1:]):
            value = float("".join(parts))
        else:
            value = float(number[0].replace(",", "."))
    except ValueError:
        return 0.0
    if re.search(r"млн|мил|лям|лимон|миль|(?<=\d)м$", compact):
        return value * 1e6
    if re.search(r"тыс|тыщ|тыч|тсч|(?<=\d)[ткk]|тр", compact):
        return value * 1e3
    return value


def mask_numbers(s):
    return re.sub(r"\d+(?:[., ]\d+)*", " ЧИСЛО ", TAG.sub(" ", s)).lower()


def context(category, left, right, span, previous):
    context = mask_numbers(left + " ЦЕНАСУММА " + right)
    form = re.sub(r"\d+", "N", span.lower())
    before = re.sub(r"\d+", "N", left[-40:]).lower()
    after = re.sub(r"\d+", "N", right[:40]).lower()
    return (
        f"{category} {context} ФОРМА {form} ЛЕВО {before} "
        f"ПРАВО {after} ПРОДАВЕЦ {mask_numbers(previous[-100:])}"
    )


def features(chats, pattern):
    samples, numeric, positions = [], [], []
    for row, chat in enumerate(chats):
        candidates = []
        previous, n_buyer = "", 0
        for i, msg in enumerate(chat.messages):
            text = msg["text"]
            if msg["side"]:
                previous = text
                continue
            n_buyer += 1
            for a, b in pattern.spans(text):
                candidates.append((i, a, b, text[a:b], magnitude(text[a:b]), previous))
        values = sorted({item[4] for item in candidates})
        for i, a, b, span, value, prev in candidates:
            text = chat.messages[i]["text"]
            left, right = text[max(0, a - 100) : a], text[b : b + 100]
            samples.append(context(chat.vertical, left, right, span, prev))
            numeric.append(
                [
                    math.log1p(value),
                    value == values[-1],
                    values.index(value) / max(1, len(values) - 1),
                    i / max(1, len(chat.messages) - 1),
                    a / len(text),
                    b / len(text),
                    len(candidates),
                    len(text),
                    len(span),
                    len(re.findall(r"\d", span)),
                    len(chat.messages),
                    n_buyer,
                    bool(re.search(r"[а-яa-z₽$€]", span, re.I)),
                    bool(re.search(r"[а-яa-z₽$€]", right[:1], re.I)),
                    bool(re.search(r"скид|скин|уступ|достав|обмен|доплат", left[-25:], re.I)),
                    bool(re.search(r"за\s*$", left, re.I)),
                    bool(re.search(r"отдад|забер|возьм|куп|устро", right[:40], re.I)),
                    bool(
                        re.search(
                            r"отдад|забер|возьм|куп|устро|бюджет|максим|предел|предлож",
                            left[-60:],
                            re.I,
                        )
                    ),
                    bool(re.search(r"\d", right[:5])),
                    bool(re.search(r"\d", left[-5:])),
                    a == 0,
                    b == len(text),
                ]
            )
            positions.append((row, span))
    return samples, np.asarray(numeric, dtype=np.float32), positions


class TextFeatures:
    """Выбор столбцов до нормировки TF-IDF."""

    def __init__(self, analyzer, ngrams, limit):
        self.counter = CountVectorizer(
            analyzer=analyzer, ngram_range=ngrams, min_df=3, dtype=np.float32
        )
        self.transformer = TfidfTransformer(sublinear_tf=True)
        self.limit = limit

    def fit_transform(self, samples, mask=None):
        matrix = self.counter.fit_transform(samples)
        # При равной частоте на границе словаря порядок argsort зависит от процессора.
        if mask is None:
            frequency = np.asarray(matrix.sum(axis=0)).ravel()
            mask = np.zeros(len(frequency), dtype=bool)
            mask[(-frequency).argsort()[: self.limit]] = True
        self.mask = mask
        return self.transformer.fit_transform(matrix[:, self.mask])

    def transform(self, samples):
        return self.transformer.transform(self.counter.transform(samples)[:, self.mask])


class ContextModel:
    def __init__(self, train):
        self.pattern = PricePattern(train)
        self.char = TextFeatures("char", (2, 5), 140000)
        self.word = TextFeatures("word", (1, 2), 50000)
        self.scale = MaxAbsScaler()
        self.model = LogisticRegression(C=8.0, solver="liblinear", max_iter=150, random_state=42)
        samples, x, positions = features(train, self.pattern)
        labels = [int(span == train[row].target) for row, span in positions]
        masks = {}
        mask_path = ARTIFACTS / "features.npz"
        if mask_path.exists():
            with np.load(mask_path, allow_pickle=False) as data:
                if data["train_sha256"].tobytes().hex() == fingerprint(train):
                    masks = {key: data[key] for key in ("char", "word")}
        matrix = hstack(
            [
                self.char.fit_transform(samples, masks.get("char")),
                self.word.fit_transform(samples, masks.get("word")),
                csr_matrix(self.scale.fit_transform(x)),
            ],
            format="csr",
        )
        self.model.fit(matrix, labels)

    def predict(self, chats):
        samples, x, positions = features(chats, self.pattern)
        candidates = [{} for _ in chats]
        if not samples:
            return candidates
        matrix = hstack(
            [
                self.char.transform(samples),
                self.word.transform(samples),
                csr_matrix(self.scale.transform(x)),
            ],
            format="csr",
        )
        for (row, span), p in zip(positions, self.model.predict_proba(matrix)[:, 1], strict=True):
            scores = candidates[row]
            scores[span] = max(scores.get(span, 0), float(p))
        return [dict(sorted(s.items(), key=lambda item: -item[1])[:10]) for s in candidates]
