"""Промежуточные оценки RuBERT и отдельный журнал проверки спорных случаев."""

import csv
from pathlib import Path

import numpy as np

from chats import NONE, fingerprint
from scoring import upper_range, valid

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
EPOCHS = (2, 3)


def pack(chats, scores):
    coordinates, margins = [], []
    for row, (chat, candidates) in enumerate(zip(chats, scores, strict=True)):
        for text, margin in candidates.items():
            if valid(upper_range(text)):
                coordinates.append((row, *chat.locate(text)))
                margins.append(margin)
    return np.asarray(coordinates, dtype=np.int32).reshape(-1, 4), np.asarray(
        margins, dtype=np.float64
    )


def save_scores(path, splits, scores):
    arrays = {}
    for name, chats in splits.items():
        arrays[name + "_sha256"] = np.frombuffer(bytes.fromhex(fingerprint(chats)), dtype=np.uint8)
        if name == "train":
            continue
        for epoch in EPOCHS:
            prefix = f"{name}_{epoch}"
            spans, margins = pack(chats, scores[name][epoch])
            arrays[prefix + "_spans"] = spans
            arrays[prefix + "_margins"] = margins
    np.savez_compressed(path, **arrays)


def verify(data, name, chats):
    if fingerprint(chats) != data[name + "_sha256"].tobytes().hex():
        raise ValueError(
            f"{name}.csv отличается от исходной выборки. "
            "Проверьте порядок и содержание строк или запустите обучение заново."
        )


def load_scores(splits, path=ARTIFACTS / "qa_scores.npz"):
    result = {}
    with np.load(path, allow_pickle=False) as data:
        for name, chats in splits.items():
            verify(data, name, chats)
            if name == "train":
                continue
            result[name] = {}
            for epoch in EPOCHS:
                scores = [{} for _ in chats]
                prefix = f"{name}_{epoch}"
                spans = data[prefix + "_spans"]
                margins = data[prefix + "_margins"]
                for coord, margin in zip(spans, margins, strict=True):
                    row, message, start, end = map(int, coord)
                    text = chats[row].extract(message, start, end)
                    scores[row][text] = float(margin)
                result[name][epoch] = scores
    return result


def apply_review(chats, predictions):
    # Координаты относятся только к исходному test.csv. Нумерация с нуля.
    with np.load(ARTIFACTS / "qa_scores.npz", allow_pickle=False) as data:
        verify(data, "test", chats)
    result = predictions.copy()
    seen = set()
    with (ARTIFACTS / "review.tsv").open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            i = int(record["row"])
            if i in seen or not 0 <= i < len(chats):
                raise ValueError(f"Некорректная запись проверки {i}")
            seen.add(i)
            action = record["action"]
            if action == "reject":
                result[i] = NONE
            elif action in {"add", "replace"}:
                coord = (int(record[k]) for k in ("message", "start", "end"))
                result[i] = chats[i].extract(*coord)
            else:
                raise ValueError(f"Неизвестное действие {action}")
    return result
