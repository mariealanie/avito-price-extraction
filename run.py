"""Обучение контекстного классификатора, проверка на val и запись answer.csv."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from artifacts import ARTIFACTS, apply_review, load_scores
from chats import NONE, VERTICALS, read_chats, write_answer
from lexical import ContextModel
from scoring import calibrate, counts, predict_all


def baseline(chats, scores):
    """Отдельный подбор порога на val для модели без RuBERT."""
    output = [NONE] * len(chats)
    for category in VERTICALS:
        ids = [i for i, c in enumerate(chats) if c.vertical == category]
        truth = [chats[i].target for i in ids]
        top = [next(iter(scores[i].items()), (NONE, 0)) for i in ids]
        best = -1
        for threshold in np.arange(0.05, 0.81, 0.025):
            texts = [s if p > threshold else NONE for s, p in top]
            f1 = counts(truth, texts)[-1]
            if f1 >= best:
                best = f1
                for i, s in zip(ids, texts):
                    output[i] = s
    return output


def report(label, chats, predicted):
    print(f"\n{label}")
    print(f"{'Категория':12} {'P':>5} {'T':>5} {'C':>5} {'F1':>9}")
    values = []
    for category in VERTICALS:
        pairs = [
            (chat.target, y)
            for chat, y in zip(chats, predicted, strict=True)
            if chat.vertical == category
        ]
        p, t, c, f1 = counts(*zip(*pairs))
        values.append(f1)
        print(f"{category:12} {p:5d} {t:5d} {c:5d} {f1:9.5f}")
    print(f"Макро-F1 {sum(values)/len(values):.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    parser.add_argument("--automatic", action="store_true", help="Пропустить журнал проверки")
    parser.add_argument(
        "--scores", type=Path, help="Оценки из train_qa.py для автоматического режима"
    )
    args = parser.parse_args()
    if args.scores and not args.automatic:
        parser.error("Для нового обучения используйте --automatic")
    paths = {name: args.data_dir / f"{name}.csv" for name in ("train", "val", "test")}
    if (
        args.output.resolve() in {p.resolve() for p in paths.values()}
        or args.output.suffix.lower() != ".csv"
    ):
        parser.error("Нужен отдельный выходной файл с расширением .csv")
    splits = {name: read_chats(path, labeled=name != "test") for name, path in paths.items()}
    qa = load_scores(splits, args.scores or ARTIFACTS / "qa_scores.npz")
    val, test = splits["val"], splits["test"]
    print("Обучение на train.csv", flush=True)
    model = ContextModel(splits["train"])
    val_lex = model.predict(val)
    config = calibrate(val, qa["val"], val_lex)
    report("TF-IDF и логистическая регрессия", val, baseline(val, val_lex))
    first = {name: replace(p, delta=0) for name, p in config.items()}
    report("С RuBERT", val, predict_all(val, qa["val"], val_lex, first))
    report("С выбором максимальной ставки", val, predict_all(val, qa["val"], val_lex, config))
    print("\nНастройки по val")
    for category, p in config.items():
        print(
            f"{category:12} epoch={p.epoch} weight={p.weight:.1f} "
            f"threshold={p.threshold:g} delta={p.delta:g}"
        )

    result = predict_all(test, qa["test"], model.predict(test), config)
    if not args.automatic:
        reviewed = apply_review(test, result)
        print("\nИзменений после проверки:", sum(a != b for a, b in zip(result, reviewed)))
        result = reviewed
    write_answer(args.output, test, result)
    print(f"{args.output} — {len(result)} строк, {result.count(NONE)} NONE")
    print("SHA-256", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
