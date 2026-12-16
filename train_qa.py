"""Дообучение RuBERT на границах цены. Для обычной сборки повторять его не нужно."""

import argparse
import math
import os
import random
import re
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from artifacts import ARTIFACTS, EPOCHS, save_scores
from chats import NONE, TAG, read_chats

MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"


def render(chat):
    text = chat.vertical + "\n"
    buyers = []
    for msg in chat.messages:
        text += "Продавец: " if msg["side"] else "Покупатель: "
        start = len(text)
        text += msg["text"]
        if not msg["side"]:
            buyers.append((start, len(text)))
        text += "\n"
    clean = TAG.sub(lambda m: " " * len(m[0]), text)
    return text, clean, buyers


def gold_spans(text, buyers, target):
    if not target or target == NONE:
        return
    for a, b in buyers:
        for m in re.finditer(re.escape(target), text[a:b]):
            start, end = a + m.start(), a + m.end()
            if target[0].isdigit() and start > a and text[start - 1].isdigit():
                continue
            if target[-1].isdigit() and end < b and text[end].isdigit():
                continue
            yield start, end


def labels(offsets, mask, gold):
    for start, end in gold:
        left = next((i for i, (a, b) in enumerate(offsets) if a <= start < b), None)
        right = next((i for i, (a, b) in enumerate(offsets) if a < end <= b), None)
        if left is not None and right is not None and mask[left] and mask[right]:
            return left, right
    return 0, 0  # CLS соответствует отсутствию цены в этом окне.


class Windows:
    def __init__(self, chats, tokenizer, train=False):
        self.texts, self.items = [], []
        for row, chat in enumerate(chats):
            text, clean, buyers = render(chat)
            self.texts.append(text)
            gold = list(gold_spans(text, buyers, chat.target)) if train else []
            enc = tokenizer(
                clean,
                max_length=256,
                truncation=True,
                stride=64,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
            )
            for ids, offsets in zip(enc["input_ids"], enc["offset_mapping"], strict=True):
                mask = [
                    i == 0 or (s < e and any(a <= s and e <= b for a, b in buyers))
                    for i, (s, e) in enumerate(offsets)
                ]
                start, end = labels(offsets, mask, gold)
                self.items.append(
                    dict(ids=ids, mask=mask, start=start, end=end, offsets=offsets, row=row)
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(items):
    length = math.ceil(max(len(item["ids"]) for item in items) / 8) * 8
    ids = torch.zeros((len(items), length), dtype=torch.long)
    attention = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, item in enumerate(items):
        n = len(item["ids"])
        ids[i, :n] = torch.tensor(item["ids"])
        attention[i, :n] = 1
        mask[i, :n] = torch.tensor(item["mask"])
    starts = torch.tensor([x["start"] for x in items])
    ends = torch.tensor([x["end"] for x in items])
    return dict(input_ids=ids, attention_mask=attention), mask, starts, ends, items


@torch.no_grad()
def infer(model, dataset, device, batch=48):
    model.eval()
    result = [{} for _ in dataset.texts]
    for inputs, _, _, _, items in DataLoader(dataset, batch_size=batch, collate_fn=collate):
        output = model(**{k: v.to(device) for k, v in inputs.items()})
        starts = output.start_logits.cpu().float().numpy()
        ends = output.end_logits.cpu().float().numpy()
        for i, item in enumerate(items):
            row = item["row"]
            mask = np.array(item["mask"])
            s, e = starts[i, : len(mask)].copy(), ends[i, : len(mask)].copy()
            s[~mask] = e[~mask] = -10000
            null = float(s[0] + e[0])
            left = np.argsort(s[1:])[-16:] + 1
            right = np.argsort(e[1:])[-16:] + 1
            for a in left:
                for b in right:
                    if b < a or b - a > 18 or not all(mask[a : b + 1]):
                        continue
                    lo, hi = item["offsets"][a][0], item["offsets"][b][1]
                    span = dataset.texts[row][lo:hi].strip()
                    if not span or "\n" in span:
                        continue
                    score = float(s[a] + e[b] - null)
                    result[row][span] = max(score, result[row].get(span, -math.inf))
    return [dict(sorted(options.items(), key=lambda x: -x[1])[:20]) for options in result]


def train(splits, device, seed=42, batch=24):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL, revision=REVISION).to(device)
    train_ds = Windows(splits["train"], tokenizer, train=True)
    evaluate = {name: Windows(splits[name], tokenizer) for name in ("val", "test")}
    loader = DataLoader(train_ds, batch_size=batch, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.01)
    # Расписание на четыре эпохи. Нужны промежуточные состояния после второй и третьей.
    total, step = len(loader) * 4, 0
    scores = {"val": {}, "test": {}}
    for epoch in range(1, max(EPOCHS) + 1):
        model.train()
        losses = []
        for inputs, mask, start, end, _ in loader:
            step += 1
            rate = min(1.0, step / max(1, total * 0.06)) * max(
                0.1, (total - step) / max(1, total * 0.94)
            )
            for group in opt.param_groups:
                group["lr"] = 8e-5 * rate
            opt.zero_grad(set_to_none=True)
            out = model(**{k: v.to(device) for k, v in inputs.items()})
            mask = mask.to(device)
            left = out.start_logits.masked_fill(~mask, -10000)
            right = out.end_logits.masked_fill(~mask, -10000)
            loss = (
                cross_entropy(left, start.to(device)) + cross_entropy(right, end.to(device))
            ) / 2
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach().item())
        print(f"Эпоха {epoch}, средняя ошибка {np.mean(losses):.4f}", flush=True)
        if epoch in EPOCHS:
            # Инференс на test не должен менять порядок обучающих батчей.
            with torch.random.fork_rng(devices=[]):
                scores["test"][epoch] = infer(model, evaluate["test"], device)
        val = infer(model, evaluate["val"], device)
        if epoch in EPOCHS:
            scores["val"][epoch] = val
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output/qa_scores.npz"))
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    if (
        args.output.suffix != ".npz"
        or args.output.resolve() == (ARTIFACTS / "qa_scores.npz").resolve()
    ):
        parser.error("Укажите отдельный выходной файл .npz")
    splits = {
        p: read_chats(args.data_dir / f"{p}.csv", labeled=p != "test")
        for p in ("train", "val", "test")
    }
    scores = train(splits, torch.device(args.device))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_scores(args.output, splits, scores)
    print(f"Оценки сохранены в {args.output}")


if __name__ == "__main__":
    main()
