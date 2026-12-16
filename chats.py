"""Чтение диалогов, границы реплик и запись результата."""

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
TAG = re.compile(r"<[^>]*>|\\u[0-9a-fA-F]{4}")


@dataclass
class Chat:
    chat_id: str
    vertical: str
    messages: list[dict]
    target: str = NONE

    def buyers(self):
        for i, message in enumerate(self.messages):
            if message["side"] is False:
                yield i, message["text"]

    def locate(self, price):
        for i, text in self.buyers():
            start = text.find(price)
            if start != -1:
                return i, start, start + len(price)
        raise ValueError("Фрагмент не найден в сообщениях покупателя")

    def extract(self, message, start, end):
        if 0 <= message < len(self.messages):
            msg = self.messages[message]
            if msg["side"] is False and 0 <= start < end <= len(msg["text"]):
                return msg["text"][start:end]
        raise ValueError("Неверные границы фрагмента покупателя")


def read_chats(path: Path, *, labeled: bool) -> list[Chat]:
    fields = {"chat_id", "vertical", "payload"}
    if labeled:
        fields.add("target")
    chats, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if not fields.issubset(rows.fieldnames or []):
            raise ValueError(f"{path.name}: проверьте заголовок CSV")
        for i, row in enumerate(rows, 1):
            cid, category = row["chat_id"], row["vertical"]
            # В train встречаются повторные оценки одного диалога.
            if not cid or (not labeled and cid in seen) or category not in VERTICALS:
                raise ValueError(f"{path.name}: неверный ID или категория в записи {i}")
            seen.add(cid)
            messages = json.loads(row["payload"])
            if not isinstance(messages, list) or not all(
                isinstance(m, dict)
                and isinstance(m.get("text"), str)
                and isinstance(m.get("side"), bool)
                for m in messages
            ):
                raise ValueError(f"{path.name}: неверный payload в записи {i}")
            chats.append(Chat(cid, category, messages, row["target"] if labeled else NONE))
    if not chats:
        raise ValueError(f"{path.name}: нет данных")
    return chats


def fingerprint(chats):
    """Защита от применения координат к другому набору или порядку строк."""
    digest = hashlib.sha256()
    for c in chats:
        record = [c.chat_id, c.vertical, c.messages, c.target]
        digest.update(
            json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        digest.update(b"\n")
    return digest.hexdigest()


def write_answer(path: Path, chats, prices):
    rows = []
    for i, (chat, price) in enumerate(zip(chats, prices, strict=True), 1):
        if not price or price != price.strip() or price.endswith("?"):
            raise ValueError(f"Недопустимый формат цены в записи {i}")
        if price != NONE:
            chat.locate(price)
        rows.append((chat.chat_id, price))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(rows)
