import csv
import tempfile
import unittest
from pathlib import Path

from artifacts import load_scores, save_scores
from chats import NONE, Chat, read_chats, write_answer
from lexical import PricePattern, features
from scoring import Candidates, Parameters, amount, counts, predict, upper_range


def sample(text, seller=""):
    return Chat("007", "Goods", [{"text": seller, "side": True}, {"text": text, "side": False}])


class TestSolution(unittest.TestCase):
    def test_exact_f1(self):
        actual = counts(["2", NONE, "12К", "3", NONE], ["2", "4", "12к", NONE, NONE])
        self.assertEqual(actual, (3, 3, 1, 1 / 3))
        self.assertEqual(counts([NONE], [NONE]), (0, 0, 0, 0))

    def test_csv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answer.csv"
            write_answer(path, [sample("до 17,3К?")], ["17,3К"])
            self.assertEqual(path.read_bytes(), 'chat_id,target_price\r\n007,"17,3К"\r\n'.encode())

    def test_only_buyer(self):
        chat = sample("Могу за 825 ₽", seller="1060")
        _, _, positions = features([chat], PricePattern([]))
        self.assertNotIn((0, "1060"), positions)
        self.assertIn((0, "825 ₽"), positions)
        with self.assertRaises(ValueError):
            chat.extract(0, 0, 4)
        with self.assertRaises(ValueError):
            chat.locate("1060")

    def test_range_and_units(self):
        self.assertEqual(upper_range("8–9,5К"), "9,5К")
        self.assertEqual(amount("9,5К")[0], 9500)
        self.assertEqual(amount("9 500 ₽")[0], 9500)
        self.assertEqual(amount("1.2 млн")[0], 1200000)
        self.assertEqual(upper_range("8 500"), "8 500")

    def test_rerank(self):
        candidates = Candidates(
            {"7500": 6, "8к": 5.7, "2025": 0}, {"7500": 0.8, "8к": 0.8, "2025": 0.02}
        )
        self.assertEqual(candidates.rank(0.7)[0], "7500")
        self.assertEqual(candidates.rank(0.7, 0.3)[0], "8к")
        self.assertEqual(predict(candidates, Parameters(2, 0.7, 10, 0.3)), NONE)
        self.assertEqual(predict(Candidates({}, {}), Parameters(2, 0.7, 0, 1)), NONE)

    def test_cache_checks_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            data = {"test": [sample("до 3К")]}
            scores = {"test": {2: [{"3К": 2.5}], 3: [{"3К": 3.5}]}}
            save_scores(path, data, scores)
            self.assertEqual(load_scores(data, path), scores)
            with self.assertRaises(ValueError):
                load_scores({"test": [sample("до 4К")]}, path)

    def test_duplicate_test_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["chat_id", "vertical", "payload"])
                writer.writerows([("007", "Goods", "[]")] * 2)
            with self.assertRaises(ValueError):
                read_chats(path, labeled=False)


if __name__ == "__main__":
    unittest.main()
