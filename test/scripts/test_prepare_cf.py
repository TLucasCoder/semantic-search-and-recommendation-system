import json
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_cf import prepare_cf


class PrepareCFTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.catalogue = self.root / "catalogue.jsonl"
        self.catalogue.write_text('{"parent_asin":"B"}\n{"parent_asin":"A"}\n{"parent_asin":"C"}\n', encoding="utf-8")
        self.source = self.root / "reviews.jsonl"

    def run_rows(self, rows, name="cf"):
        self.source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        output = self.root / name
        return prepare_cf(self.source, self.catalogue, output), output

    def row(self, user="u", product="A", rating=4, timestamp=100):
        return dict(user_id=user, parent_asin=product, rating=rating, timestamp=timestamp)

    def read(self, output, name):
        return [json.loads(line) for line in (output / name).read_text(encoding="utf-8").splitlines()]

    def test_filtering_and_malformed_records(self):
        rows = [self.row(), self.row(product="outside"), self.row(user=" "),
                self.row(rating=True), self.row(rating=float("nan")), self.row(rating=6),
                self.row(timestamp=None), self.row(timestamp=True), self.row(timestamp=-1),
                self.row(timestamp=2**63), [], {}]
        self.source.write_text("broken\n" + "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        summary = prepare_cf(self.source, self.catalogue, self.root / "cf")
        self.assertEqual(summary["interactions"], 1)
        self.assertEqual(summary["counts"]["malformed_json"], 1)
        self.assertEqual(summary["counts"]["invalid_rating"], 3)
        self.assertEqual(summary["counts"]["invalid_timestamp"], 4)
        self.assertEqual(sum(v for k, v in summary["counts"].items() if k != "input_records"), len(rows) + 1)

    def test_deduplication_and_order_independence(self):
        rows = [self.row(rating=1, timestamp=10), self.row(rating=3),
                self.row(rating=5), self.row(rating=5), self.row(product="B")]
        summary, output = self.run_rows(rows)
        _, other = self.run_rows(list(reversed(rows)), "other")
        self.assertEqual(summary["duplicate_records_removed"], 3)
        self.assertEqual(summary["users_with_multiple_products"], 1)
        self.assertEqual(self.read(output, "interactions.jsonl")[0]["rating"], 5)
        for name in ("interactions.jsonl", "users.jsonl", "items.jsonl"):
            self.assertEqual((output / name).read_bytes(), (other / name).read_bytes())

    def test_mapping_and_membership(self):
        summary, output = self.run_rows([self.row(user="z", product="B"), self.row(user="a")])
        items = self.read(output, "items.jsonl")
        users = self.read(output, "users.jsonl")
        self.assertEqual([row["parent_asin"] for row in items], ["A", "B", "C"])
        self.assertEqual([row["user_id"] for row in users], ["a", "z"])
        self.assertEqual(items[2]["interaction_count"], 0)
        for row in self.read(output, "interactions.jsonl"):
            self.assertEqual(items[row["item_index"]]["parent_asin"], row["parent_asin"])
            self.assertEqual(users[row["user_index"]]["user_id"], row["user_id"])
        self.assertAlmostEqual(summary["density"], 2 / 6)
        self.assertTrue(summary["catalogue_membership_verified"])

    def test_item_metadata_is_copied_without_changing_review_rating(self):
        self.catalogue.write_text(
            '{"parent_asin":"A","average_rating":4.6,"rating_number":123}\n'
            '{"parent_asin":"B"}\n', encoding="utf-8")
        _, output = self.run_rows([self.row(rating=2)])
        items = self.read(output, "items.jsonl")
        self.assertEqual(items[0]["average_rating"], 4.6)
        self.assertEqual(items[0]["rating_number"], 123)
        self.assertEqual(items[0]["interaction_count"], 1)
        self.assertIsNone(items[1]["average_rating"])
        self.assertIsNone(items[1]["rating_number"])
        self.assertEqual(self.read(output, "interactions.jsonl")[0]["rating"], 2)

    def test_invalid_catalogue_empty_matches_and_no_overwrite(self):
        _, output = self.run_rows([self.row()])
        before = (output / "interactions.jsonl").read_bytes()
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare_cf(self.source, self.catalogue, output)
        self.assertEqual(before, (output / "interactions.jsonl").read_bytes())
        self.source.write_text('{}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "No valid matching"):
            prepare_cf(self.source, self.catalogue, self.root / "empty")
        self.assertFalse((self.root / "empty").exists())
        self.catalogue.write_text('[]\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid catalogue"):
            prepare_cf(self.source, self.catalogue, self.root / "invalid")


if __name__ == "__main__":
    unittest.main()
