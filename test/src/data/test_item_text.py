import json
from pathlib import Path
import tempfile
import unittest

from src.data.feature import clean_item_text, extract_item_text, load_item_text


class ItemTextTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.catalogue = self.root / "catalogue.jsonl"
        self.items = self.root / "items.jsonl"

    def write_rows(self, path, rows):
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    def test_cleaning_preserves_technical_details_and_negation(self):
        text = "  <b>USB-C</b> &amp; HDMI 2.1<br>65W, 256GB; not Lightning; < 5 V  "
        self.assertEqual(clean_item_text(text), "USB-C & HDMI 2.1 65W, 256GB; not Lightning; < 5 V")

    def test_extracts_only_title_and_bullets_in_order(self):
        item = {"title": "  USB-C Adapter ", "features": ["<p>Works with HDMI.</p>", " ", "Not a charger."],
                "description": ["Do not include."], "categories": ["Electronics"],
                "average_rating": 4.9, "interaction_count": 999}
        self.assertEqual(extract_item_text(item), "USB-C Adapter\nWorks with HDMI.\nNot a charger.")
        self.assertEqual(extract_item_text({"features": "One bullet"}), "One bullet")

    def test_missing_text_is_retained_without_inventing_content(self):
        self.assertEqual(extract_item_text({}), "")
        self.assertEqual(extract_item_text({"title": None, "features": []}), "")
        self.write_rows(self.catalogue, [{"parent_asin": "p0"}])
        self.write_rows(self.items, [{"parent_asin": "p0", "item_index": 0}])
        records = load_item_text(self.catalogue, self.items)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].text, "")

    def test_joins_by_product_id_and_returns_index_order(self):
        self.write_rows(self.catalogue, [{"parent_asin": "p1", "title": "Second"},
                                         {"parent_asin": "unused", "title": "Unmapped"},
                                         {"parent_asin": "p0", "title": "First"}])
        self.write_rows(self.items, [{"parent_asin": "p1", "item_index": 1},
                                    {"parent_asin": "p0", "item_index": 0}])
        records = load_item_text(self.catalogue, self.items)
        self.assertEqual([record.parent_asin for record in records], ["p0", "p1"])
        self.assertEqual([record.text for record in records], ["First", "Second"])

    def test_rejects_malformed_text_fields(self):
        for item in ({"title": 123}, {"features": {"text": "wrong"}}, {"features": [None]}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                extract_item_text(item)

    def test_rejects_missing_or_ambiguous_item_alignment(self):
        self.write_rows(self.catalogue, [{"parent_asin": "p0", "title": "First"},
                                         {"parent_asin": "p1", "title": "Second"}])
        cases = [([], "empty"),
                 ([{"parent_asin": "missing", "item_index": 0}], "Missing catalogue"),
                 ([{"parent_asin": "p0", "item_index": True}], "Invalid item_index"),
                 ([{"parent_asin": "p0", "item_index": 1}], "contiguous"),
                 ([{"parent_asin": "p0", "item_index": 0}, {"parent_asin": "p1", "item_index": 0}], "Duplicate"),
                 ([{"parent_asin": "p0", "item_index": 0}, {"parent_asin": "p0", "item_index": 1}], "Duplicate")]
        for rows, message in cases:
            self.write_rows(self.items, rows)
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, message):
                load_item_text(self.catalogue, self.items)

    def test_rejects_duplicate_catalogue_ids(self):
        self.write_rows(self.catalogue, [{"parent_asin": "p0"}, {"parent_asin": "p0"}])
        self.write_rows(self.items, [{"parent_asin": "p0", "item_index": 0}])
        with self.assertRaisesRegex(ValueError, "Duplicate catalogue"):
            load_item_text(self.catalogue, self.items)


if __name__ == "__main__":
    unittest.main()
