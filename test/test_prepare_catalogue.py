import json
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_catalogue import extract_catalogue, popular_product_ids


class CatalogueTests(unittest.TestCase):
    def test_first_and_popular(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / "input.jsonl", Path(folder) / "output.jsonl"
            rows = [dict(parent_asin=key, rating_number=score) for key, score in
                    [("A", 1), ("B", 10), ("C", 10), ("B", 20), ("D", -1)]]
            lines = [json.dumps(row) + "\n" for row in rows]
            source.write_text("".join(lines), encoding="utf-8")
            self.assertEqual(extract_catalogue(source, output, 2), 2)
            self.assertEqual(output.read_text(), "".join(lines[:2]))
            ids = popular_product_ids(source, 2)
            self.assertEqual(ids, ["B", "C"])
            extract_catalogue(source, output, 2, ids)
            self.assertEqual(output.read_text(), lines[3] + lines[2])
            with self.assertRaises(ValueError):
                popular_product_ids(source, 0)
            with self.assertRaises(ValueError):
                popular_product_ids(source, 4)
            original = output.read_bytes()
            with self.assertRaises(ValueError):
                extract_catalogue(source, output, 2, ["A", "missing"])
            self.assertEqual(original, output.read_bytes())
            source.write_text('[]\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                popular_product_ids(source, 1)


if __name__ == "__main__":
    unittest.main()
