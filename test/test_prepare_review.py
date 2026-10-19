import json
from pathlib import Path
import tempfile
import unittest

from scripts.prepare_review import prepare_reviews


class ReviewTests(unittest.TestCase):
    def test_invalid_records_are_reported_and_scan_continues(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            catalogue, reviews, output = [root / name for name in ('meta.jsonl', 'raw.jsonl', 'out.jsonl')]
            catalogue.write_text('{"parent_asin":"A"}\n', encoding='utf-8')
            valid = dict(user_id='u', parent_asin='A', rating=4, timestamp=1)
            rows = [valid, dict(valid, timestamp=-1), dict(valid, timestamp=2**63),
                    dict(valid, rating=True), dict(valid, rating=float('nan')),
                    dict(valid, user_id=' '), dict(valid, parent_asin=[]), [],
                    dict(valid, parent_asin='outside'), dict(valid, user_id='v')]
            reviews.write_text('broken\n' + ''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
            stats = prepare_reviews(reviews, catalogue, output)
            self.assertEqual(stats['matched_reviews'], 2)
            self.assertEqual(stats['skipped_invalid_records'], 8)
            self.assertEqual(stats['skipped_by_reason']['invalid_timestamp'], 2)
            self.assertEqual(stats['first_skipped_line_by_reason']['invalid_timestamp'], 3)
            self.assertEqual([json.loads(l)['user_id'] for l in output.read_text().splitlines()], ['u', 'v'])


if __name__ == '__main__':
    unittest.main()
