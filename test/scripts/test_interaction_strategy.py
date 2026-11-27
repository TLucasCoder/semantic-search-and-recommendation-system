import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.count_product_interactions import count_product_interactions
from scripts.prepare_catalogue import interaction_product_ids, extract_catalogue
from scripts import prepare_review, prepare_cf


class InteractionStrategyTests(unittest.TestCase):
    def test_sorted_selection_validation_and_early_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            meta, counts = root / 'meta.jsonl', root / 'counts.jsonl'
            meta.write_text('{"parent_asin":"A"}\n{"parent_asin":"B"}\n', encoding='utf-8')
            def write(rows):
                counts.write_text(''.join(json.dumps(dict(parent_asin=p, interaction_count=n))+'\n' for p,n in rows), encoding='utf-8')
            write([('X', 9), ('B', 3), ('A', 3)])
            self.assertEqual(interaction_product_ids(meta, counts, 2), ['B', 'A'])
            with counts.open('a', encoding='utf-8') as stream:
                stream.write('unread invalid suffix\n')
            self.assertEqual(interaction_product_ids(meta, counts, 2), ['B', 'A'])
            for rows in [[('A', 2), ('B', 3)], [('A', 3), ('B', 3)], [('X', 9), ('X', 8)], [('A', True)]]:
                write(rows)
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    interaction_product_ids(meta, counts, 2)

    def test_counts_ranking_and_cf_agree(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            reviews, counts, meta, subset = [root / name for name in
                                            ('reviews.jsonl', 'counts.jsonl', 'meta.jsonl', 'subset.jsonl')]
            rows = [dict(user_id=u, parent_asin=p, rating=4, timestamp=1) for u,p in
                    [('u1','A'), ('u1','A'), ('u2','A'), ('u1','B'), ('u2','X'), ('u3','X'), ('u4','X')]]
            rows += [dict(user_id='bad', parent_asin='A', rating=True, timestamp=1), [], {}]
            reviews.write_text('broken\n' + ''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
            summary = count_product_interactions(reviews, counts)
            self.assertEqual(summary['unique_interactions'], 6)
            self.assertEqual(summary['duplicate_events'], 1)
            values = {r['parent_asin']: r for r in map(json.loads, counts.read_text().splitlines())}
            self.assertEqual(values['A']['interaction_count'], 2)
            self.assertEqual(values['A']['review_event_count'], 3)
            meta.write_text('{"parent_asin":"A","rating_number":1}\n{"parent_asin":"B","rating_number":999}\n', encoding='utf-8')
            self.assertEqual(interaction_product_ids(meta, counts, 2), ['A', 'B'])
            extract_catalogue(meta, subset, 2, interaction_product_ids(meta, counts, 2), counts)
            enriched = list(map(json.loads, subset.read_text(encoding='utf-8').splitlines()))
            self.assertEqual([r['parent_asin'] for r in enriched], ['A', 'B'])
            self.assertEqual(enriched[0]['rating_number'], 1)
            self.assertEqual(enriched[0]['interaction_count'], 2)
            self.assertEqual(enriched[0]['review_event_count'], 3)
            self.assertEqual(enriched[1]['rating_number'], 999)
            cf_summary = prepare_cf.prepare_cf(reviews, subset, root / 'cf')
            self.assertEqual(cf_summary['interactions'], 3)
            cf_items = {r['parent_asin']: r['interaction_count'] for r in map(json.loads, (root/'cf/items.jsonl').read_text().splitlines())}
            self.assertEqual(cf_items, {'A': 2, 'B': 1})
            with self.assertRaises(ValueError):
                count_product_interactions(reviews, counts)
            with self.assertRaises(ValueError):
                interaction_product_ids(meta, counts, 3)

    def test_strategy_paths(self):
        summary = dict(interactions=1, unique_users=1, unique_products=1, catalogue_products=1,
                       users_with_multiple_products=0, sparsity=0, duplicate_records_removed=0)
        for strategy, folder in [('first','first'), ('popular','popularity_ranked'),
                                 ('popularity_ranked','popularity_ranked'), ('interaction-focused','interaction-focused')]:
            with self.subTest(strategy=strategy):
                with patch('sys.argv', ['prepare_review', '--strategy', strategy, '--count', '5000']), patch.object(prepare_review, 'prepare_reviews', return_value={}) as run, patch.object(Path, 'write_text'), patch('builtins.print'):
                    prepare_review.main()
                    self.assertEqual(run.call_args.args[1], prepare_review.PROJECT_ROOT / f'data/processed/meta/{folder}/5000_electronic/5000_elec.jsonl')
                    self.assertEqual(run.call_args.args[2], prepare_review.PROJECT_ROOT / f'data/processed/review/{folder}/5000_electronic/interactions.jsonl')
                with patch('sys.argv', ['prepare_cf', '--strategy', strategy, '--count', '5000']), patch.object(prepare_cf, 'prepare_cf', return_value=summary) as run, patch('builtins.print'):
                    prepare_cf.main()
                    self.assertEqual(run.call_args.args[0], prepare_cf.ROOT / f'data/processed/review/{folder}/5000_electronic/interactions.jsonl')
                    self.assertEqual(run.call_args.args[2], run.call_args.args[0].parent / 'cf')


if __name__ == '__main__':
    unittest.main()
