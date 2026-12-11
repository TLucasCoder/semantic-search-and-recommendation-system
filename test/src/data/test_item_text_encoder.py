from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.exceptions import NotFittedError

from src.data.feature import ItemText
from src.data.item_text_encoder import ItemTextEncoder


class ItemTextEncoderTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            ItemText("charger", 0, "USB-C charger 65W not Lightning"),
            ItemText("cable", 1, "USB-C cable 65W HDMI 2.1"),
            ItemText("headphones", 2, "Wireless headphones audio music"),
            ItemText("new_item", 3, "USB-C charger heldoutuniqueterm"),
            ItemText("empty", 4, ""),
            ItemText("oov", 5, "unseenwordonly"),
        ]

    def test_fits_training_items_only_and_transforms_all_items(self):
        encoder = ItemTextEncoder(embedding_dim=2)
        encoder.fit(self.records, [2, 0, 1, 0])
        self.assertEqual(encoder.training_item_indices_, (0, 1, 2))
        self.assertNotIn("heldoutuniqueterm", encoder.vectorizer.vocabulary_)
        self.assertNotIn("unseenwordonly", encoder.vectorizer.vocabulary_)
        for term in ("usb-c", "65w", "not", "2.1"):
            self.assertIn(term, encoder.vectorizer.vocabulary_)
        embeddings = encoder.transform(self.records)
        self.assertEqual(embeddings.shape, (6, 2))
        self.assertEqual(embeddings.dtype, np.float32)
        self.assertTrue(np.isfinite(embeddings).all())
        np.testing.assert_allclose(np.linalg.norm(embeddings[:4], axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(embeddings[4:], np.zeros((2, 2)))
        expected = encoder.transform([ItemText("new_item", 0, self.records[3].text)])
        np.testing.assert_allclose(embeddings[3], expected[0], atol=1e-6)

    def test_save_reload_preserves_vectors(self):
        encoder = ItemTextEncoder(embedding_dim=2).fit(self.records, [0, 1, 2])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "item_text_encoder.joblib"
            encoder.save(path)
            restored = ItemTextEncoder.load(path)
            np.testing.assert_array_equal(restored.transform(self.records), encoder.transform(self.records))

    def test_requires_fitting_before_transform(self):
        with self.assertRaises(NotFittedError):
            ItemTextEncoder(embedding_dim=2).transform(self.records)

    def test_failed_refit_preserves_fitted_encoder(self):
        encoder = ItemTextEncoder(embedding_dim=2).fit(self.records, [0, 1, 2])
        before = encoder.transform(self.records)
        identical = [ItemText("first", 0, "charger"), ItemText("second", 1, "charger")]
        with self.assertRaisesRegex(ValueError, "fewer terms"):
            encoder.fit(identical, [0, 1])
        np.testing.assert_array_equal(encoder.transform(self.records), before)

    def test_rejects_invalid_or_insufficient_training_indices(self):
        for indices in ([], [0], [0, 0], [0, -1], [0, 6], [0, True], [0, 1.5]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                ItemTextEncoder(embedding_dim=2).fit(self.records, indices)

    def test_rejects_misaligned_records(self):
        with self.assertRaisesRegex(ValueError, "ordered"):
            ItemTextEncoder(embedding_dim=2).fit(list(reversed(self.records)), [0, 1, 2])

    def test_rejects_empty_training_text_and_small_vocabulary(self):
        empty = [ItemText("first", 0, ""), ItemText("second", 1, "")]
        with self.assertRaisesRegex(ValueError, "no usable text"):
            ItemTextEncoder(embedding_dim=2).fit(empty, [0, 1])
        identical = [ItemText("first", 0, "charger"), ItemText("second", 1, "charger")]
        with self.assertRaisesRegex(ValueError, "fewer terms"):
            ItemTextEncoder(embedding_dim=2).fit(identical, [0, 1])


if __name__ == "__main__":
    unittest.main()
