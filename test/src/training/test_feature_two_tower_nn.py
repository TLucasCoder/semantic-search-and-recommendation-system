import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.data.loader import load_feature_data
from src.training.models.feature_two_tower_nn import FeatureTwoTowerModel
from src.training.models.matrix_factorisation import model_from_state
from src.training.train_cf import softmax_cross_entropy_loss


class FeatureModelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        text = np.array([[1, 0], [0, 1], [0.5, 0.5], [0.2, 0.8]], dtype=np.float32)
        categories = np.array([[2, 0], [3, 4], [1, 0], [2, 3]], dtype=np.int64)
        np.savez(self.root / "items.npz", text_features=text, category_ids=categories, category_mask=categories != 0)
        (self.root / "item_ids.json").write_text(json.dumps(["p0", "p1", "p2", "p3"]))
        partitions = {}
        for name in ("retrieval_train", "reranker_train", "validation", "test"):
            np.savez(self.root / f"{name}.npz", user_indices=np.array([0, 0], dtype=np.int64),
                     item_indices=np.array([0, 1], dtype=np.int64), timestamps=np.array([10, 20], dtype=np.int64),
                     history_counts=np.array([0, 1], dtype=np.int64),
                     history_text_features=np.array([[0, 0], [1, 0]], dtype=np.float32))
            partitions[name] = {"examples": 2}
        manifest = {"schema_version": 1, "interaction_type": "implicit", "positive_label": 1,
                    "num_users": 2, "num_items": 4, "text_dim": 2, "category_shape": [4, 2],
                    "category_vocabulary_size": 5, "partitions": partitions}
        (self.root / "manifest.json").write_text(json.dumps(manifest))

    def model(self, data):
        return FeatureTwoTowerModel(
            data.manifest["num_users"], data.manifest["num_items"], k_factor=3,
            item_text_features=data.item_text_features, item_categories=data.item_categories,
            item_category_mask=data.item_category_mask, num_categories=data.manifest["category_vocabulary_size"],
            trained_user_mask=data.trained_user_mask, trained_item_mask=data.trained_item_mask, id_dropout=0,
        )

    def test_loader_preserves_query_alignment_after_shuffle(self):
        data = load_feature_data(self.root, batch_size=1)
        self.assertEqual(data.trained_user_mask.tolist(), [True, False])
        self.assertEqual(data.trained_item_mask.tolist(), [True, True, False, False])
        for batch in data.loaders["retrieval_train"]:
            item = batch["item_indices"].item()
            expected = [0, 0] if item == 0 else [1, 0]
            self.assertEqual(batch["history_text_features"].tolist(), [expected])

    def test_candidate_scoring_backward_and_checkpoint_reload(self):
        data = load_feature_data(self.root, batch_size=2)
        model = self.model(data)
        batch = next(iter(data.loaders["validation"]))
        candidates = torch.tensor([[0, 2, 3], [1, 2, 3]])
        before = model.item_tower[0].weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scores = model.score_candidates(batch["user_indices"], candidates, batch["history_text_features"])
        self.assertEqual(scores.shape, (2, 3))
        loss = softmax_cross_entropy_loss(scores[:, 0], scores[:, 1:])
        loss.backward()
        self.assertTrue(torch.isfinite(model.user_tower[0].weight.grad).all())
        self.assertTrue(torch.isfinite(model.category_embedding.weight.grad).all())
        optimizer.step()
        self.assertFalse(torch.equal(before, model.item_tower[0].weight))
        model.eval()
        expected = model.score_candidates(batch["user_indices"], candidates, batch["history_text_features"])
        checkpoint = self.root / "model.pth"
        torch.save(model.state_dict(), checkpoint)
        restored = model_from_state(torch.load(checkpoint, weights_only=True)).eval()
        torch.testing.assert_close(expected, restored.score_candidates(
            batch["user_indices"], candidates, batch["history_text_features"]))
        self.assertEqual(model.user_tower[0].in_features, 5)
        self.assertEqual(model.item_tower[0].in_features, 13)

    def test_history_changes_user_representation_and_is_required(self):
        model = self.model(load_feature_data(self.root)).eval()
        users = torch.tensor([0, 0])
        history = torch.tensor([[1., 0.], [0., 1.]])
        vectors = model.encode_user(users, history)
        self.assertFalse(torch.allclose(vectors[0], vectors[1]))
        with self.assertRaisesRegex(ValueError, "history"):
            model(users, torch.tensor([0, 1]))

    def test_padding_and_untrained_ids_do_not_affect_representations(self):
        model = self.model(load_feature_data(self.root)).eval()
        before_item = model.encode_item(torch.tensor([2]))
        before_user = model.encode_user(torch.tensor([1]), torch.zeros(1, 2))
        with torch.no_grad():
            model.item_embedding.weight[2].fill_(100)
            model.user_embedding.weight[1].fill_(100)
            model.category_embedding.weight[0].fill_(100)
        torch.testing.assert_close(before_item, model.encode_item(torch.tensor([2])))
        torch.testing.assert_close(before_user, model.encode_user(torch.tensor([1]), torch.zeros(1, 2)))
        ranked, _ = model.recommend_indices(0, 4, [0], history_text_features=torch.zeros(2))
        self.assertEqual(set(ranked), {1, 2, 3})

    def test_loader_rejects_malformed_bundle(self):
        path = self.root / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["text_dim"] = 99
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "text features"):
            load_feature_data(self.root)


if __name__ == "__main__":
    unittest.main()
