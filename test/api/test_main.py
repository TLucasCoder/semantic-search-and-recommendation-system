"""Exercise the actual ASGI routes and V3 inference without external HTTP clients."""

import json
import shutil
import unittest
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import torch

from api.main import create_app
from api.settings import Settings
from src.data.loader import PROJECT_ROOT, file_sha256
from src.data.reranker_features import feature_fingerprints, normalise_popularity, training_events
from src.model_inference.v3_inference import V3Recommender
from src.model_inference.v3_service import V3RecommendationService
from src.training.models.reranker_mlp import RerankerMLP, TRAINING_CONFIG
from test.src.training.test_reranker import fixture, retrieval_model


def catalogue_rows(data):
    return [{"parent_asin": item, "title": f"Product {index}", "categories": ["Electronics"],
             "features": ["Example feature"], "images": [{"variant": "MAIN", "large": f"https://example.com/{item}.jpg"}]}
            for index, item in enumerate(data.parent_asins)]


def service_fixture():
    data = fixture()
    counts = torch.bincount(torch.tensor([e.item_index for e in training_events(data)]), minlength=8)
    pipeline = V3Recommender(retrieval_model(data), RerankerMLP(), normalise_popularity(counts),
                             config=dict(TRAINING_CONFIG), item_ids=data.parent_asins)
    service = V3RecommendationService(pipeline, data, {"user-0": 0, "user-1": 1}, catalogue_rows(data))
    return service, data


class SearchFixture:
    def __init__(self, data):
        self.metadata = catalogue_rows(data)
        self.item_rows = {item: index for index, item in enumerate(data.parent_asins)}

    def search(self, query, k=10, exclude_items=()):
        return [{"parent_asin": item, "score": 1. / (index + 1), "title": f"Product {index}"}
                for item, index in self.item_rows.items() if item not in exclude_items][:k]

    def similar_items(self, item_id, k=10, exclude_items=()):
        return self.search(item_id, k, {*exclude_items, item_id})


async def request(app, url, method="GET"):
    parsed = urlsplit(url)
    messages = []
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
             "scheme": "http", "path": parsed.path, "raw_path": parsed.path.encode(),
             "query_string": parsed.query.encode(), "root_path": "", "headers": [],
             "server": ("test", 80), "client": ("127.0.0.1", 1234)}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return status, json.loads(body)


class APITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)
        self.service, self.data = service_fixture()
        self.app = create_app(loaders={"v3": lambda: self.service, "tfidf": lambda: SearchFixture(self.data)})
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.addAsyncCleanup(self.lifespan.__aexit__, None, None, None)

    async def test_health_and_openapi_expose_v3(self):
        status, body = await request(self.app, "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body, {"status": "ready", "models": {"tfidf": True, "v3": True}})
        status, schema = await request(self.app, "/openapi.json")
        self.assertEqual(status, 200)
        self.assertIn("/users/{user_id}/recommendations", schema["paths"])
        self.assertIn("retrieval_score", schema["components"]["schemas"]["ProductScore"]["properties"])

    async def test_recommendations_match_direct_v3_inference(self):
        before = {name: tensor.clone() for name, tensor in self.service.pipeline.reranker.state_dict().items()}
        expected = self.service.pipeline.recommend(0, self.service.profiles[0], exclude_items={0, 2, 4, 6}, k=2)
        status, results = await request(self.app, "/users/user-0/recommendations?k=2")
        self.assertEqual(status, 200)
        self.assertEqual([r["parent_asin"] for r in results], [r["parent_asin"] for r in expected])
        for actual, direct in zip(results, expected):
            self.assertAlmostEqual(actual["score"], direct["score"])
            self.assertAlmostEqual(actual["retrieval_score"], direct["retrieval_score"])
            self.assertIn("title", actual)
            self.assertIn("image_url", actual)
        for name, tensor in self.service.pipeline.reranker.state_dict().items():
            torch.testing.assert_close(before[name], tensor, rtol=0, atol=0)

    async def test_profiles_use_both_training_windows_and_no_heldout_events(self):
        q = self.data.loaders["test"].dataset.tensors
        torch.testing.assert_close(self.service.profiles, q["history_text_features"], rtol=0, atol=0)
        status, history = await request(self.app, "/users/user-0/history")
        self.assertEqual(status, 200)
        self.assertEqual([row["parent_asin"] for row in history], ["p6", "p4", "p2", "p0"])
        self.assertEqual([row["timestamp"] for row in history], [5, 4, 3, 1])
        # Held-out positives remain eligible; they are not serving-history exclusions.
        status, results = await request(self.app, "/users/user-0/recommendations")
        self.assertEqual(status, 200)
        self.assertEqual({r["parent_asin"] for r in results}, {"p1", "p3", "p5", "p7"})

    async def test_explicit_exclusions_and_exhausted_pool(self):
        status, results = await request(self.app, "/users/user-0/recommendations?exclude_items=p1&exclude_items=p5&exclude_items=unknown")
        self.assertEqual(status, 200)
        self.assertEqual({r["parent_asin"] for r in results}, {"p3", "p7"})
        status, results = await request(self.app, "/users/user-0/recommendations?exclude_items=p1&exclude_items=p3&exclude_items=p5&exclude_items=p7")
        self.assertEqual((status, results), (200, []))

    async def test_user_and_history_pagination(self):
        status, users = await request(self.app, "/users?limit=1&offset=1")
        self.assertEqual((status, users), (200, [{"user_id": "user-1", "history_count": 3}]))
        status, history = await request(self.app, "/users/user-0/history?limit=1&offset=1")
        self.assertEqual(status, 200)
        self.assertEqual([r["parent_asin"] for r in history], ["p4"])
        self.assertEqual(await request(self.app, "/users?offset=1000"), (200, []))

    async def test_unknown_entities_return_404(self):
        for url in ("/users/missing/recommendations", "/users/missing/history", "/items/missing", "/items/missing/similar"):
            with self.subTest(url=url):
                self.assertEqual((await request(self.app, url))[0], 404)

    async def test_invalid_query_parameters_return_422(self):
        for url in ("/users/user-0/recommendations?k=0", "/users/user-0/recommendations?k=101",
                    "/users?limit=0", "/users?offset=-1", "/users/user-0/history?limit=101",
                    "/search?q=", "/search?q=%20%20", "/search?q=cable&k=-1"):
            with self.subTest(url=url):
                self.assertEqual((await request(self.app, url))[0], 422)

    async def test_recommendation_k_respects_configured_candidate_limit(self):
        self.service.pipeline.config["candidate_k"] = 2
        self.assertEqual((await request(self.app, "/users/user-0/recommendations?k=3"))[0], 422)

    async def test_search_similarity_and_product_details(self):
        status, results = await request(self.app, "/search?q=cable&k=2&exclude_items=p0")
        self.assertEqual(status, 200)
        self.assertEqual([r["parent_asin"] for r in results], ["p1", "p2"])
        self.assertEqual(results[0]["categories"], ["Electronics"])
        self.assertNotIn("retrieval_score", results[0])
        status, results = await request(self.app, "/items/p0/similar?k=2&exclude_items=p1")
        self.assertEqual(status, 200)
        self.assertEqual([r["parent_asin"] for r in results], ["p2", "p3"])
        status, product = await request(self.app, "/items/p0")
        self.assertEqual(status, 200)
        self.assertEqual(product["title"], "Product 0")
        self.assertNotIn("score", product)

    async def test_startup_failure_keeps_other_service_available(self):
        def fail():
            raise OSError("Missing checkpoint")
        app = create_app(loaders={"v3": fail, "tfidf": lambda: SearchFixture(self.data)})
        with self.assertLogs("api.main", level="ERROR"):
            async with app.router.lifespan_context(app):
                self.assertEqual((await request(app, "/health"))[1],
                                 {"status": "degraded", "models": {"tfidf": True, "v3": False}})
                self.assertEqual((await request(app, "/users/user-0/recommendations"))[0], 503)
                self.assertEqual((await request(app, "/search?q=cable"))[0], 200)
                self.assertEqual((await request(app, "/items/p0"))[0], 200)
        self.assertIsNone(app.state.tfidf)
        self.assertIsNone(app.state.v3)

    async def test_search_failure_keeps_recommendations_available(self):
        def fail():
            raise ValueError("Invalid search assets")
        app = create_app(loaders={"v3": lambda: self.service, "tfidf": fail})
        with self.assertLogs("api.main", level="ERROR"):
            async with app.router.lifespan_context(app):
                self.assertEqual((await request(app, "/users/user-0/recommendations"))[0], 200)
                self.assertEqual((await request(app, "/search?q=cable"))[0], 503)
                self.assertEqual((await request(app, "/items/p0"))[0], 200)

    async def test_all_services_unavailable_health(self):
        def fail():
            raise OSError("Missing assets")
        app = create_app(loaders={"v3": fail, "tfidf": fail})
        with self.assertLogs("api.main", level="ERROR"):
            async with app.router.lifespan_context(app):
                self.assertEqual((await request(app, "/health"))[1]["status"], "unavailable")


class CheckpointServiceTests(unittest.TestCase):
    def test_checkpoint_loading_verifies_sources_and_accepts_relocated_overrides(self):
        torch.set_num_threads(1)
        data = fixture()
        root = PROJECT_ROOT / "artifacts/workspace" / f"api_test_{uuid4().hex}"
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        users = root / "users.jsonl"
        users.write_text('\n'.join(json.dumps({"user_id": f"user-{u}", "user_index": u}) for u in range(2)), encoding="utf-8")
        catalogue = root / "catalogue.jsonl"
        catalogue.write_text('\n'.join(json.dumps(row) for row in catalogue_rows(data)), encoding="utf-8")
        data.manifest["sources"] = {name: {"path": f"missing/{name}.jsonl", "sha256": file_sha256(path)}
                                    for name, path in (("users", users), ("catalogue", catalogue))}
        features = root / "features"
        features.mkdir()
        (features / "manifest.json").write_text(json.dumps(data.manifest), encoding="utf-8")
        (features / "item_ids.json").write_text(json.dumps(data.parent_asins), encoding="utf-8")
        np.savez(features / "items.npz", text_features=data.item_text_features.numpy(),
                 category_ids=data.item_categories.numpy(), category_mask=data.item_category_mask.numpy())
        for name, loader in data.loaders.items():
            np.savez(features / f"{name}.npz", **{n: t.numpy() for n, t in loader.dataset.tensors.items()})
        retrieval = root / "retrieval.pth"
        fingerprints = feature_fingerprints(features)
        torch.save({"state_dict": retrieval_model(data).state_dict(), "data": {"feature_files": fingerprints}}, retrieval)
        reranker = root / "reranker.pth"
        torch.save({"state_dict": RerankerMLP().state_dict(), "config": dict(TRAINING_CONFIG),
                    "popularity": torch.ones(8), "provenance": {"retrieval_sha256": file_sha256(retrieval),
                                                                "feature_files": fingerprints}}, reranker)
        service = V3RecommendationService.from_checkpoints(
            retrieval, reranker, features, users_path=users, catalogue_path=catalogue)
        self.assertTrue(service.recommend("user-0"))
        self.assertFalse(hasattr(service.pipeline, "data"))
        users.write_text('{}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            V3RecommendationService.from_checkpoints(
                retrieval, reranker, features, users_path=users, catalogue_path=catalogue)


if __name__ == "__main__":
    unittest.main()
