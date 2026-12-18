"""Check browser-origin handling without model artifacts or a running server."""

from dataclasses import replace
import json
import os
import unittest
from unittest.mock import patch

from api.main import create_app
from api.settings import Settings


async def cors_request(app, origin, method="GET", path="/health"):
    headers = [(b"origin", origin.encode())]
    if method == "OPTIONS":
        headers.append((b"access-control-request-method", b"GET"))
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
             "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
             "query_string": b"", "root_path": "", "headers": headers,
             "server": ("test", 80), "client": ("127.0.0.1", 1234)}
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    await app(scope, receive, send)
    start = next(message for message in messages if message["type"] == "http.response.start")
    return start["status"], dict(start["headers"]), b"".join(message.get("body", b"") for message in messages)


class CORSTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_and_deployed_origins_can_read_health(self):
        app = create_app(Settings())
        for origin in ("http://localhost:8080", "http://127.0.0.1:8080", "https://tlucascoder.github.io"):
            with self.subTest(origin=origin):
                status, headers, body = await cors_request(app, origin)
                self.assertEqual(status, 200)
                self.assertEqual(headers[b"access-control-allow-origin"], origin.encode())
                self.assertEqual(json.loads(body)["status"], "unavailable")

    async def test_other_origins_are_not_allowed_and_errors_keep_cors_headers(self):
        app = create_app(Settings())
        _, headers, _ = await cors_request(app, "https://unrelated.example")
        self.assertNotIn(b"access-control-allow-origin", headers)
        status, headers, _ = await cors_request(app, "http://localhost:8080", path="/users")
        self.assertEqual(status, 503)
        self.assertEqual(headers[b"access-control-allow-origin"], b"http://localhost:8080")

    async def test_preflight_honours_explicit_origin(self):
        app = create_app(replace(Settings(), cors_origins=("https://demo.example",)))
        status, headers, _ = await cors_request(app, "https://demo.example", "OPTIONS")
        self.assertEqual(status, 200)
        self.assertEqual(headers[b"access-control-allow-origin"], b"https://demo.example")
        self.assertEqual(headers[b"access-control-allow-methods"], b"GET")
        status, _, _ = await cors_request(app, "http://localhost:8080", "OPTIONS")
        self.assertEqual(status, 400)

    def test_environment_overrides_and_empty_list(self):
        with patch.dict(os.environ, {"CORS_ORIGINS": " https://demo.example/,http://localhost:9000 , "}):
            self.assertEqual(Settings.from_env().cors_origins, ("https://demo.example", "http://localhost:9000"))
        with patch.dict(os.environ, {"CORS_ORIGINS": ""}):
            self.assertEqual(Settings.from_env().cors_origins, ())
