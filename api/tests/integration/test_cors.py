"""Cross-origin access: only the configured origins get CORS headers."""

import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.middleware import add_cors
from app.main import app as real_app

ALLOWED = "http://localhost:8501"
OTHER = "http://evil.example"
PREFLIGHT = {
    "Access-Control-Request-Method": "POST",
    "Access-Control-Request-Headers": "authorization",
}


def sample_app(origins: list[str]) -> TestClient:
    sample = FastAPI()
    add_cors(sample, origins)

    @sample.get("/ping")
    def ping() -> dict[str, str]:
        return {"ok": "yes"}

    return TestClient(sample)


class TestCors(unittest.TestCase):
    def test_allowed_origin_gets_headers(self):
        client = sample_app([ALLOWED])
        response = client.get("/ping", headers={"Origin": ALLOWED})
        self.assertEqual(response.headers["access-control-allow-origin"], ALLOWED)
        self.assertNotIn("access-control-allow-credentials", response.headers)

    def test_preflight_from_allowed_origin_is_approved(self):
        response = sample_app([ALLOWED]).options("/ping", headers={"Origin": ALLOWED, **PREFLIGHT})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], ALLOWED)
        self.assertIn("authorization", response.headers["access-control-allow-headers"].lower())

    def test_other_origin_gets_no_allow_header(self):
        client = sample_app([ALLOWED])
        response = client.get("/ping", headers={"Origin": OTHER})
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_preflight_from_other_origin_is_refused(self):
        response = sample_app([ALLOWED]).options("/ping", headers={"Origin": OTHER, **PREFLIGHT})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_no_configured_origins_means_no_cors_headers(self):
        client = sample_app([])
        response = client.get("/ping", headers={"Origin": ALLOWED})
        self.assertNotIn("access-control-allow-origin", response.headers)
        self.assertEqual(
            client.options("/ping", headers={"Origin": ALLOWED, **PREFLIGHT}).status_code, 405
        )


class TestRealAppWiring(unittest.TestCase):
    """The app reads its origins from config/app.yaml."""

    def setUp(self):
        self.client = TestClient(real_app)

    def test_configured_origin_is_allowed(self):
        response = self.client.get("/health", headers={"Origin": ALLOWED})
        self.assertEqual(response.headers["access-control-allow-origin"], ALLOWED)

    def test_unlisted_origin_is_not(self):
        response = self.client.get("/health", headers={"Origin": OTHER})
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_request_id_is_readable_by_the_page(self):
        response = self.client.get("/health", headers={"Origin": ALLOWED})
        self.assertIn("x-request-id", response.headers["access-control-expose-headers"].lower())
