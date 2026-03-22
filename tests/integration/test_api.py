"""Integration tests for the FastAPI server."""

import pytest
from fastapi.testclient import TestClient

from nlp_pipeline.api.server import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    def test_health(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data


class TestPreprocessEndpoint:
    def test_preprocess(self, client: TestClient):
        resp = client.post(
            "/preprocess",
            json={"texts": ["Hello <b>World</b>!", "Visit https://x.com"]},
        )
        assert resp.status_code == 200
        texts = resp.json()["texts"]
        assert len(texts) == 2
        assert "<b>" not in texts[0]

    def test_custom_steps(self, client: TestClient):
        resp = client.post(
            "/preprocess",
            json={"texts": ["HELLO WORLD"], "steps": ["lowercase"]},
        )
        assert resp.status_code == 200
        assert resp.json()["texts"] == ["hello world"]


class TestSummarizeEndpoint:
    def test_textrank(self, client: TestClient):
        long_text = (
            "NLP is important. It helps computers understand text. "
            "Many applications exist. Translation is one. Summarization is another. "
            "Deep learning powers modern NLP. Transformers are key. "
            "BERT changed the field. GPT generates text. The future is bright."
        )
        resp = client.post(
            "/summarize",
            json={"text": long_text, "method": "textrank"},
        )
        assert resp.status_code == 200
        summary = resp.json()["summary"]
        assert len(summary) > 0


class TestKeywordsEndpoint:
    def test_rake(self, client: TestClient):
        resp = client.post(
            "/keywords",
            json={
                "text": "Machine learning algorithms build mathematical models from data.",
                "method": "rake",
                "top_k": 3,
            },
        )
        assert resp.status_code == 200
        kws = resp.json()["keywords"]
        assert len(kws) <= 3


class TestLanguageDetection:
    def test_detect(self, client: TestClient):
        resp = client.post(
            "/detect_language",
            json={"texts": ["this is english text"], "top_k": 2},
        )
        assert resp.status_code == 200
        results = resp.json()["results"]
        assert len(results) == 1
        assert results[0][0]["language"] == "en"
