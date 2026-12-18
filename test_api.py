"""Offline API tests: every provider is stubbed, so they need no keys and spend no quota."""
import os
import time

# Set before importing app: load_dotenv() does not override variables that already exist
os.environ["GROQ_API_KEY"] = "test-key"
os.environ["MLFLOW_TRACKING_URI"] = ""  # never log test runs to DagsHub

import langchain_huggingface
import pytest
import requests
from fastapi.testclient import TestClient


def _no_network(*args, **kwargs):
    raise RuntimeError("network access is disabled in tests")


_real_get, _real_embeddings = requests.get, langchain_huggingface.HuggingFaceEmbeddings
requests.get = _no_network
langchain_huggingface.HuggingFaceEmbeddings = lambda **kwargs: None  # skip the model download
import app as atlas

requests.get, langchain_huggingface.HuggingFaceEmbeddings = _real_get, _real_embeddings

client = TestClient(atlas.app)
DAY_MS = 86_400_000


def make_bars(n=250):
    now = int(time.time() * 1000)
    return [{"t": now - (n - i) * DAY_MS, "c": 100 + i, "h": 101 + i, "l": 99 + i, "v": 1000 + i} for i in range(n)]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(requests, "get", _no_network)
    for name in ("_hist_cache", "_daily_cache", "_details_cache", "_pg_cache", "_news_cache",
                 "_eps_cache", "_av_cache", "_cik_map", "_bm25_index"):
        monkeypatch.setattr(atlas, name, {})


@pytest.fixture
def polygon(monkeypatch):
    def fake(path, params=None):
        if path.startswith("/v3/reference/tickers/"):
            return {"results": {"name": "Apple Inc.", "market_cap": 3e12, "currency_name": "usd"}}
        if path.startswith("/v2/aggs/"):
            return {"results": make_bars()}
        return {"results": [{"title": "Apple news", "publisher": {"name": "Wire"}, "article_url": "https://example.com",
                             "published_utc": "2026-01-02T10:00:00Z", "description": "Text",
                             "insights": [{"ticker": "AAPL", "sentiment": "positive"}]}]}

    monkeypatch.setattr(atlas, "pg_get", fake)


def test_health():
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["llm_model"]


def test_search_matches_ticker_and_name(monkeypatch):
    monkeypatch.setattr(atlas, "_company_list", [{"ticker": "AAPL", "name": "Apple Inc."}])
    assert client.get("/api/search?q=aapl").json()["results"][0]["ticker"] == "AAPL"
    assert client.get("/api/search?q=barclays").json()["results"][0]["ticker"] == "BARC.L"
    assert client.get("/api/search").json() == {"results": []}


def test_quote_is_built_from_bars_and_sec_eps(polygon, monkeypatch):
    monkeypatch.setattr(atlas, "ttm_eps", lambda ticker: 10.0)
    body = client.get("/api/quote/AAPL").json()
    assert (body["price"], body["previous_close"]) == (349, 348)
    assert (body["52w_high"], body["52w_low"]) == (350, 99)
    assert body["pe_ratio"] == 34.9
    assert body["volume"] == 1249


def test_history_respects_period(polygon):
    month = client.get("/api/history/AAPL?period=1mo").json()
    half_year = client.get("/api/history/AAPL?period=6mo").json()
    assert 28 <= len(month["prices"]) <= 31
    assert len(half_year["prices"]) > len(month["prices"])
    assert len(month["dates"]) == len(month["prices"])


def test_history_reports_rate_limit(monkeypatch):
    monkeypatch.setattr(atlas, "pg_get", lambda *a, **k: {"status": "ERROR", "error": "You've exceeded the maximum requests"})
    monkeypatch.setattr(atlas, "av_history", lambda *a, **k: None)
    assert "rate-limited" in client.get("/api/history/AAPL").json()["error"]


def test_news_has_date_and_sentiment(polygon):
    item = client.get("/api/news/AAPL").json()["news"][0]
    assert item["published"] == "2026-01-02" and item["sentiment"] == "positive"


def test_analyse_gives_the_llm_the_latest_news(polygon, monkeypatch):
    prompts = []
    monkeypatch.setattr(atlas, "ask_llm", lambda p: prompts.append(p) or "1. Check revenue")
    monkeypatch.setattr(atlas, "retrieve_10k_context", lambda *a, **k: "Revenue was $1.")
    body = client.post("/api/analyse", json={"ticker": "aapl", "question": "How is revenue?"}).json()
    assert body["report"] and body["news_used"][0]["title"] == "Apple news"
    assert "[2026-01-02] Apple news" in prompts[-1]


def test_analyse_works_without_a_10k(polygon, monkeypatch):
    monkeypatch.setattr(atlas, "ask_llm", lambda p: "1. Report")
    monkeypatch.setattr(atlas, "retrieve_10k_context", lambda *a, **k: None)
    assert client.post("/api/analyse", json={"ticker": "HSBA.L", "question": "Outlook?"}).json()["report"]


def test_analyse_without_groq_key(monkeypatch):
    monkeypatch.setattr(atlas, "GROQ_API_KEY", "")
    assert "GROQ_API_KEY" in client.post("/api/analyse", json={"ticker": "AAPL", "question": "x"}).json()["error"]
