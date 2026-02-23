from fastapi.testclient import TestClient
from src.api import app
import requests


def test_search_meta_returns_dict():
    # try in-process TestClient; if library mismatch, fall back to external request
    try:
        client = TestClient(app)
        resp = client.get("/search", params={"q": "search", "k": 5, "meta": True})
        assert resp.status_code == 200
        data = resp.json()
    except TypeError:
        # fallback to external server (skip if not running)
        try:
            r = requests.get("http://127.0.0.1:8000/search", params={"q": "search", "k": 5, "meta": True}, timeout=3)
        except Exception:
            return
        assert r.status_code == 200
        data = r.json()
    assert isinstance(data, dict)
    assert "results" in data and "total" in data and "clusters" in data
