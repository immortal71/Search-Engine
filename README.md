# Mini Search Engine

This repository contains a minimal search engine prototype to get started:

- Crawl seed URLs and extract text
- Build a TF-IDF index
- Serve search via a FastAPI endpoint
- Simple web UI to query the API

Run locally
---
1. Create and activate a virtual environment and install deps:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Crawl and build the index (creates `data/index.pkl`):

```powershell
python -m src.crawl_and_index
```

3. Start the API server:

```powershell
uvicorn src.api:app --reload --port 8000
```

4. Open `web/index.html` in your browser and search.

Extra features:
- Optional Redis-backed rate limiting: set `REDIS_URL` env var to enable a Redis-based sliding window limiter.
- Clustering: `/search?meta=true` returns `clusters` with `groups` (doc indices) and `labels` (top terms per cluster).
- Persistent result cache stored under `data/search_cache.db`.

Docker:
```sh
docker build -t mini-search .
docker run -p 8000:8000 mini-search
```

Files created
---
- [src/crawler.py](src/crawler.py) - simple crawler
- [src/indexer.py](src/indexer.py) - TF-IDF indexer and search
- [src/crawl_and_index.py](src/crawl_and_index.py) - CLI to crawl + index
- [src/api.py](src/api.py) - FastAPI search API
- [web/index.html](web/index.html) - minimal web UI
- [requirements.txt](requirements.txt)

Next steps
---
- Extend indexing (BM25), add pagination, caching, and richer UI
- Add tests and CI
