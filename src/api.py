from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from .indexer import search, load_index, suggest_prefix, predict_next, cluster_results
import time
import json
import math
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "data")
QUERIES_LOG = os.path.join(DATA_DIR, "queries.log")
HISTORY_PATH = os.path.join(DATA_DIR, "search_history.json")

_RATE_LIMIT = {}  # simple in-memory rate limit state per ip
_RATE_WINDOW = 60  # seconds
_RATE_MAX = 120  # max requests per window per ip
_REDIS_URL = os.environ.get("REDIS_URL")
_USE_REDIS = False
_redis_client = None
if _REDIS_URL:
    try:
        import redis
        _redis_client = redis.from_url(_REDIS_URL)
        # quick sanity check
        _redis_client.ping()
        _USE_REDIS = True
    except Exception:
        _USE_REDIS = False

app = FastAPI(title="Mini Search API")

class SearchResult(BaseModel):
    url: str
    score: float
    snippet: str
    snippet_html: str | None = None

@app.on_event("startup")
def startup_event():
    # warm load
    load_index()


@app.middleware("http")
async def simple_rate_limiter(request: Request, call_next):
    # rate limit via redis if available, otherwise in-memory
    ip = request.client.host if request.client else "unknown"
    now = int(time.time())
    if _USE_REDIS and _redis_client:
        key = f"rate:{ip}:{now // _RATE_WINDOW}"
        try:
            val = _redis_client.incr(key)
            if val == 1:
                _redis_client.expire(key, _RATE_WINDOW)
            if val > _RATE_MAX:
                return JSONResponse(status_code=429, content={"detail": "Too many requests"})
        except Exception:
            pass
        return await call_next(request)

    # fallback in-memory
    state = _RATE_LIMIT.get(ip, [])
    # drop old
    state = [t for t in state if now - t < _RATE_WINDOW]
    if len(state) >= _RATE_MAX:
        return JSONResponse(status_code=429, content={"detail": "Too many requests"})
    state.append(now)
    _RATE_LIMIT[ip] = state
    return await call_next(request)

@app.get("/search")
def api_search(
    request: Request,
    q: str = Query(..., min_length=1),
    k: int = 10,
    method: str = Query('bm25', regex='^(bm25|tfidf)$'),
    page: int = Query(1, ge=1),
    per_page: int = Query(10, ge=1, le=100),
    meta: bool = Query(False),
    cluster_k: Optional[int] = Query(3, ge=1, le=10),
):
    # perform search
    results = search(q, top_k=k, method=method, page=page, per_page=per_page)

    # log query
    try:
        os.makedirs(os.path.dirname(QUERIES_LOG), exist_ok=True)
        rec = {"ts": time.time(), "q": q, "method": method, "ip": request.client.host if request.client else None}
        with open(QUERIES_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass

    # update simple user history
    try:
        os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
        history = {}
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                try:
                    history = json.load(f)
                except Exception:
                    history = {}
        ip = request.client.host if request.client else "unknown"
        history.setdefault(ip, []).append({"q": q, "ts": time.time()})
        # keep last 100
        history[ip] = history[ip][-100:]
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f)
    except Exception:
        pass

    if not meta:
        return results

    # compute metadata and clusters
    total = len(results) * (math.ceil(k / per_page)) if results else 0
    page_count = math.ceil(total / per_page) if per_page else 0
    # cluster top results by their document indices (we need indices from search)
    # search currently does not return indices; approximate by re-running BM25/TFIDF to get indices
    idx = load_index()
    doc_indices = []
    if idx:
        # compute sims again to obtain ordering
        if method == 'tfidf':
            vec = idx["tfidf_vectorizer"].transform([q])
            sims = linear_kernel(vec, idx["tfidf_matrix"]).flatten()
        else:
            # use tuned params if available
            k1 = idx.get("bm25_k1", 1.5)
            b = idx.get("bm25_b", 0.75)
            from .indexer import _bm25_scores
            sims = _bm25_scores(idx, q, k1=k1, b=b)
        top_idx = sims.argsort()[::-1]
        # pick the slice corresponding to requested page/per_page
        start = (page - 1) * per_page
        end = start + per_page
        doc_indices = list(map(int, top_idx[start:end]))

    clusters = cluster_results(idx, doc_indices, n_clusters=cluster_k) if doc_indices else {}
    # produce human-friendly labels for clusters
    cluster_labels_map = {}
    try:
        from .indexer import cluster_labels
        cluster_labels_map = cluster_labels(idx, clusters, top_n=3)
    except Exception:
        cluster_labels_map = {}

    return {
        "results": results,
        "total": total,
        "page": page,
        "per_page": per_page,
        "page_count": page_count,
        "clusters": {"groups": clusters, "labels": cluster_labels_map},
    }


@app.get("/suggest", response_model=List[str])
def api_suggest(q: str = Query(..., min_length=0), mode: str = Query('prefix', regex='^(prefix|next|phrase)$'), k: int = 10):
    """Suggest completions.

    mode=prefix -> complete current token
    mode=next -> predict next word given context
    """
    if mode == 'next':
        return predict_next(q, top_k=k)
    # phrase mode behaves like prefix but encourages multi-token completions
    return suggest_prefix(q, top_k=k)
