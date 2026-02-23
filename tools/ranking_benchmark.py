"""Lightweight ranking benchmark utilities.

Provides `run_benchmark(queries, top_k)` which compares BM25 and TF-IDF
on a simple coverage metric: fraction of top_k results that contain all
query tokens.
"""
from typing import List, Dict
import re
from src.indexer import load_index


def run_benchmark(queries: List[str], top_k: int = 10) -> Dict[str, float]:
    idx = load_index()
    if not idx:
        return {"bm25": 0.0, "tfidf": 0.0}
    token_re = re.compile(r"\w+", re.UNICODE)
    docs = idx.get("docs", [])
    bm25_total = 0.0
    tfidf_total = 0.0
    count = 0
    from src.indexer import _bm25_scores
    from sklearn.metrics.pairwise import linear_kernel

    for q in queries:
        toks = token_re.findall((q or "").lower())
        if not toks:
            continue
        # BM25
        b_scores = _bm25_scores(idx, q)
        b_top = b_scores.argsort()[::-1][:top_k]
        b_hits = 0
        for di in b_top:
            doc = docs[di].lower()
            if all(t in doc for t in toks):
                b_hits += 1
        bm25_total += (b_hits / max(1, len(b_top)))

        # TF-IDF
        vec = idx["tfidf_vectorizer"].transform([q])
        sims = linear_kernel(vec, idx["tfidf_matrix"]).flatten()
        t_top = sims.argsort()[::-1][:top_k]
        t_hits = 0
        for di in t_top:
            doc = docs[di].lower()
            if all(t in doc for t in toks):
                t_hits += 1
        tfidf_total += (t_hits / max(1, len(t_top)))

        count += 1

    if count == 0:
        return {"bm25": 0.0, "tfidf": 0.0}
    return {"bm25": bm25_total / count, "tfidf": tfidf_total / count}


if __name__ == "__main__":
    sample_queries = ["search", "web search", "search engine", "python tutorial", "fastapi"]
    print(run_benchmark(sample_queries, top_k=5))
