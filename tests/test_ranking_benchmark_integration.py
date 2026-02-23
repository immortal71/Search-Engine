from tools.ranking_benchmark import run_benchmark


def test_run_benchmark_returns_metrics():
    metrics = run_benchmark(["search", "web search"], top_k=3)
    assert isinstance(metrics, dict)
    assert "bm25" in metrics and "tfidf" in metrics
    assert isinstance(metrics["bm25"], float)
    assert isinstance(metrics["tfidf"], float)
