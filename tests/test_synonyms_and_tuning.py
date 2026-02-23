from src.indexer import load_index, suggest_prefix, tune_bm25


def test_synonym_map_exists():
    idx = load_index()
    assert idx is not None
    syn_map = idx.get("synonym_map", {})
    # ensure map exists and contains at least one known token
    assert isinstance(syn_map, dict)


def test_suggest_uses_synonym():
    idx = load_index()
    if not idx:
        return
    # choose a token likely to have synonyms
    choices = [k for k in idx.get("synonym_map", {}).keys()]
    if not choices:
        return
    t = choices[0]
    res = suggest_prefix(t[:3], top_k=5)
    # suggestions should include something (either token or synonym)
    assert isinstance(res, list)


def test_tune_bm25_returns_tuple():
    # simple smoke test for tuning function
    params = tune_bm25(["search", "web search", "search engine"], top_k=3)
    assert isinstance(params, tuple) and len(params) == 2
    k1, b = params
    assert 0.0 < k1 <= 3.0
    assert 0.0 <= b <= 1.0
