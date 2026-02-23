from src.indexer import suggest_prefix, predict_next, load_index


def test_suggest_prefix_exists():
    idx = load_index()
    assert idx is not None
    res = suggest_prefix('sea', top_k=5)
    assert isinstance(res, list)
    assert any(r.startswith('sea') for r in res)


def test_predict_next_basic():
    res = predict_next('web search', top_k=5)
    assert isinstance(res, list)
    # expect common next words like 'engine' or 'engines' in suggestions
    assert any(w in ('engine', 'engines') for w in res)


def test_spell_correction():
    # common misspelling of 'search' -> 'seach'
    res = suggest_prefix('seach', top_k=5)
    assert isinstance(res, list)
    assert 'search' in res or any(r.startswith('search') for r in res)


def test_phrase_completion_and_uniqueness():
    # phrase completion for 'web se' should suggest phrases starting with 'web search'
    res = suggest_prefix('web se', top_k=10)
    assert isinstance(res, list)
    assert any(r.startswith('web search') for r in res)
    # ensure suggestions are unique
    assert len(res) == len(set(res))
