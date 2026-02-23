import requests


def test_search_endpoint():
    r = requests.get('http://127.0.0.1:8000/search', params={'q': 'search', 'method': 'bm25', 'per_page': 3, 'page': 1})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    assert len(data) <= 3


def test_suggest_endpoint():
    r = requests.get('http://127.0.0.1:8000/suggest', params={'q': 'sea', 'mode': 'prefix', 'k': 5})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    assert any(isinstance(item, str) and item.startswith('sea') for item in data)
