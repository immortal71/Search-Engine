import requests


def test_phrase_suggest_endpoint():
    r = requests.get('http://127.0.0.1:8000/suggest', params={'q': 'web se', 'mode': 'phrase', 'k': 6})
    assert r.status_code == 200
    data = r.json()
    assert isinstance(data, list)
    # expect at least one phrase completion like 'web search'
    assert any('web search' in item for item in data)
