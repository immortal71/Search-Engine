import os
import sys
import json
from pprint import pprint

# ensure project root is on sys.path for imports
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

print('SMOKE CHECK START')

# index checks
from src.indexer import load_index, suggest_prefix, spell_correct, predict_next, tune_bm25, cluster_results, cluster_labels
idx = load_index()
print('\nIndex present:', bool(idx))
if idx:
    print('Index keys:', sorted(list(idx.keys())))
    print('Synonym map size:', len(idx.get('synonym_map', {})))

# suggestion
try:
    print('\nSuggest prefix("web se") =>')
    print(suggest_prefix('web se', top_k=5))
except Exception as e:
    print('Suggest failed:', e)

# spell correct
try:
    print('\nSpell correct("seach") =>')
    print(spell_correct('seach', top_k=5))
except Exception as e:
    print('Spell correct failed:', e)

# predict next
try:
    print('\nPredict next for "web search" =>')
    print(predict_next('web search', top_k=5))
except Exception as e:
    print('Predict next failed:', e)

# BM25 tuning
try:
    print('\nTune BM25 on sample queries =>')
    params = tune_bm25(['search', 'web search', 'search engine'], top_k=3)
    print('Tuned params:', params)
except Exception as e:
    print('Tune BM25 failed:', e)

# clustering
try:
    print('\nClustering top docs for "search" =>')
    if idx:
        # compute sims using tfidf
        from sklearn.metrics.pairwise import linear_kernel
        vec = idx['tfidf_vectorizer'].transform(['search'])
        sims = linear_kernel(vec, idx['tfidf_matrix']).flatten()
        top_idx = sims.argsort()[::-1][:6]
        clusters = cluster_results(idx, list(map(int, top_idx)), n_clusters=3)
        labels = cluster_labels(idx, clusters, top_n=3)
        print('Clusters:', clusters)
        print('Labels:', labels)
    else:
        print('Index missing; skipping clustering')
except Exception as e:
    print('Clustering failed:', e)

# benchmark
try:
    print('\nRun ranking benchmark =>')
    from tools.ranking_benchmark import run_benchmark
    metrics = run_benchmark(['search','web search','python tutorial'], top_k=5)
    print('Benchmark metrics:', metrics)
except Exception as e:
    print('Benchmark failed:', e)

# API meta via TestClient
try:
    print('\nAPI /search?meta=true check =>')
    from fastapi.testclient import TestClient
    from src.api import app
    client = TestClient(app)
    r = client.get('/search', params={'q': 'search', 'k': 5, 'meta': True})
    print('status_code:', r.status_code)
    if r.status_code == 200:
        data = r.json()
        print('meta keys:', list(data.keys()))
    else:
        print('API returned status', r.status_code)
except Exception as e:
    print('API meta check failed:', e)

# persistent cache file
try:
    cache_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'search_cache.db')
    cache_path = os.path.normpath(cache_path)
    print('\nCache file exists:', os.path.exists(cache_path))
except Exception as e:
    print('Cache check failed:', e)

print('\nSMOKE CHECK END')
