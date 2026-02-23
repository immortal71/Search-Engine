from src.indexer import search

print('BM25:')
print(search('search', top_k=5, method='bm25', page=1, per_page=5))
print('\nTFIDF:')
print(search('search', top_k=5, method='tfidf', page=1, per_page=5))
