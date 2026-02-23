from .crawler import crawl
from .indexer import build_index

DEFAULT_SEEDS = [
    "https://en.wikipedia.org/wiki/Web_search_engine",
    "https://en.wikipedia.org/wiki/Information_retrieval",
]

def main():
    print("Starting crawl...")
    docs = crawl(DEFAULT_SEEDS, max_pages=10)
    print(f"Crawled {len(docs)} pages. Building index...")
    build_index(docs)
    print("Index built and saved to data/index.pkl")

if __name__ == '__main__':
    main()
