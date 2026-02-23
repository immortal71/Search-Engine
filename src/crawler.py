import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time

def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for script in soup(["script", "style"]):
        script.decompose()
    text = soup.get_text(separator=" ")
    return " ".join(text.split())

def crawl(seed_urls, max_pages=20, delay=0.5):
    """Simple breadth-first crawl starting from seed_urls.
    Returns dict url -> text
    """
    visited = set()
    to_visit = list(seed_urls)
    docs = {}

    while to_visit and len(visited) < max_pages:
        url = to_visit.pop(0)
        if url in visited:
            continue
        try:
            resp = requests.get(url, timeout=8, headers={"User-Agent": "mini-search-bot/0.1"})
            if resp.status_code != 200:
                visited.add(url)
                continue
            text = extract_text(resp.text)
            docs[url] = text
            visited.add(url)

            # find same-domain links
            base = "{}://{}".format(urlparse(url).scheme, urlparse(url).netloc)
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                joined = urljoin(base, href)
                if joined not in visited and joined.startswith(base):
                    to_visit.append(joined)

            time.sleep(delay)
        except Exception:
            visited.add(url)
            continue

    return docs
