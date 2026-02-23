import os
import pickle
from collections import OrderedDict
from typing import List

import numpy as np
import re
import difflib
from nltk.stem import SnowballStemmer
from .utils import lemmatize
import html as _html
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import linear_kernel
from .utils import get_synonyms
import shelve
from sklearn.cluster import KMeans

DATA_DIR = os.path.join(os.path.dirname(__file__), os.pardir, "data")
INDEX_PATH = os.path.join(DATA_DIR, "index.pkl")
_CACHE_PATH = os.path.join(DATA_DIR, "search_cache.db")

# small in-memory LRU cache for search results
_SEARCH_CACHE = OrderedDict()
_CACHE_MAX = 256

def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def _add_cache(key, value):
    if key in _SEARCH_CACHE:
        _SEARCH_CACHE.move_to_end(key)
    _SEARCH_CACHE[key] = value
    if len(_SEARCH_CACHE) > _CACHE_MAX:
        _SEARCH_CACHE.popitem(last=False)
    # persist cache entry to disk-backed shelve for warm start
    try:
        ensure_data_dir()
        with shelve.open(_CACHE_PATH) as db:
            db[str(key)] = value
    except Exception:
        pass


def _get_cache(key):
    val = _SEARCH_CACHE.get(key)
    if val is not None:
        _SEARCH_CACHE.move_to_end(key)
        return val
    # try disk-backed cache
    try:
        ensure_data_dir()
        with shelve.open(_CACHE_PATH) as db:
            v = db.get(str(key))
            if v is not None:
                # warm in-memory cache
                _SEARCH_CACHE[key] = v
                if len(_SEARCH_CACHE) > _CACHE_MAX:
                    _SEARCH_CACHE.popitem(last=False)
                return v
    except Exception:
        pass
    return None


def build_index(docs: dict):
    """docs: dict url->text
    Saves a dict with keys for both TF-IDF and BM25 search.
    """
    ensure_data_dir()
    urls = list(docs.keys())
    texts = [docs[u] for u in urls]

    # TF-IDF parts (keeps existing behavior)
    tfidf_vectorizer = TfidfVectorizer(max_df=0.85, min_df=1, stop_words='english')
    tfidf_matrix = tfidf_vectorizer.fit_transform(texts)

    # Count matrix for BM25
    count_vectorizer = CountVectorizer(stop_words='english')
    tf_matrix = count_vectorizer.fit_transform(texts)  # shape (n_docs, n_terms)
    tf_matrix = csr_matrix(tf_matrix)
    doc_lens = np.asarray(tf_matrix.sum(axis=1)).ravel()
    avgdl = float(doc_lens.mean()) if len(doc_lens) > 0 else 0.0

    # document frequency (number of docs containing term)
    df = np.asarray((tf_matrix > 0).sum(axis=0)).ravel()
    N = len(texts)
    # BM25 idf per term (using Robertson-Sparck Jones idf)
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1.0)

    payload = {
        "urls": urls,
        "docs": texts,
        "tfidf_vectorizer": tfidf_vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "count_vectorizer": count_vectorizer,
        "tf_matrix": tf_matrix,
        "doc_lens": doc_lens,
        "avgdl": avgdl,
        "idf": idf,
    }
    # build simple n-gram counts for suggestions / autocomplete
    from collections import Counter, defaultdict
    from nltk.stem import SnowballStemmer
    from .utils import get_synonyms, lemmatize
    token_re = re.compile(r"\w+", re.UNICODE)
    unigram = Counter()
    bigram = defaultdict(Counter)
    trigram = defaultdict(Counter)
    stemmer = SnowballStemmer('english')
    stem_unigram = Counter()
    lemma_unigram = Counter()
    for text in texts:
        toks = token_re.findall(text.lower())
        for i, t in enumerate(toks):
            unigram[t] += 1
            stem_unigram[stemmer.stem(t)] += 1
            lemma_unigram[lemmatize(t)] += 1
            if i >= 1:
                bigram[toks[i-1]][t] += 1
            if i >= 2:
                trigram[(toks[i-2], toks[i-1])][t] += 1

    # phrase map: prefix (joined tokens) -> counter of full phrases observed
    from collections import Counter as _Counter
    phrase_map = defaultdict(_Counter)
    max_phrase_len = 4
    for text in texts:
        toks = token_re.findall(text.lower())
        n = len(toks)
        for i in range(n):
            for L in range(2, max_phrase_len + 1):
                if i + L > n:
                    break
                phrase = toks[i:i+L]
                phrase_str = " ".join(phrase)
                # register this phrase under all its prefixes (at least one token)
                for p_len in range(1, L):
                    prefix = tuple(phrase[:p_len])
                    key = "|".join(prefix)
                    phrase_map[key][phrase_str] += 1

    payload.update({
        "unigram": dict(unigram),
        "stem_unigram": dict(stem_unigram),
        "lemma_unigram": dict(lemma_unigram),
        "bigram": {k: dict(v) for k, v in bigram.items()},
        "trigram": {"|".join(k): dict(v) for k, v in trigram.items()},
        "phrase_map": {k: dict(v) for k, v in phrase_map.items()},
    })
    # build a small synonym map for fast lookup (uses utils.get_synonyms)
    synonym_map = {}
    for token in list(unigram.keys()):
        try:
            syns = get_synonyms(token)
            if syns:
                synonym_map[token] = syns
        except Exception:
            continue
    payload.update({"synonym_map": synonym_map})
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(payload, f)
    return payload


def suggest_prefix(prefix: str, top_k: int = 10):
    idx = load_index()
    if not idx:
        return []
    prefix = (prefix or "").lower()
    if not prefix:
        # return top unigrams
        top = sorted(idx.get("unigram", {}).items(), key=lambda x: -x[1])[:top_k]
        return [t for t, _ in top]
    # If the prefix contains spaces, prefer phrase completions
    token_re = re.compile(r"\w+", re.UNICODE)
    toks = token_re.findall(prefix)
    candidates = {}

    # Determine if last token is partial (incomplete)
    partial = ''
    complete_prefix_tokens = toks
    if toks:
        # if the real prefix does not end with a space, treat last token as partial
        if not prefix.endswith(' '):
            partial = toks[-1]
            complete_prefix_tokens = toks[:-1]

    phrase_map = idx.get("phrase_map", {})
    # phrase completions: find phrases that start with the complete prefix and whose next token matches partial
    if len(complete_prefix_tokens) >= 0:
        key = "|".join(complete_prefix_tokens) if complete_prefix_tokens else ''
        # scan phrase_map keys that match the key (empty key means any)
        for p_key, phrases in phrase_map.items():
            if key == '' or p_key == key:
                for phrase, c in phrases.items():
                    # if there's a partial token, ensure the phrase's next token starts with it
                    phrase_toks = phrase.split()
                    prefix_len = len(complete_prefix_tokens)
                    if prefix_len >= len(phrase_toks):
                        continue
                    next_token = phrase_toks[prefix_len]
                    if partial and not next_token.startswith(partial):
                        continue
                    candidates[phrase] = candidates.get(phrase, 0) + (c * 3.0)

    # unigram completions (single-token or last-token partial)
    unigrams = idx.get("unigram", {})
    if not complete_prefix_tokens:
        # completing the first token (or entire input)
        for w, c in unigrams.items():
            if partial:
                if w.startswith(partial):
                    score = c * (1.0 + 0.1 * len(partial) / max(1, len(w)))
                    candidates[w] = candidates.get(w, 0) + score
            else:
                # no partial; suggest most common unigrams
                candidates[w] = candidates.get(w, 0) + c
    else:
        # if we have a complete prefix (one or more full tokens) but no phrase matched, include bigram followers for last token
        last = complete_prefix_tokens[-1] if complete_prefix_tokens else ''
        big = idx.get("bigram", {})
        if last in big:
            for w, c in big[last].items():
                if partial and not w.startswith(partial):
                    continue
                candidates[w] = candidates.get(w, 0) + (c * 1.0)

    # boost candidates using TF-IDF context similarity
    for cand in list(candidates.keys()):
        tfidf_boost = _tfidf_candidate_score(idx, prefix, cand)
        candidates[cand] = candidates[cand] + (tfidf_boost * 50.0)

    # normalize scores and deduplicate candidates
    # aggregate again into final dict to ensure uniqueness
    final_scores = {}
    for w, s in candidates.items():
        # length penalty to prefer concise completions
        lp = 1.0 + 0.01 * max(0, len(w.split()) - 1)
        final_scores[w] = final_scores.get(w, 0) + (s / lp)

    # normalize by max to keep scores comparable
    max_score = max(final_scores.values()) if final_scores else 1.0
    for w in list(final_scores.keys()):
        final_scores[w] = final_scores[w] / max_score

    ranked = sorted(final_scores.items(), key=lambda x: (-x[1], x[0]))
    results = [w for w, _ in ranked[:top_k]]
    # include synonym expansions for top candidates
    all_syns = {}
    for cand in list(candidates.keys()):
        for syn in get_synonyms(cand.split()[0]):
            # only consider single-token synonyms to expand candidates
            if ' ' not in cand and syn:
                all_syns.setdefault(syn, 0)
                all_syns[syn] += candidates[cand] * 0.5
    for syn, score in all_syns.items():
        candidates[syn] = candidates.get(syn, 0) + score

    # boost candidates using TF-IDF context similarity
    for cand in list(candidates.keys()):
        tfidf_boost = _tfidf_candidate_score(idx, prefix, cand)
        candidates[cand] = candidates[cand] + (tfidf_boost * 50.0)

    # if no results, try stem-based fallback
    if not results:
        token_re = re.compile(r"\w+", re.UNICODE)
        toks = token_re.findall(prefix)
        if toks:
            last = toks[-1]
            corr = spell_correct(last, top_k=top_k)
            if corr:
                return corr
    # additional fallback: try lemma/stem unigram matches
    if not results:
        token_re = re.compile(r"\w+", re.UNICODE)
        toks = token_re.findall(prefix)
        if toks:
            last = toks[-1]
            stemmer = SnowballStemmer('english')
            stem_last = stemmer.stem(last)
            lemma_last = lemmatize(last)
            stem_uni = idx.get("stem_unigram", {})
            lemma_uni = idx.get("lemma_unigram", {})
            out = []
            # prefer lemma matches
            for w in lemma_uni:
                if w.startswith(lemma_last):
                    out.append(w)
                    if len(out) >= top_k:
                        break
            if len(out) < top_k:
                for w in stem_uni:
                    if w.startswith(stem_last):
                        out.append(w)
                        if len(out) >= top_k:
                            break
            if out:
                return out[:top_k]
    return results


def spell_correct(token: str, top_k: int = 5):
    """Return close unigram matches for `token` using difflib.`"""
    idx = load_index()
    if not idx:
        return []
    token = (token or "").lower()
    unigrams = list(idx.get("unigram", {}).keys())
    if not unigrams:
        return []
    # first try difflib close matches
    matches = difflib.get_close_matches(token, unigrams, n=top_k, cutoff=0.7)
    if matches:
        return matches

    # fallback: consider stem/lemma exact matches
    stemmer = SnowballStemmer('english')
    token_stem = stemmer.stem(token)
    token_lemma = lemmatize(token)
    # collect candidates matching stem or lemma
    candidates = []
    for w in unigrams:
        if stemmer.stem(w) == token_stem or lemmatize(w) == token_lemma:
            candidates.append(w)
            if len(candidates) >= top_k:
                break
    if candidates:
        return candidates[:top_k]

    # final fallback: compute simple Levenshtein distance and return closest
    def _lev(a: str, b: str) -> int:
        # iterative DP
        la, lb = len(a), len(b)
        if la == 0:
            return lb
        if lb == 0:
            return la
        prev = list(range(lb + 1))
        for i, ca in enumerate(a, 1):
            cur = [i] + [0] * lb
            for j, cb in enumerate(b, 1):
                add = prev[j] + 1
                delete = cur[j-1] + 1
                replace = prev[j-1] + (0 if ca == cb else 1)
                cur[j] = min(add, delete, replace)
            prev = cur
        return prev[lb]

    scored = []
    for w in unigrams:
        d = _lev(token, w)
        scored.append((d, w))
    scored.sort()
    return [w for _, w in scored[:top_k]]


def predict_next(context: str, top_k: int = 10):
    idx = load_index()
    if not idx:
        return []
    token_re = re.compile(r"\w+", re.UNICODE)
    toks = token_re.findall((context or "").lower())
    if not toks:
        return []
    # use backoff smoothing: combine trigram, bigram, unigram with weights
    uni = idx.get("unigram", {})
    big = idx.get("bigram", {})
    tri = idx.get("trigram", {})

    scores = {}
    uni_total = sum(uni.values()) if uni else 1
    # trigram
    if len(toks) >= 2:
        key = f"{toks[-2]}|{toks[-1]}"
        tri_dict = tri.get(key, {})
        tri_total = sum(tri_dict.values()) if tri_dict else 0
        for w, c in tri_dict.items():
            scores[w] = scores.get(w, 0) + 0.8 * (c / tri_total if tri_total else 0)
    # bigram
    last = toks[-1]
    big_dict = big.get(last, {})
    big_total = sum(big_dict.values()) if big_dict else 0
    for w, c in big_dict.items():
        scores[w] = scores.get(w, 0) + 0.15 * (c / big_total if big_total else 0)
    # unigram fallback
    for w, c in list(uni.items())[:5000]:
        scores[w] = scores.get(w, 0) + 0.05 * (c / uni_total)

    if not scores:
        return []
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return [w for w, _ in ranked]


def load_index():
    if not os.path.exists(INDEX_PATH):
        return None
    with open(INDEX_PATH, "rb") as f:
        return pickle.load(f)


def cluster_results(idx: dict, doc_indices, n_clusters: int = 3):
    """Cluster a set of document indices using TF-IDF vectors and return
    mapping {label: [doc_idx,...]}.
    """
    if not idx or not doc_indices:
        return {}
    try:
        mat = idx.get("tfidf_matrix")
        if mat is None:
            return {}
        # select rows for given doc indices
        sub = mat[doc_indices]
        k = min(n_clusters, len(doc_indices))
        if k <= 0:
            return {}
        km = KMeans(n_clusters=k, random_state=42)
        labels = km.fit_predict(sub)
        out = {}
        for doc_i, lab in zip(doc_indices, labels):
            out.setdefault(int(lab), []).append(int(doc_i))
        return out
    except Exception:
        return {}


def cluster_labels(idx: dict, clusters: dict, top_n: int = 3):
    """Given `clusters` mapping label->list(doc_idx), return label->top terms.

    Uses TF-IDF feature names and centroid averaging to pick representative tokens.
    """
    if not idx or not clusters:
        return {}
    try:
        vec = idx.get("tfidf_vectorizer")
        mat = idx.get("tfidf_matrix")
        if vec is None or mat is None:
            return {}
        features = vec.get_feature_names_out()
        labels = {}
        for lab, docs in clusters.items():
            if not docs:
                labels[int(lab)] = []
                continue
            sub = mat[docs]
            # mean centroid
            centroid = sub.mean(axis=0)
            # centroid may be numpy.matrix or csr; convert to array
            try:
                arr = np.asarray(centroid).ravel()
            except Exception:
                arr = np.array(centroid).ravel()
            if arr.sum() == 0:
                labels[int(lab)] = []
                continue
            top_idx = arr.argsort()[::-1][:top_n]
            top_terms = [features[int(i)] for i in top_idx if int(i) < len(features)]
            labels[int(lab)] = top_terms
        return labels
    except Exception:
        return {}


def _bm25_scores(idx: dict, query: str, k1=1.5, b=0.75):
    # tokenize query using the same analyzer as count_vectorizer
    cv = idx["count_vectorizer"]
    q_vec = cv.transform([query])  # shape (1, n_terms)
    q_indices = q_vec.nonzero()[1]
    if q_indices.size == 0:
        return np.zeros(len(idx["docs"]))

    tf = idx["tf_matrix"]  # csr_matrix
    doc_lens = idx["doc_lens"]
    avgdl = idx["avgdl"]
    idf = idx["idf"]

    scores = np.zeros(len(doc_lens), dtype=float)
    for term_idx in q_indices:
        # term frequency for all docs for this term
        col = tf[:, term_idx].toarray().ravel()
        numerator = col * (k1 + 1)
        denom = col + k1 * (1 - b + b * doc_lens / avgdl)
        denom = np.where(denom == 0, 1e-9, denom)
        term_score = idf[term_idx] * (numerator / denom)
        scores += term_score
    return scores


def tune_bm25(queries: list, k1_values=None, b_values=None, top_k=5):
    """Grid-search simple BM25 k1/b values using an intrinsic heuristic.

    This uses a lightweight heuristic: for each query, the score for a parameter
    setting is the fraction of top_k results that contain all query tokens.
    Returns best (k1, b) tuple.
    """
    idx = load_index()
    if not idx:
        return (1.5, 0.75)
    if k1_values is None:
        k1_values = [0.8, 1.0, 1.2, 1.5, 2.0]
    if b_values is None:
        b_values = [0.25, 0.5, 0.75, 0.9]

    token_re = re.compile(r"\w+", re.UNICODE)
    best_score = -1.0
    best_params = (1.5, 0.75)
    docs = idx.get("docs", [])
    for k1 in k1_values:
        for b in b_values:
            total = 0.0
            count = 0
            for q in queries:
                sims = _bm25_scores(idx, q, k1=k1, b=b)
                top_idx = sims.argsort()[::-1][:top_k]
                toks = token_re.findall((q or "").lower())
                if not toks:
                    continue
                # measure fraction of top_k docs containing all tokens
                hits = 0
                for di in top_idx:
                    doc = docs[di].lower()
                    if all(t in doc for t in toks):
                        hits += 1
                total += (hits / max(1, len(top_idx)))
                count += 1
            score = (total / count) if count else 0.0
            if score > best_score:
                best_score = score
                best_params = (k1, b)
    # optionally store tuned params in index file
    try:
        idx["bm25_k1"] = best_params[0]
        idx["bm25_b"] = best_params[1]
        with open(INDEX_PATH, "wb") as f:
            pickle.dump(idx, f)
    except Exception:
        pass
    return best_params


def _tfidf_candidate_score(idx: dict, context: str, candidate: str) -> float:
    """Compute a TF-IDF-based relevance score for candidate given context.

    Returns the maximum cosine similarity between the (context + candidate) vector
    and any document in the index. Uses TF-IDF matrix available in index.
    """
    try:
        vec = idx["tfidf_vectorizer"].transform([f"{context} {candidate}".strip()])
        sims = linear_kernel(vec, idx["tfidf_matrix"]).flatten()
        return float(sims.max()) if sims.size > 0 else 0.0
    except Exception:
        return 0.0


def _expand_query_context(idx: dict, query: str) -> str:
    """Return an expanded query string including lemmas, stems and synonyms."""
    token_re = re.compile(r"\w+", re.UNICODE)
    toks = token_re.findall((query or "").lower())
    if not toks:
        return query
    stemmer = SnowballStemmer('english')
    parts = list(toks)
    # add lemmas and stems
    for t in toks:
        try:
            parts.append(lemmatize(t))
        except Exception:
            pass
        try:
            parts.append(stemmer.stem(t))
        except Exception:
            pass
        # synonyms for single tokens (prefer precomputed map in idx)
        try:
            syns = []
            if idx and isinstance(idx, dict):
                syns = idx.get("synonym_map", {}).get(t, [])
            if not syns:
                syns = get_synonyms(t)
            for s in syns:
                parts.append(s)
        except Exception:
            pass
    # include last bigram as phrase if present
    if len(toks) >= 2:
        parts.append(" ".join(toks[-2:]))
    return " ".join(parts)


def _make_snippet(text: str, query: str, window: int = 160):
    """Return an HTML-escaped snippet with <mark> highlights for query terms."""
    if not text:
        return ""
    # pick the best sentence containing query terms, fallback to windowed excerpt
    token_re = re.compile(r"\w+", re.UNICODE)
    q_terms = [t.lower() for t in token_re.findall((query or "").lower()) if t.strip()]
    if q_terms:
        # split into sentences
        sents = re.split(r'(?<=[.!?])\s+', text)
        best_sent = None
        best_score = -1
        for s in sents:
            s_low = s.lower()
            score = sum(s_low.count(t) for t in q_terms)
            # penalize extremely long sentences to prefer concise snippets
            if score > 0:
                score = score - (len(s) / 1000.0)
            if score > best_score:
                best_score = score
                best_sent = s
        if best_sent and best_score > 0:
            snippet = best_sent.strip()
            esc = _html.escape(snippet)
            # highlight query terms
            def _repl(match):
                return f"<mark>{match.group(0)}</mark>"
            esc_pattern = re.compile(r"(" + r"|".join([re.escape(t) for t in q_terms]) + r")", re.IGNORECASE)
            highlighted = esc_pattern.sub(_repl, esc)
            # add ellipses if not whole document
            prefix = "..." if not text.strip().startswith(snippet) else ""
            suffix = "..." if not text.strip().endswith(snippet) else ""
            return prefix + highlighted + suffix

    # fallback: original windowed approach
    terms = [re.escape(t) for t in query.split() if t.strip()]
    if not terms:
        s = text[:window]
        return _html.escape(s)

    pattern = re.compile(r"(" + r"|".join(terms) + r")", re.IGNORECASE)
    m = pattern.search(text)
    if not m:
        s = text[:window]
        return _html.escape(s)

    start = max(0, m.start() - window // 2)
    end = min(len(text), start + window)
    snippet = text[start:end]
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    esc = _html.escape(snippet)
    def _repl(match):
        return f"<mark>{match.group(0)}</mark>"
    esc_pattern = re.compile(r"(" + r"|".join([re.escape(t) for t in terms]) + r")", re.IGNORECASE)
    highlighted = esc_pattern.sub(_repl, esc)
    return prefix + highlighted + suffix


def search(query: str, top_k=10, method: str = 'bm25', page: int = 1, per_page: int = 10) -> List[dict]:
    """Search the index.

    method: 'bm25' or 'tfidf'
    pagination via page/per_page when provided
    """
    # simple cache key
    key = (query, top_k, method, page, per_page)
    cached = _get_cache(key)
    if cached is not None:
        return cached

    idx = load_index()
    if not idx:
        return []

    if method == 'tfidf':
        # base sims from original query
        vec = idx["tfidf_vectorizer"].transform([query])
        sims_orig = linear_kernel(vec, idx["tfidf_matrix"]).flatten()
        # expanded context sims (lemmas/stems/synonyms/phrases)
        try:
            expanded = _expand_query_context(idx, query)
            vec2 = idx["tfidf_vectorizer"].transform([expanded])
            sims_exp = linear_kernel(vec2, idx["tfidf_matrix"]).flatten()
        except Exception:
            sims_exp = np.zeros_like(sims_orig)
        # combine: prefer exact query but incorporate context-expanded signal
        sims = 0.75 * sims_orig + 0.25 * sims_exp
    else:
        # use tuned parameters from index if present
        k1 = idx.get("bm25_k1", 1.5)
        b = idx.get("bm25_b", 0.75)
        sims = _bm25_scores(idx, query, k1=k1, b=b)

    top_idx = sims.argsort()[::-1]

    # apply top_k then pagination
    if per_page <= 0:
        per_page = 10
    if page <= 0:
        page = 1

    start = (page - 1) * per_page
    end = start + per_page

    selected = top_idx[start:end]
    results = []

    for i in selected[:top_k]:
        doc_text = idx["docs"][i]
        snippet_html = _make_snippet(doc_text, query)
        snippet_plain = re.sub(r"<.*?>", "", snippet_html)  # fallback plain text
        results.append({
            "url": idx["urls"][i],
            "score": float(sims[i]),
            "snippet": snippet_plain,
            "snippet_html": snippet_html,
        })

    _add_cache(key, results)
    return results
