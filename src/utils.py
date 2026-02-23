def snippet(text: str, length: int = 200):
    return text[:length] + ("..." if len(text) > length else "")


# small synonym map (can be extended)
SYNONYMS = {
    "search": ["find", "lookup", "seek"],
    "engine": ["system", "service"],
    "web": ["internet"],
}


def get_synonyms(token: str):
    """Return synonyms for `token` using small map and WordNet if available."""
    token = (token or "").lower()
    results = set(SYNONYMS.get(token, []))
    try:
        import nltk
        from nltk.corpus import wordnet as wn
        # ensure wordnet is available
        try:
            wn.ensure_loaded()
        except Exception:
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)
        for syn in wn.synsets(token):
            for lemma in syn.lemmas():
                name = lemma.name().replace('_', ' ').lower()
                if name != token:
                    results.add(name)
    except Exception:
        # fallback to small map only
        pass
    return list(results)


def lemmatize(token: str):
    """Return WordNet lemma for token if available, otherwise return token."""
    token = (token or "").lower()
    try:
        import nltk
        from nltk.stem import WordNetLemmatizer
        try:
            le = WordNetLemmatizer()
            return le.lemmatize(token)
        except Exception:
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)
            le = WordNetLemmatizer()
            return le.lemmatize(token)
    except Exception:
        return token
