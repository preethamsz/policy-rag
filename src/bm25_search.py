import re
from rank_bm25 import BM25Okapi

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def build_index(chunks):
    return BM25Okapi([tokenize(chunk["text"]) for chunk in chunks])

def bm25_search(question, chunks, index, top_k=5):
    scores = index.get_scores(tokenize(question))
    ranked = sorted(zip(scores, chunks), key=lambda item: item[0], reverse=True)
    return ranked[:top_k]