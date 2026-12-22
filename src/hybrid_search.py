from search import search
from semantic_search import semantic_search
from bm25_search import bm25_search

def fuse(result_lists, top_k=5, k=60):
    points = {}
    found = {}
    for results in result_lists:
        for rank, (score, chunk) in enumerate(results, start=1):
            key = id(chunk)
            found[key] = chunk
            points[key] = points.get(key, 0) + 1 / (k + rank)
    ranked = sorted(points, key=points.get, reverse=True)
    return [(points[key], found[key]) for key in ranked[:top_k]]

def hybrid_search(question, chunks, vectors, top_k=5, candidates=20):
    keyword = [r for r in search(question, chunks, candidates) if r[0] > 0]
    semantic = semantic_search(question, chunks, vectors, candidates)
    return fuse([keyword, semantic], top_k)

def hybrid_bm25_search(question, chunks, vectors, index, top_k=5, candidates=20):
    keyword = [r for r in bm25_search(question, chunks, index, candidates) if r[0] > 0]
    semantic = semantic_search(question, chunks, vectors, candidates)
    return fuse([keyword, semantic], top_k)