from search import search
from semantic_search import semantic_search

def hybrid_search(question, chunks, vectors, top_k=5, candidates=20, k=60):
    keyword = [r for r in search(question, chunks, candidates) if r[0] > 0]
    semantic = semantic_search(question, chunks, vectors, candidates)

    points = {}
    found = {}
    for results in (keyword, semantic):
        for rank, (score, chunk) in enumerate(results, start=1):
            key = id(chunk)
            found[key] = chunk
            points[key] = points.get(key, 0) + 1 / (k + rank)

    ranked = sorted(points, key=points.get, reverse=True)
    return [(points[key], found[key]) for key in ranked[:top_k]]