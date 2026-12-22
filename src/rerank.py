from sentence_transformers import CrossEncoder
from hybrid_search import hybrid_search

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2")

def rerank_search(question, chunks, vectors, top_k=5, candidates=20):
    results = hybrid_search(question, chunks, vectors, top_k=candidates)
    found = [chunk for score, chunk in results]
    scores = reranker.predict([(question, chunk["text"]) for chunk in found])
    ranked = sorted(zip(scores, found), key=lambda item: item[0], reverse=True)
    return ranked[:top_k]