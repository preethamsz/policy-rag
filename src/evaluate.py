import json
from search import build_chunks, search
from semantic_search import model, semantic_search
from hybrid_search import hybrid_search, hybrid_bm25_search
from bm25_search import build_index, bm25_search

def clean(text):
    return " ".join(text.lower().split())

def find_rank(evidence, results):
    for rank, (score, chunk) in enumerate(results, start=1):
        if clean(evidence) in clean(chunk["text"]):
            return rank
    return None

if __name__ == "__main__":
    with open("eval/questions.json", encoding="utf-8") as file:
        questions = [q for q in json.load(file) if q["evidence"]]

    chunks = build_chunks()
    vectors = model.encode([chunk["text"] for chunk in chunks])
    index = build_index(chunks)

    methods = {
        "keyword": lambda q: search(q, chunks, 5),
        "bm25": lambda q: bm25_search(q, chunks, index, 5),
        "semantic": lambda q: semantic_search(q, chunks, vectors, 5),
        "hybrid": lambda q: hybrid_search(q, chunks, vectors, 5),
        "hybrid_bm25": lambda q: hybrid_bm25_search(q, chunks, vectors, index, 5),
    }
    hits = {name: 0 for name in methods}

    for q in questions:
        ranks = {name: find_rank(q["evidence"], run(q["question"]))
                 for name, run in methods.items()}
        print(q["question"], ranks)
        for name, rank in ranks.items():
            if rank:
                hits[name] += 1

    for name, count in hits.items():
        print(f"{name}: found in top 5 for {count} of {len(questions)}")