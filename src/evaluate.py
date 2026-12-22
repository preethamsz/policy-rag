import json
from search import build_chunks, search
from semantic_search import model, semantic_search
from hybrid_search import hybrid_search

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
    hits = {"keyword": 0, "semantic": 0, "hybrid": 0}

    for q in questions:
        if not any(clean(q["evidence"]) in clean(c["text"]) for c in chunks):
            print("WARNING: evidence not in any chunk:", q["question"])
        ranks = {
            "keyword": find_rank(q["evidence"], search(q["question"], chunks, 5)),
            "semantic": find_rank(q["evidence"], semantic_search(q["question"], chunks, vectors, 5)),
            "hybrid": find_rank(q["evidence"], hybrid_search(q["question"], chunks, vectors, 5)),
        }
        print(q["question"], ranks)
        for name, rank in ranks.items():
            if rank:
                hits[name] += 1

    for name, count in hits.items():
        print(f"{name}: found in top 5 for {count} of {len(questions)}")