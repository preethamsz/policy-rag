import json
from chunk import chunk_text, chunk_by_section
from search import build_chunks, search
from semantic_search import model, semantic_search
from hybrid_search import hybrid_search, hybrid_bm25_search
from bm25_search import build_index, bm25_search
from rerank import rerank_search

def clean(text):
    return " ".join(text.lower().split())

def find_rank(evidence, results):
    for rank, (score, chunk) in enumerate(results, start=1):
        if any(clean(phrase) in clean(chunk["text"]) for phrase in evidence):
            return rank
    return None

def evaluate(splitter, questions):
    chunks = build_chunks(splitter)
    vectors = model.encode([chunk["text"] for chunk in chunks])
    index = build_index(chunks)
    print("\n" + "=" * 60)
    print("Splitter:", splitter.__name__, "| chunks:", len(chunks))

    methods = {
        "keyword": lambda q: search(q, chunks, 5),
        "bm25": lambda q: bm25_search(q, chunks, index, 5),
        "semantic": lambda q: semantic_search(q, chunks, vectors, 5),
        "hybrid": lambda q: hybrid_search(q, chunks, vectors, 5),
        "hybrid_bm25": lambda q: hybrid_bm25_search(q, chunks, vectors, index, 5),
        "rerank": lambda q: rerank_search(q, chunks, vectors, 5),
    }
    all_ranks = {name: [] for name in methods}

    for q in questions:
        for phrase in q["evidence"]:
            if not any(clean(phrase) in clean(c["text"]) for c in chunks):
                print("WARNING: evidence not in any chunk:", phrase)
        ranks = {name: find_rank(q["evidence"], run(q["question"]))
                 for name, run in methods.items()}
        print(q["question"], ranks)
        for name, rank in ranks.items():
            all_ranks[name].append(rank)

    print()
    for name, ranks in all_ranks.items():
        found = sum(1 for rank in ranks if rank)
        mrr = sum(1 / rank for rank in ranks if rank) / len(ranks)
        print(f"{name}: found {found} of {len(ranks)} | MRR {mrr:.2f}")

if __name__ == "__main__":
    with open("eval/questions.json", encoding="utf-8") as file:
        questions = [q for q in json.load(file) if q["evidence"]]
    evaluate(chunk_text, questions)
    evaluate(chunk_by_section, questions)