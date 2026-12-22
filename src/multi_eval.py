import json
from chunk import chunk_by_section
from evaluate import find_rank
from rerank import rerank_search
from rewrite import multi_search, rewrite
from search import build_chunks
from semantic_search import model

FACTS = [
    ("How long do I have to submit a claim?", "by the end of the fiscal quarter"),
    ("What if I need to buy something very expensive?", "Expense claims for a single item up to $5,000"),
    ("What happens if I'm ill and can't work?", "25 paid sick days"),
    ("Who should run a call when people are in different countries?", "nominate volunteers to host"),
]

def load(path):
    with open(path, encoding="utf-8") as file:
        return [(q["question"], q["evidence"]) for q in json.load(file) if q["evidence"]]

chunks = build_chunks(chunk_by_section)
vectors = model.encode([chunk["text"] for chunk in chunks])

tests = {
    "questions": load("eval/questions.json"),
    "holdout": load("eval/holdout.json"),
    "missing facts": [(question, [fact]) for question, fact in FACTS],
}

for name, items in tests.items():
    before = after = 0
    print("\n" + "=" * 60 + "\n" + name)
    for question, evidence in items:
        old = find_rank(evidence, rerank_search(question, chunks, vectors))
        new = find_rank(evidence, multi_search(question, chunks, vectors))
        before += old is not None
        after += new is not None
        if (old is None) != (new is None) or name == "missing facts":
            print(question, "| before:", old, "| after:", new)
            print("   rewrites:", rewrite(question))
    print(f"found in top 5: before {before}, after {after}, of {len(items)}")