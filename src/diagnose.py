from chunk import chunk_by_section
from evaluate import find_rank
from rerank import rerank_search
from search import build_chunks
from semantic_search import model

FACTS = [
    ("Why was 12 days chosen for public holidays?", "Contractors of GitLab GSI"),
    ("How long do I have to submit a claim?", "by the end of the fiscal quarter"),
    ("What if I need to buy something very expensive?", "Expense claims for a single item up to $5,000"),
    ("What happens if I'm ill and can't work?", "25 paid sick days"),
    ("Who should run a call when people are in different countries?", "nominate volunteers to host"),
]

chunks = build_chunks(chunk_by_section)
vectors = model.encode([chunk["text"] for chunk in chunks])

for question, fact in FACTS:
    results = rerank_search(question, chunks, vectors, top_k=20)
    rank = find_rank([fact], results)
    if rank is None:
        verdict = "SEARCH problem: not in the 20 candidates"
    elif rank > 5:
        verdict = f"SEARCH problem: ranked {rank}, but only 5 are sent"
    else:
        verdict = f"LLM problem: it was sent at rank {rank}, but not used"
    print("\n" + question)
    print("  missing fact:", fact)
    print(" ", verdict)