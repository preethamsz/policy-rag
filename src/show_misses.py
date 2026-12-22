import json
from search import build_chunks
from semantic_search import model, semantic_search
from evaluate import find_rank, clean

with open("eval/questions.json", encoding="utf-8") as file:
    questions = [q for q in json.load(file) if q["evidence"]]

chunks = build_chunks()
vectors = model.encode([chunk["text"] for chunk in chunks])
print("Total chunks:", len(chunks))

for q in questions:
    results = semantic_search(q["question"], chunks, vectors, len(chunks))
    rank = find_rank(q["evidence"], results)
    if rank is None or rank <= 5:
        continue
    text = results[rank - 1][1]["text"]
    position = clean(text).find(clean(q["evidence"]))
    words_before = len(clean(text)[:position].split())
    print("\n" + "=" * 60)
    print("QUESTION:", q["question"])
    print("Right chunk ranked:", rank)
    print("Words before the answer:", words_before)
    print(text)