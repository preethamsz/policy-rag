import csv
import json
import time
from answer import answer
from chunk import chunk_by_section
from evaluate import find_rank
from rewrite import multi_search
from search import build_chunks
from semantic_search import model

OUTPUT = "eval/answers_holdout.csv"

with open("eval/holdout.json", encoding="utf-8") as file:
    questions = json.load(file)

chunks = build_chunks(chunk_by_section)
vectors = model.encode([chunk["text"] for chunk in chunks])

with open(OUTPUT, "w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["question", "answer", "evidence", "rank", "grade", "reason"])
    for number, q in enumerate(questions, start=1):
        results = multi_search(q["question"], chunks, vectors)
        if q["evidence"]:
            evidence = " OR ".join(q["evidence"])
            rank = find_rank(q["evidence"], results) or "missed"
        else:
            evidence = "NOT COVERED: should say I don't know"
            rank = "-"
        reply = answer(q["question"], results)
        writer.writerow([q["question"], reply, evidence, rank, "", ""])
        print(number, "of", len(questions), "|", q["question"])
        time.sleep(10)

print("Saved to", OUTPUT)