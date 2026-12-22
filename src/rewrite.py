import json
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from rerank import rerank_search

load_dotenv()
client = Groq()
CACHE = Path("eval/rewrites.json")
SAVE = True  # the API sets this to False so users' questions aren't stored

PROMPT = """Rewrite the employee's question in 3 different ways.
Use the formal words a company policy document would use.
Keep the same meaning and do not answer the question.
Write one rewrite per line, with no numbering."""

def rewrite(question):
    saved = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    if question not in saved:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role": "system", "content": PROMPT},
                      {"role": "user", "content": question}],
            temperature=0,
        )
        lines = response.choices[0].message.content.splitlines()
        saved[question] = [line.strip() for line in lines if line.strip()][:3]
        if SAVE:
            CACHE.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    return saved[question]

def multi_search(question, chunks, vectors, top_k=5):
    best = {}
    found = {}
    for version in [question] + rewrite(question):
        for score, chunk in rerank_search(version, chunks, vectors, top_k=20):
            key = id(chunk)
            found[key] = chunk
            best[key] = max(score, best.get(key, score))
    ranked = sorted(best, key=best.get, reverse=True)
    return [(best[key], found[key]) for key in ranked[:top_k]]