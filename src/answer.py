from dotenv import load_dotenv
from groq import Groq
from chunk import chunk_by_section
from search import build_chunks
from semantic_search import model
from rerank import rerank_search

load_dotenv()
client = Groq()

RULES = """Answer using only the context below.
If the context does not contain the answer, reply only with: I don't know.
Otherwise, name the source file you used."""

def answer(question, results):
    context = "\n\n".join(
        f"[{chunk['source']}]\n{chunk['text']}" for score, chunk in results
    )
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": RULES},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    chunks = build_chunks(chunk_by_section)
    vectors = model.encode([chunk["text"] for chunk in chunks])
    while True:
        question = input("\nAsk a question (or press Enter to quit): ").strip()
        if not question:
            break
        results = rerank_search(question, chunks, vectors)
        print("\n" + answer(question, results))