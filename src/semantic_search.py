from sentence_transformers import SentenceTransformer, util
from search import build_chunks

model = SentenceTransformer("all-MiniLM-L6-v2")

def semantic_search(question, chunks, vectors, top_k=3):
    question_vector = model.encode(question)
    scores = util.cos_sim(question_vector, vectors)[0].tolist()
    ranked = sorted(zip(scores, chunks), key=lambda item: item[0], reverse=True)
    return ranked[:top_k]

if __name__ == "__main__":
    chunks = build_chunks()
    vectors = model.encode([chunk["text"] for chunk in chunks])
    question = input("Ask a question: ")
    for score, chunk in semantic_search(question, chunks, vectors):
        print("\nScore:", round(score, 2), "|", chunk["source"])
        print(chunk["text"][:250])