import re
from chunk import load_documents, chunk_text

# Common words that say nothing about the topic
STOP_WORDS = {"a", "an", "the", "i", "how", "do", "can", "get", "for",
              "to", "of", "in", "is", "my", "take", "and", "or", "on"}

def get_words(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {word for word in words if word not in STOP_WORDS}

def build_chunks():
    all_chunks = []
    for doc in load_documents():
        for piece in chunk_text(doc["text"]):
            all_chunks.append({"source": doc["source"], "text": piece})
    return all_chunks

def search(question, chunks, top_k=3):
    question_words = get_words(question)
    scored = []
    for chunk in chunks:
        score = len(question_words & get_words(chunk["text"]))
        scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]

if __name__ == "__main__":
    chunks = build_chunks()
    question = input("Ask a question: ")
    for score, chunk in search(question, chunks):
        print("\nScore:", score, "|", chunk["source"])
        print("Matched:", get_words(question) & get_words(chunk["text"]))
        print(chunk["text"][:250])