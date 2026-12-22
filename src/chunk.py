from pathlib import Path

def chunk_text(text, size=200, overlap=40):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks

def load_documents(folder="data"):
    docs = []
    for path in sorted(Path(folder).glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    return docs

if __name__ == "__main__":
    for doc in load_documents():
        chunks = chunk_text(doc["text"])
        print(doc["source"], "->", len(chunks), "chunks")