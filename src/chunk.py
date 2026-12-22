from pathlib import Path

FILLER = ("Expense Type / Navan Policy Category", "GL Code")

def remove_filler(text):
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line == "Coding" or line.startswith(FILLER):
            continue
        lines.append(line)
    return "\n".join(lines)

def load_documents(folder="data"):
    docs = []
    for path in sorted(Path(folder).glob("*.txt")):
        text = remove_filler(path.read_text(encoding="utf-8"))
        docs.append({"source": path.name, "text": text})
    return docs

def chunk_text(text, size=150, overlap=30):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks

def is_heading(line):
    return len(line.split()) <= 8 and line[-1] not in ".,:;!?"

def chunk_by_section(text, size=150, min_size=50):
    chunks = []
    current = []
    count = 0
    heading = ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        words = len(line.split())
        new_section = is_heading(line)
        if current and (count + words > size or (new_section and count >= min_size)):
            chunks.append(" ".join(current))
            current = []
            count = 0
        if new_section:
            heading = line
        elif not current and heading:
            current.append(heading)
            count += len(heading.split())
        current.append(line)
        count += words
    if current:
        chunks.append(" ".join(current))
    return chunks

if __name__ == "__main__":
    for doc in load_documents():
        print(doc["source"], "->", len(doc["text"].split()), "words |",
              len(chunk_text(doc["text"])), "word chunks |",
              len(chunk_by_section(doc["text"])), "section chunks")