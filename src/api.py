from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from groq import RateLimitError
from pydantic import BaseModel, Field
import rewrite
from answer import answer
from chunk import chunk_by_section
from search import build_chunks
from semantic_search import model

rewrite.SAVE = False

app = FastAPI(title="Policy RAG")
chunks = build_chunks(chunk_by_section)
vectors = model.encode([chunk["text"] for chunk in chunks])

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)

@app.get("/")
def home():
    return FileResponse("web/index.html")

@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(chunks)}

@app.post("/ask")
def ask(body: Question):
    try:
        results = rewrite.multi_search(body.question, chunks, vectors)
        reply = answer(body.question, results)
    except RateLimitError as error:
        print("RATE LIMIT:", error)
        raise HTTPException(status_code=429, detail="The question limit has been reached for now. Please try again later.")
    except Exception as error:
        print("ERROR:", error)
        raise HTTPException(status_code=503, detail="Could not get an answer. Please try again.")
    passages = [{"source": chunk["source"], "text": chunk["text"]} for score, chunk in results]
    return {"answer": reply, "passages": passages}