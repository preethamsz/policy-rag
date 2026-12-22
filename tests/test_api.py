import sys
from types import SimpleNamespace
import httpx
from fastapi.testclient import TestClient
from groq import RateLimitError

PASSAGE = {"source": "time_off.txt", "text": "You are free to take PTO."}

# Fake versions, so no AI model is loaded and Groq is never called
sys.modules["semantic_search"] = SimpleNamespace(
    model=SimpleNamespace(encode=lambda texts: texts))
sys.modules["rewrite"] = SimpleNamespace(
    SAVE=True, multi_search=lambda question, chunks, vectors: [(0.9, PASSAGE)])
sys.modules["answer"] = SimpleNamespace(
    answer=lambda question, results: "Yes. Source: time_off.txt")

import api

client = TestClient(api.app)

def test_ask_returns_answer_and_passages():
    response = client.post("/ask", json={"question": "Can I take a vacation?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "Yes. Source: time_off.txt", "passages": [PASSAGE]}

def test_short_question_is_rejected():
    response = client.post("/ask", json={"question": "a"})
    assert response.status_code == 422

def test_rate_limit_gives_a_clear_message(monkeypatch):
    def limit_reached(question, results):
        reply = httpx.Response(429, request=httpx.Request("POST", "https://example.com"))
        raise RateLimitError("limit", response=reply, body=None)
    monkeypatch.setattr(api, "answer", limit_reached)
    response = client.post("/ask", json={"question": "Can I take a vacation?"})
    assert response.status_code == 429
    assert "limit" in response.json()["detail"]

def test_other_errors_hide_the_details(monkeypatch):
    def broken(question, results):
        raise ValueError("secret internal detail")
    monkeypatch.setattr(api, "answer", broken)
    response = client.post("/ask", json={"question": "Can I take a vacation?"})
    assert response.status_code == 503
    assert "secret" not in response.text

def test_api_does_not_save_questions():
    assert api.rewrite.SAVE is False    