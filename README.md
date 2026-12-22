# Policy RAG

Ask a question about company policy in plain English and get an answer with the passages it came from. If the documents don't cover the question, it is told to say "I don't know".

![Policy RAG answering a question about vacation](docs/screenshot.png)

## How it works

1. An LLM rewrites the question in 3 more formal ways, so "I lost my bill" can also match "receipt".
2. Each version is searched by keyword and by meaning, and the two rankings are combined.
3. A reranker reads each question and passage together and keeps the best 5 passages.
4. The LLM answers using only those passages.

**Built with:** Python, FastAPI, Sentence Transformers, a cross-encoder reranker, Groq (gpt-oss-120b) and pytest.

## Results

**Search:** how often a correct passage was in the top 5, on 14 questions not used to choose the setup.

| Setup | Found | MRR |
|---|---|---|
| Keyword | 9 of 14 | 0.45 |
| Meaning (embeddings) | 11 of 14 | 0.61 |
| Hybrid | 11 of 14 | 0.68 |
| **Section chunks + hybrid + reranker** | **13 of 14** | **0.70** |

Adding question rewriting later raised this to 14 of 14, but by then I had seen which question failed, so that result is less independent.

**Answers:** on 17 development questions, correct answers rose from 12 to 14 after adding question rewriting. The other 3 were partly correct. All 3 questions the documents don't cover got "I don't know". Answers were graded against the source documents with help from an AI assistant.

## What I learned

- **Some failures were in my test, not the search.** One question had two correct passages, but I had accepted only one.
- **A stricter prompt made the answers slightly worse.** I undid it and traced five errors. Four came from the search and one from the LLM.
- **Naming the right source doesn't make an answer right.** An early answer cited the correct file but applied a rule meant only for former employees.

## Limitations

- The test sets are small, so the scores are only a guide.
- Answers can leave out conditions, such as who a rule applies to.
- Groq's limit on my account is 100 requests a day, which is about 50 new questions.
- It covers three pages of one company's handbook.

## Run it

1. Install the libraries: `pip install -r requirements.txt`
2. Copy the text of the pages listed in `data/SOURCES.md` into the matching `.txt` files in `data/`. The text isn't included here because it belongs to GitLab.
3. Create a `.env` file containing `GROQ_API_KEY=your_key`
4. Start the app: `python -m uvicorn api:app --app-dir src`
5. Open http://127.0.0.1:8000

Run the tests with `python -m pytest`. They use fake models, so no API key is needed.

This is an unofficial demo and is not affiliated with GitLab.