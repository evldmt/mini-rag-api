# mini-rag-api

A small retrieval-augmented question-answering service on FastAPI. Upload text documents, ask questions, and get answers with cited sources.

- **Chunking** with overlapping word windows
- **BM25 retrieval** written from scratch (works with Cyrillic, Latin, Korean tokens)
- **Gemini** generation with a source-citing prompt; on timeout or API error it **falls back** to an offline extractive answerer
- Re-uploading a document replaces its old chunks; delete endpoint
- **19 pytest tests**, no network needed (Gemini is mocked with `httpx.MockTransport`)

## Run
```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...   # optional; without it the extractive answerer is used
uvicorn app.main:app --reload
```

```bash
curl -X POST localhost:8000/documents -H 'content-type: application/json' \
  -d '{"doc_id":"faq","text":"We open at 10 am. Haircut costs 150000 sum."}'
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"How much is a haircut?"}'
```

## Endpoints
| Method | Path | |
|---|---|---|
| GET | /health | status and chunk count |
| POST | /documents | add or replace a document |
| DELETE | /documents/{doc_id} | remove a document |
| POST | /ask | answer + sources (`k` = top chunks, 1–10) |

## Test
```bash
pytest -q
```
