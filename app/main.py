"""FastAPI app: upload text documents, ask questions, get cited answers."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .chunking import chunk_text
from .llm import Generator, default_generator
from .retriever import BM25Index, Chunk


class DocIn(BaseModel):
    doc_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=3, ge=1, le=10)


def create_app(generator: Generator | None = None) -> FastAPI:
    app = FastAPI(title="mini-rag-api")
    index = BM25Index()
    gen = generator or default_generator()

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(index.chunks)}

    @app.post("/documents", status_code=201)
    def add_document(doc: DocIn):
        index.remove_doc(doc.doc_id)  # re-upload replaces the old version
        chunks = chunk_text(doc.text)
        for i, c in enumerate(chunks):
            index.add(Chunk(doc.doc_id, i, c))
        return {"doc_id": doc.doc_id, "chunks": len(chunks)}

    @app.delete("/documents/{doc_id}")
    def delete_document(doc_id: str):
        if index.remove_doc(doc_id) == 0:
            raise HTTPException(404, "document not found")
        return {"deleted": doc_id}

    @app.post("/ask")
    def ask(body: AskIn):
        hits = index.search(body.question, body.k)
        return {
            "answer": gen.answer(body.question, hits),
            "sources": [{"doc_id": h.chunk.doc_id, "chunk": h.chunk.index,
                         "score": round(h.score, 3), "text": h.chunk.text} for h in hits],
        }

    return app


app = create_app()
