import httpx
from fastapi.testclient import TestClient

from app.llm import ExtractiveGenerator, GeminiGenerator
from app.main import create_app
from app.retriever import Chunk, Hit


def client():
    return TestClient(create_app(ExtractiveGenerator()))


def test_health():
    assert client().get("/health").json() == {"status": "ok", "chunks": 0}


def test_upload_and_ask():
    c = client()
    r = c.post("/documents", json={"doc_id": "faq", "text": "We open at 10 am. Haircut costs 150000 sum."})
    assert r.status_code == 201
    body = c.post("/ask", json={"question": "How much does a haircut cost?"}).json()
    assert "150000" in body["answer"] and body["answer"].endswith("[1]")
    assert body["sources"][0]["doc_id"] == "faq"


def test_reupload_replaces():
    c = client()
    c.post("/documents", json={"doc_id": "faq", "text": "Price is 100."})
    c.post("/documents", json={"doc_id": "faq", "text": "Price is 200."})
    assert c.get("/health").json()["chunks"] == 1
    assert "200" in c.post("/ask", json={"question": "price"}).json()["answer"]


def test_unknown_answer():
    assert "don't know" in client().post("/ask", json={"question": "anything"}).json()["answer"]


def test_delete():
    c = client()
    c.post("/documents", json={"doc_id": "x", "text": "hello"})
    assert c.delete("/documents/x").status_code == 200
    assert c.delete("/documents/x").status_code == 404


def test_validation():
    assert client().post("/ask", json={"question": ""}).status_code == 422


HITS = [Hit(Chunk("faq", 0, "Haircut costs 150000 sum."), 1.0)]


def test_gemini_success():
    def handler(req):
        assert "key" in req.url.params
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "150000 sum [1]"}]}}]})
    g = GeminiGenerator("k", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert g.answer("price?", HITS) == "150000 sum [1]"


def test_gemini_falls_back_on_error():
    g = GeminiGenerator("k", client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503))))
    assert "150000" in g.answer("haircut price", HITS)
