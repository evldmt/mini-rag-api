"""Answer generators: Gemini over HTTP, or an offline extractive fallback."""
import os
import re
from typing import Protocol

import httpx

from .retriever import Hit, tokenize


class Generator(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> str: ...


def build_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[{i + 1}] ({h.chunk.doc_id}) {h.chunk.text}" for i, h in enumerate(hits))
    return (
        "Answer the question using only the context. Cite sources like [1]. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )


class ExtractiveGenerator:
    """Picks the sentence that best overlaps the question. Works offline."""

    def answer(self, question: str, hits: list[Hit]) -> str:
        q = set(tokenize(question))
        best, best_score, best_src = None, 0, 0
        for i, h in enumerate(hits):
            for sent in re.split(r"(?<=[.!?])\s+", h.chunk.text):
                score = len(q & set(tokenize(sent)))
                if score > best_score:
                    best, best_score, best_src = sent.strip(), score, i + 1
        if not best:
            return "I don't know based on the uploaded documents."
        return f"{best} [{best_src}]"


class GeminiGenerator:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, api_key: str, model: str = "gemini-2.0-flash", timeout: float = 15.0,
                 fallback: Generator | None = None, client: httpx.Client | None = None):
        self.api_key, self.model = api_key, model
        self.fallback = fallback or ExtractiveGenerator()
        self.client = client or httpx.Client(timeout=timeout)

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I don't know based on the uploaded documents."
        try:
            r = self.client.post(
                self.URL.format(model=self.model),
                params={"key": self.api_key},
                json={"contents": [{"parts": [{"text": build_prompt(question, hits)}]}]},
            )
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            return self.fallback.answer(question, hits)


def default_generator() -> Generator:
    key = os.getenv("GEMINI_API_KEY")
    return GeminiGenerator(key) if key else ExtractiveGenerator()
