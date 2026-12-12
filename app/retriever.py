"""BM25 retriever over in-memory chunks (no external dependencies)."""
import math
import re
from collections import Counter
from dataclasses import dataclass

TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text)]


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks: list[Chunk] = []
        self._tfs: list[Counter] = []
        self._df: Counter = Counter()

    def add(self, chunk: Chunk) -> None:
        tf = Counter(tokenize(chunk.text))
        self.chunks.append(chunk)
        self._tfs.append(tf)
        self._df.update(tf.keys())

    def remove_doc(self, doc_id: str) -> int:
        keep = [(c, tf) for c, tf in zip(self.chunks, self._tfs) if c.doc_id != doc_id]
        removed = len(self.chunks) - len(keep)
        self.chunks = [c for c, _ in keep]
        self._tfs = [tf for _, tf in keep]
        self._df = Counter()
        for tf in self._tfs:
            self._df.update(tf.keys())
        return removed

    def search(self, query: str, k: int = 3) -> list[Hit]:
        n = len(self.chunks)
        if n == 0:
            return []
        avgdl = sum(sum(tf.values()) for tf in self._tfs) / n
        terms = tokenize(query)
        hits = []
        for chunk, tf in zip(self.chunks, self._tfs):
            dl = sum(tf.values())
            score = 0.0
            for t in terms:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                f = tf[t]
                score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            if score > 0:
                hits.append(Hit(chunk, score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
