"""
Chroma backend: local persistent HNSW for dense search. Open-source Chroma
has no native lexical index in its local client (hybrid Search() is a Chroma
Cloud API), so BM25 runs in-process over the filtered documents and the two
rankings are fused with RRF.
"""
from __future__ import annotations

import re

import chromadb
from rank_bm25 import BM25Okapi

from vecbench.core import TIMELESS_KINDS, Chunk, Filters, Hit, rrf

COLLECTION = "bench_chunks"
_TOKEN = re.compile(r"[a-z0-9][a-z0-9.\-/%]*")
_STOP = frozenset(["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "when", "which", "with"])


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class ChromaStore:
    def __init__(self, path: str):
        self.name = "chroma"
        self.client = chromadb.PersistentClient(path=path)
        self._create()
        self._bm25_cache: dict = {}

    def _create(self) -> None:
        self.col = self.client.get_or_create_collection(
            COLLECTION, configuration={"hnsw": {"space": "cosine"}})

    def reset(self) -> None:
        try:
            self.client.delete_collection(COLLECTION)
        except Exception:
            pass
        self._create()
        self._bm25_cache.clear()

    def upsert(self, chunks: list[Chunk]) -> None:
        for i in range(0, len(chunks), 500):
            part = chunks[i:i + 500]
            self.col.upsert(ids=[c.id for c in part], documents=[c.text for c in part],
                            embeddings=[c.vector for c in part], metadatas=[c.metadata() for c in part])
        self._bm25_cache.clear()

    def count(self) -> int:
        return self.col.count()

    @staticmethod
    def _where(f: Filters | None) -> dict | None:
        if not f:
            return None
        clauses = []
        if f.protocols:
            clauses.append({"protocol": {"$in": f.protocols}})
        if f.kinds:
            clauses.append({"kind": {"$in": f.kinds}})
        if f.source:
            clauses.append({"source": {"$eq": f.source}})
        if f.status:
            clauses.append({"status": {"$eq": f.status}})
        if f.fresh_since:
            clauses.append({"$or": [{"kind": {"$in": list(TIMELESS_KINDS)}},
                                    {"observed_at": {"$gte": f.fresh_since}}]})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def dense(self, vector, k, filters=None):
        res = self.col.query(query_embeddings=[vector], n_results=k, where=self._where(filters),
                             include=["documents", "metadatas", "distances"])
        return [Hit(id=i, text=d, score=1 - dist, metadata=m) for i, d, m, dist in
                zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])]

    def _bm25(self, filters: Filters | None):
        key = repr(filters)
        if key not in self._bm25_cache:
            got = self.col.get(where=self._where(filters), include=["documents", "metadatas"])
            corpus = [tokenize(d) for d in got["documents"]]
            self._bm25_cache[key] = (BM25Okapi(corpus) if corpus else None, got)
        return self._bm25_cache[key]

    def lexical(self, text, k, filters=None):
        bm25, got = self._bm25(filters)
        if bm25 is None:
            return []
        scores = bm25.get_scores(tokenize(text))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(id=got["ids"][i], text=got["documents"][i], score=float(scores[i]),
                    metadata=got["metadatas"][i]) for i in order if scores[i] > 0]

    def hybrid(self, text, vector, k, filters=None, depth: int = 50):
        return rrf([self.dense(vector, depth, filters), self.lexical(text, depth, filters)], limit=k)
