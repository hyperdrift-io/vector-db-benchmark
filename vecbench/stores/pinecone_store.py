"""
Pinecone backend: a dense index for Jina vectors and a sparse index fed by
Pinecone's own pinecone-sparse-english-v0 model, fused client-side with RRF.
Both indexes take the same metadata filter.
"""
from __future__ import annotations

import time

from pinecone import Pinecone, ServerlessSpec

from vecbench.core import TIMELESS_KINDS, Chunk, Filters, Hit, rrf

SPARSE_MODEL = "pinecone-sparse-english-v0"


class PineconeStore:
    def __init__(self, api_key: str, dims: int, prefix: str = "vecbench",
                 cloud: str = "aws", region: str = "us-east-1", namespace: str = "bench"):
        self.name = "pinecone"
        self.pc = Pinecone(api_key=api_key)
        self.dims, self.ns = dims, namespace
        self.dense_name, self.sparse_name = f"{prefix}-dense", f"{prefix}-sparse"
        existing = {i.name for i in self.pc.list_indexes()}
        spec = ServerlessSpec(cloud=cloud, region=region)
        if self.dense_name not in existing:
            self.pc.create_index(self.dense_name, spec=spec, dimension=dims, metric="cosine")
        if self.sparse_name not in existing:
            self.pc.create_index(self.sparse_name, spec=spec, metric="dotproduct", vector_type="sparse")
        self.dense_ix = self.pc.Index(self.dense_name)
        self.sparse_ix = self.pc.Index(self.sparse_name)

    def reset(self) -> None:
        for ix in (self.dense_ix, self.sparse_ix):
            try:
                ix.delete(delete_all=True, namespace=self.ns)
            except Exception:
                pass  # namespace does not exist yet
        self._wait_for(0)

    def _sparse(self, texts: list[str], input_type: str) -> list[dict]:
        out = []
        for i in range(0, len(texts), 90):
            res = self.pc.inference.embed(model=SPARSE_MODEL, inputs=texts[i:i + 90],
                                          parameters={"input_type": input_type, "truncate": "END"})
            out += [{"indices": e.sparse_indices, "values": e.sparse_values} for e in res.data]
        return out

    def upsert(self, chunks: list[Chunk]) -> None:
        meta = [{**c.metadata(), "text": c.text} for c in chunks]
        sparse = self._sparse([c.text for c in chunks], "passage")
        for i in range(0, len(chunks), 100):
            self.dense_ix.upsert(namespace=self.ns, vectors=[
                {"id": c.id, "values": c.vector, "metadata": m}
                for c, m in zip(chunks[i:i + 100], meta[i:i + 100])])
            self.sparse_ix.upsert(namespace=self.ns, vectors=[
                {"id": c.id, "sparse_values": s, "metadata": m}
                for c, s, m in zip(chunks[i:i + 100], sparse[i:i + 100], meta[i:i + 100])])

    def _ns_count(self, ix) -> int:
        stats = ix.describe_index_stats()
        ns = stats.namespaces.get(self.ns) if stats.namespaces else None
        return ns.vector_count if ns else 0

    def count(self) -> int:
        return self._ns_count(self.dense_ix)

    def _wait_for(self, n: int | None, timeout: float = 120) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            d, s = self._ns_count(self.dense_ix), self._ns_count(self.sparse_ix)
            if d == s and (n is None or d >= n):
                return
            time.sleep(2)

    def wait_until(self, n: int, timeout: float = 180) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self._ns_count(self.dense_ix) >= n and self._ns_count(self.sparse_ix) >= n:
                return
            time.sleep(2)
        raise TimeoutError(f"pinecone: {n} vectors not visible after {timeout}s")

    @staticmethod
    def _filter(f: Filters | None) -> dict | None:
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
        return {"$and": clauses} if clauses else None

    @staticmethod
    def _hits(res) -> list[Hit]:
        out = []
        for m in res.matches:
            meta = dict(m.metadata or {})
            out.append(Hit(id=m.id, text=meta.pop("text", ""), score=float(m.score), metadata=meta))
        return out

    def dense(self, vector, k, filters=None):
        return self._hits(self.dense_ix.query(namespace=self.ns, vector=vector, top_k=k,
                                              filter=self._filter(filters), include_metadata=True))

    def lexical(self, text, k, filters=None):
        sv = self._sparse([text], "query")[0]
        if not sv["indices"]:
            return []
        return self._hits(self.sparse_ix.query(namespace=self.ns, sparse_vector=sv, top_k=k,
                                               filter=self._filter(filters), include_metadata=True))

    def hybrid(self, text, vector, k, filters=None, depth: int = 50):
        return rrf([self.dense(vector, depth, filters), self.lexical(text, depth, filters)], limit=k)
