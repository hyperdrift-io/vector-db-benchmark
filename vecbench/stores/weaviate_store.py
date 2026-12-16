"""
Weaviate backend: native hybrid search (BM25F + vector in one query, fused
server-side) over self-provided Jina vectors. Runs embedded for development
or against a Weaviate URL.
"""
from __future__ import annotations

import uuid

import weaviate
from weaviate.classes.config import Configure, DataType, Property, VectorDistances
from weaviate.classes.query import Filter, HybridFusion, MetadataQuery

from vecbench.core import TIMELESS_KINDS, Chunk, Filters, Hit

COLLECTION = "BenchChunks"
FIELDS = ["chunk_id", "text", "protocol", "kind", "observed_at", "source"]


class WeaviateStore:
    def __init__(self, client: weaviate.WeaviateClient, alpha: float = 0.5,
                 fusion: str = "relative"):
        self.name = "weaviate"
        self.client, self.alpha = client, alpha
        self.fusion = HybridFusion.RELATIVE_SCORE if fusion == "relative" else HybridFusion.RANKED
        self._create()

    @classmethod
    def embedded(cls, data_path: str, binary_path: str | None = None, **kw) -> WeaviateStore:
        client = weaviate.connect_to_embedded(persistence_data_path=data_path, binary_path=binary_path,
                                              port=8079, grpc_port=50060)
        return cls(client, **kw)

    @classmethod
    def at(cls, url: str, api_key: str | None = None, **kw) -> WeaviateStore:
        auth = weaviate.auth.AuthApiKey(api_key) if api_key else None
        client = weaviate.connect_to_weaviate_cloud(url, auth_credentials=auth) if api_key \
            else weaviate.connect_to_local(host=url)
        return cls(client, **kw)

    def _create(self) -> None:
        if not self.client.collections.exists(COLLECTION):
            self.client.collections.create(
                COLLECTION,
                vector_config=Configure.Vectors.self_provided(
                    vector_index_config=Configure.VectorIndex.hnsw(distance_metric=VectorDistances.COSINE)),
                properties=[
                    Property(name="chunk_id", data_type=DataType.TEXT, skip_vectorization=True,
                             tokenization=weaviate.classes.config.Tokenization.FIELD),
                    Property(name="text", data_type=DataType.TEXT),
                    Property(name="protocol", data_type=DataType.TEXT,
                             tokenization=weaviate.classes.config.Tokenization.FIELD),
                    Property(name="kind", data_type=DataType.TEXT,
                             tokenization=weaviate.classes.config.Tokenization.FIELD),
                    Property(name="observed_at", data_type=DataType.INT),
                    Property(name="source", data_type=DataType.TEXT,
                             tokenization=weaviate.classes.config.Tokenization.FIELD),
                    Property(name="status", data_type=DataType.TEXT,
                             tokenization=weaviate.classes.config.Tokenization.FIELD),
                ])
        self.col = self.client.collections.get(COLLECTION)

    def reset(self) -> None:
        self.client.collections.delete(COLLECTION)
        self._create()

    def upsert(self, chunks: list[Chunk]) -> None:
        with self.col.batch.fixed_size(batch_size=200) as batch:
            for c in chunks:
                batch.add_object(
                    uuid=uuid.uuid5(uuid.NAMESPACE_URL, c.id),
                    properties={"chunk_id": c.id, "text": c.text, **c.metadata()},
                    vector=c.vector)
        if self.col.batch.failed_objects:
            raise RuntimeError(f"weaviate: {len(self.col.batch.failed_objects)} objects failed")

    def count(self) -> int:
        return self.col.aggregate.over_all(total_count=True).total_count

    @staticmethod
    def _filter(f: Filters | None):
        if not f:
            return None
        parts = []
        if f.protocols:
            parts.append(Filter.by_property("protocol").contains_any(f.protocols))
        if f.kinds:
            parts.append(Filter.by_property("kind").contains_any(f.kinds))
        if f.source:
            parts.append(Filter.by_property("source").equal(f.source))
        if f.status:
            parts.append(Filter.by_property("status").equal(f.status))
        if f.fresh_since:
            parts.append(Filter.by_property("kind").contains_any(list(TIMELESS_KINDS))
                         | Filter.by_property("observed_at").greater_or_equal(f.fresh_since))
        return Filter.all_of(parts) if parts else None

    @staticmethod
    def _hits(res, score_attr: str) -> list[Hit]:
        out = []
        for o in res.objects:
            p = o.properties
            score = getattr(o.metadata, score_attr, None)
            if score_attr == "distance" and score is not None:
                score = 1 - score
            out.append(Hit(id=p["chunk_id"], text=p["text"], score=float(score or 0),
                           metadata={k: p[k] for k in ("protocol", "kind", "observed_at", "source", "status")}))
        return out

    def dense(self, vector, k, filters=None):
        res = self.col.query.near_vector(near_vector=vector, limit=k, filters=self._filter(filters),
                                         return_metadata=MetadataQuery(distance=True))
        return self._hits(res, "distance")

    def lexical(self, text, k, filters=None):
        res = self.col.query.bm25(query=text, query_properties=["text"], limit=k,
                                  filters=self._filter(filters), return_metadata=MetadataQuery(score=True))
        return self._hits(res, "score")

    def hybrid(self, text, vector, k, filters=None):
        res = self.col.query.hybrid(query=text, vector=vector, alpha=self.alpha, fusion_type=self.fusion,
                                    query_properties=["text"], limit=k, filters=self._filter(filters),
                                    return_metadata=MetadataQuery(score=True))
        return self._hits(res, "score")

    def close(self) -> None:
        self.client.close()
