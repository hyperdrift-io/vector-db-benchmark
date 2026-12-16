"""
Vector store benchmark: one corpus, one set of embeddings, one set of
labelled questions, run through every backend and retrieval mode.

    python -m vecbench.fetch          # rebuild data/corpus.jsonl from public sources, check data/manifest.jsonl
    python -m vecbench.bench embed    # Jina v4 vectors -> .bench/vectors.npz (2048-d, cached)
    python -m vecbench.bench run      # load every store, score every config -> .bench/results.json

The corpus mimics a store an agent has fed for three months: current pool
snapshots alongside the same pools 1, 7, 30 and 90 days ago, documentation,
governance proposals and security incidents.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from vecbench import sources
from vecbench.core import Chunk, Filters, Hit
from vecbench.embeddings import NATIVE_DIM, embed, truncate

log = logging.getLogger("vecbench")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data"
CACHE = Path(os.getenv("VECBENCH_CACHE", ROOT / ".bench"))
CORPUS = OUT / "corpus.jsonl"
QUERIES = OUT / "queries.json"
PUBLISHED = OUT / "results.json"   # the 30 Nov - 1 Dec 2026 run behind the article; a new run never overwrites it
RESULTS = CACHE / "results.json"


def load_corpus() -> tuple[int, list[Chunk]]:
    if not CORPUS.exists():
        raise SystemExit("data/corpus.jsonl is missing: run `python -m vecbench.fetch` first")
    lines = CORPUS.read_text().splitlines()
    built_at = json.loads(lines[0])["built_at"]
    return built_at, [Chunk(**json.loads(l)) for l in lines[1:]]


def embed_all() -> None:
    _, chunks = load_corpus()
    qs = json.loads(QUERIES.read_text())["queries"]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "vectors.npz"
    have = dict(np.load(path, allow_pickle=False)) if path.exists() else {}
    todo = [c for c in chunks if f"p|{c.id}" not in have]
    if todo:
        vecs = embed([c.text for c in todo], task="retrieval.passage")
        have.update({f"p|{c.id}": np.array(v, dtype=np.float32) for c, v in zip(todo, vecs)})
    qtodo = [q for q in qs if f"q|{q['id']}" not in have]
    if qtodo:
        vecs = embed([q["text"] for q in qtodo], task="retrieval.query")
        have.update({f"q|{q['id']}": np.array(v, dtype=np.float32) for q, v in zip(qtodo, vecs)})
    np.savez(path, **have)
    log.info("embed: %d passages, %d queries embedded (%d cached)", len(todo), len(qtodo), len(have))


# ── Scoring ───────────────────────────────────────────────────────────────────

def score(hits: list[Hit], relevant: set[str], stale: set[str], k: int) -> dict:
    ids = [h.id for h in hits]
    rr = next((1.0 / (i + 1) for i, x in enumerate(ids) if x in relevant), 0.0)
    gains = [1.0 if x in relevant else 0.0 for x in ids[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return {
        "hit@1": float(bool(ids[:1]) and ids[0] in relevant),
        "recall@5": len(relevant & set(ids[:5])) / len(relevant),
        "mrr": rr,
        "ndcg@10": dcg / idcg if idcg else 0.0,
        # a superseded pool snapshot ranked above every current answer
        "stale_first": float(bool(ids) and ids[0] in stale),
    }


def filters_for(q: dict, now: int) -> Filters | None:
    f = q.get("filters")
    if not f:
        return None
    fresh = now - int(f["fresh_days"] * 86400) if f.get("fresh_days") else None
    return Filters(protocols=f.get("protocols"), kinds=f.get("kinds"), fresh_since=fresh,
                   status=f.get("status"))


CONFIGS = [
    # name, store, dims, mode, use_filters
    ("Hydra today: pgvector 2048-d exact, dense only", "pgvector-2048", 2048, "dense", False),
    # isolates the storage change (1024-d Matryoshka, halfvec, HNSW) from filters and hybrid
    ("pgvector: 1024-d halfvec HNSW, dense only", "pgvector", 1024, "dense", False),
    ("pgvector: dense + filters", "pgvector", 1024, "dense", True),
    ("pgvector: hybrid + filters", "pgvector", 1024, "hybrid", True),
    ("Pinecone: dense + filters", "pinecone", 1024, "dense", True),
    ("Pinecone: hybrid + filters", "pinecone", 1024, "hybrid", True),
    ("Weaviate: dense + filters", "weaviate", 1024, "dense", True),
    ("Weaviate: hybrid + filters", "weaviate", 1024, "hybrid", True),
    ("Chroma: dense + filters", "chroma", 1024, "dense", True),
    ("Chroma: hybrid (BM25 in-process) + filters", "chroma", 1024, "hybrid", True),
    ("pgvector: hybrid, no filters", "pgvector", 1024, "hybrid", False),
    ("Pinecone: hybrid, no filters", "pinecone", 1024, "hybrid", False),
    ("Weaviate: hybrid, no filters", "weaviate", 1024, "hybrid", False),
    ("Chroma: hybrid, no filters", "chroma", 1024, "hybrid", False),
]


def open_bench_store(backend: str):
    if backend == "pgvector-2048":
        from vecbench.stores.pgvector_store import PgVectorStore
        return PgVectorStore(os.environ["BENCH_DATABASE_URL"], 2048, table="bench_baseline",
                             halfvec=False, hnsw=False)
    if backend == "pgvector":
        from vecbench.stores.pgvector_store import PgVectorStore
        return PgVectorStore(os.environ["BENCH_DATABASE_URL"], 1024, table="bench_knowledge")
    if backend == "pinecone":
        from vecbench.stores.pinecone_store import PineconeStore
        return PineconeStore(os.environ["PINECONE_API_KEY"], 1024, prefix="vecbench")
    if backend == "weaviate":
        from vecbench.stores.weaviate_store import WeaviateStore
        return WeaviateStore.embedded(str(CACHE / "weaviate"), os.getenv("WEAVIATE_BINARY_PATH"))
    if backend == "chroma":
        from vecbench.stores.chroma_store import ChromaStore
        return ChromaStore(str(CACHE / "chroma"))
    raise ValueError(backend)


def run(only: list[str] | None, repeats: int) -> None:
    built_at, chunks = load_corpus()
    spec = json.loads(QUERIES.read_text())
    queries = spec["queries"]
    vec = dict(np.load(CACHE / "vectors.npz"))
    stale_pool = {c.id for c in chunks if c.kind == "pool" and not c.id.endswith(sources._day(built_at))}

    results = {"built_at": built_at, "chunks": len(chunks), "queries": len(queries), "stores": {}, "configs": []}
    stores: dict = {}
    for backend in dict.fromkeys(c[1] for c in CONFIGS):
        if only and backend not in only and backend.split("-")[0] not in only:
            continue
        dims = 2048 if backend == "pgvector-2048" else 1024
        t0 = time.perf_counter()
        store = open_bench_store(backend)
        store.reset()
        for c in chunks:
            v = vec[f"p|{c.id}"].tolist()
            c.vector = v if dims == NATIVE_DIM else truncate(v, dims)
        t1 = time.perf_counter()
        store.upsert(chunks)
        if backend == "pinecone":
            store.wait_until(len(chunks))
        t2 = time.perf_counter()
        results["stores"][backend] = {"open_s": round(t1 - t0, 2), "load_s": round(t2 - t1, 2), "count": store.count()}
        log.info("%s: loaded %d chunks in %.1fs", backend, store.count(), t2 - t1)
        stores[backend] = (store, dims)

    for name, backend, dims, mode, use_filters in CONFIGS:
        if backend not in stores:
            continue
        store, _ = stores[backend]
        per_q, lat = [], []
        for q in queries:
            qv = vec[f"q|{q['id']}"].tolist()
            qv = qv if dims == NATIVE_DIM else truncate(qv, dims)
            f = filters_for(q, built_at) if use_filters else None
            for _ in range(repeats):
                t = time.perf_counter()
                hits = store.dense(qv, 10, f) if mode == "dense" else store.hybrid(q["text"], qv, 10, f)
                lat.append((time.perf_counter() - t) * 1000)
            s = score(hits, set(q["relevant"]), stale_pool, 10)
            per_q.append({"id": q["id"], "group": q["group"], **s, "top": [h.id for h in hits[:3]]})
        agg = {m: round(statistics.mean(p[m] for p in per_q), 3)
               for m in ("hit@1", "recall@5", "mrr", "ndcg@10", "stale_first")}
        groups = {}
        for g in sorted({p["group"] for p in per_q}):
            sub = [p for p in per_q if p["group"] == g]
            groups[g] = {"n": len(sub), "mrr": round(statistics.mean(p["mrr"] for p in sub), 3),
                         "hit@1": round(statistics.mean(p["hit@1"] for p in sub), 3)}
        lat.sort()
        row = {"name": name, "store": backend, "mode": mode, "filters": use_filters, **agg,
               "p50_ms": round(statistics.median(lat), 1), "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 1),
               "groups": groups, "per_query": per_q}
        results["configs"].append(row)
        log.info("%-48s hit@1 %.2f  mrr %.3f  stale_first %.2f  p50 %.0fms",
                 name, agg["hit@1"], agg["mrr"], agg["stale_first"], row["p50_ms"])

    for store, _ in stores.values():
        if hasattr(store, "close"):
            store.close()
    CACHE.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))
    log.info("results -> %s", RESULTS)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    for noisy in ("httpx", "weaviate", "chromadb", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "run"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    embed_all() if a.step == "embed" else run(a.only, a.repeats)


if __name__ == "__main__":
    main()
