"""Smoke test of the Chroma backend with stand-in vectors.

Uniswap chunks have their real text; every other chunk has a stand-in text, because the
rest of the corpus is fetched (vecbench.fetch), not shipped. The vectors are hashed bags
of words, not Jina embeddings, so this checks that
loading, filtering and the in-process BM25 fusion work. It says nothing about
retrieval quality: the published scores need real embeddings (README).
"""
import hashlib
import re

import numpy as np
from conftest import load_corpus, load_queries

from vecbench.bench import filters_for
from vecbench.core import Chunk
from vecbench.stores.chroma_store import ChromaStore

DIM = 256


def fake_embed(text: str) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
    n = float(np.linalg.norm(v)) or 1.0
    return (v / n).tolist()


def test_chroma_loads_the_corpus_and_applies_filters(tmp_path):
    built_at, raw = load_corpus()
    chunks = [Chunk(**c, vector=fake_embed(c["text"])) for c in raw]
    store = ChromaStore(str(tmp_path / "chroma"))
    store.reset()
    store.upsert(chunks)
    assert store.count() == 365

    qs = {q["id"]: q for q in load_queries()}
    q = qs["gov-1"]
    f = filters_for(q, built_at)
    hits = store.hybrid(q["text"], fake_embed(q["text"]), 10, f)
    assert hits and all(h.metadata["kind"] == "governance" and h.metadata["status"] == "open" for h in hits)

    # A lexical match: a word found in exactly one shipped chunk must bring that chunk back first.
    # The published exact-match questions point at fetched chunks, so they can't run offline.
    shipped = [c for c in raw if c["kind"] == "docs"]
    words = [set(re.findall(r"[a-z]{6,}", c["text"].lower())) for c in shipped]
    target = next((c, w) for c, ws in zip(shipped, words)
                  for w in sorted(ws) if sum(w in o for o in words) == 1)
    hits = store.lexical(target[1], 10, filters_for({"filters": {"kinds": ["docs"]}}, built_at))
    assert hits and hits[0].id == target[0]["id"]
