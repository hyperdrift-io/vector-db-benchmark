"""Jina Embeddings v4 over HTTP, batched, with Matryoshka truncation."""
from __future__ import annotations

import math
import os

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

JINA_EMBED_URL = "https://api.jina.ai/v1/embeddings"
JINA_MODEL = "jina-embeddings-v4"
NATIVE_DIM = 2048


def truncate(vector: list[float], dims: int) -> list[float]:
    """Keep the first `dims` Matryoshka dimensions and re-normalise."""
    head = vector[:dims]
    norm = math.sqrt(sum(x * x for x in head)) or 1.0
    return [x / norm for x in head]


def _key() -> str:
    key = os.getenv("JINA_API_KEY")
    if not key:
        raise RuntimeError("JINA_API_KEY is not set: embeddings need a Jina key (https://jina.ai/api-dashboard)")
    return key


@retry(stop=stop_after_attempt(4), wait=wait_exponential(min=2, max=30))
def _post(texts: list[str], task: str, key: str) -> list[list[float]]:
    resp = httpx.post(
        JINA_EMBED_URL,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": JINA_MODEL, "input": texts, "task": task, "dimensions": NATIVE_DIM},
        timeout=120.0,
    )
    resp.raise_for_status()
    return [item["embedding"] for item in resp.json()["data"]]


def embed(texts: list[str], task: str = "retrieval.passage", dims: int = NATIVE_DIM, batch: int = 32) -> list[list[float]]:
    """task is 'retrieval.passage' for stored chunks, 'retrieval.query' for questions."""
    key = _key()
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        out.extend(_post(texts[i:i + batch], task, key))
    return out if dims == NATIVE_DIM else [truncate(v, dims) for v in out]
