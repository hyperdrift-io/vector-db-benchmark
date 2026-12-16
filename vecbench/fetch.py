"""
Rebuild data/corpus.jsonl from public sources and check it against the manifest.

    python -m vecbench.fetch

The repo ships only the Uniswap documentation chunks (data/corpus.uniswap.jsonl, MIT).
Every other chunk is fetched here, from public endpoints with no key, and chunked the
way the harness expects. Each text is hashed and compared with data/manifest.jsonl,
which holds the SHA-256 of the text the published run used. Sources change, so a hash
can differ; the script lists each one and still writes the fetched text.

The output is for local use. Its terms are in NOTICE: do not republish it.
Exit code: 0 all hashes match, 1 some differ or are missing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from vecbench import sources

log = logging.getLogger("vecbench.fetch")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MANIFEST = DATA / "manifest.jsonl"
COMMITTED = DATA / "corpus.uniswap.jsonl"
CORPUS = DATA / "corpus.jsonl"
READER_PAUSE = 4.0   # Jina Reader allows 20 requests a minute without a key


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def load_manifest() -> tuple[int, list[dict]]:
    lines = MANIFEST.read_text().splitlines()
    return json.loads(lines[0])["built_at"], [json.loads(x) for x in lines[1:]]


def load_committed() -> dict[str, dict]:
    lines = COMMITTED.read_text().splitlines()
    return {r["id"]: r for r in map(json.loads, lines[1:])}


def get(client: httpx.Client, method: str, url: str, **kw) -> httpx.Response:
    """One request, retried on rate limits and server errors."""
    for attempt in range(5):
        resp = client.request(method, url, timeout=60, **kw)
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp
    resp.raise_for_status()
    return resp


# ── One fetcher per source: manifest rows in, {chunk id: text} out ────────────

def fetch_pools(client: httpx.Client, rows: list[dict]) -> dict[str, str]:
    metas = {p["pool"]: p for p in get(client, "GET", sources.LLAMA_POOLS).json()["data"]}
    out: dict[str, str] = {}
    by_pool: dict[str, list[dict]] = {}
    for r in rows:
        by_pool.setdefault(r["id"].split(":")[1], []).append(r)
    for pid, group in by_pool.items():
        meta = metas.get(pid)
        if not meta:
            log.warning("pool %s is no longer listed", pid)
            continue
        series = get(client, "GET", sources.LLAMA_CHART.format(pool=pid)).json()["data"]
        by_day = {p["timestamp"][:10]: p for p in series}
        for r in group:
            point = by_day.get(r["id"].split(":")[2])
            if point:
                out[r["id"]] = sources.pool_text(r["protocol"], meta, point, r["observed_at"])
    return out


def fetch_hacks(client: httpx.Client, rows: list[dict]) -> dict[str, str]:
    wanted = {r["id"] for r in rows}
    out: dict[str, str] = {}
    for h in get(client, "GET", sources.LLAMA_HACKS).json():
        if not h.get("description"):
            continue
        cid, text = sources.incident_chunk(h)
        if cid in wanted and cid not in out:   # first entry wins, as in the published run
            out[cid] = text
    return out


def fetch_proposals(client: httpx.Client, rows: list[dict]) -> dict[str, str]:
    ids = [r["source_url"].rsplit("/proposal/", 1)[1] for r in rows]
    resp = get(client, "POST", sources.SNAPSHOT_GRAPHQL,
               json={"query": sources._PROPOSALS, "variables": {"ids": ids}})
    out: dict[str, str] = {}
    for p in resp.json()["data"]["proposals"]:
        cid, text = sources.proposal_chunk(p)
        out[cid] = text
    return out


def fetch_docs(client: httpx.Client, rows: list[dict]) -> dict[str, str]:
    pages: dict[str, str] = {}
    for r in rows:
        pages[r["source_url"]] = r["protocol"]
    out: dict[str, str] = {}
    for url, protocol in pages.items():
        try:
            reader = get(client, "GET", sources.JINA_READER + url,
                         headers={"X-Return-Format": "markdown"}).text
        except httpx.HTTPError as e:
            log.warning("%s: %s", url, e)
            continue
        out.update(sources.doc_chunks(protocol, url, reader))
        time.sleep(READER_PAUSE)
    return out


FETCHERS = {
    "defillama-pools": fetch_pools,
    "defillama-hacks": fetch_hacks,
    "snapshot": fetch_proposals,
    "aave-docs": fetch_docs,
    "compound-docs": fetch_docs,
    "curve-docs": fetch_docs,
}


# ── Verification ──────────────────────────────────────────────────────────────

def compare(rows: list[dict], texts: dict[str, str]) -> tuple[list[str], list[str]]:
    """(ids whose hash differs, ids that could not be rebuilt)."""
    changed = [r["id"] for r in rows if r["id"] in texts and sha256(texts[r["id"]]) != r["sha256"]]
    missing = [r["id"] for r in rows if r["id"] not in texts]
    return changed, missing


def chunk_record(row: dict, text: str) -> dict:
    return {"id": row["id"], "text": text, "protocol": row["protocol"], "kind": row["kind"],
            "observed_at": row["observed_at"], "source": row["source_url"],
            **({"status": row["status"]} if row["status"] else {})}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args()

    built_at, manifest = load_manifest()
    committed = load_committed()
    texts: dict[str, str] = {i: r["text"] for i, r in committed.items()}
    fetched_rows = [r for r in manifest if r["id"] not in committed]

    with httpx.Client(follow_redirects=True) as client:
        for source, fetch in FETCHERS.items():
            rows = [r for r in fetched_rows if r["source"] == source]
            got = fetch(client, rows)
            changed, missing = compare(rows, got)
            ok = len(rows) - len(changed) - len(missing)
            log.info("%-16s %3d chunks: %3d match, %3d changed, %3d missing",
                     source, len(rows), ok, len(changed), len(missing))
            texts.update(got)

    changed, missing = compare(manifest, texts)
    with CORPUS.open("w") as f:
        f.write(json.dumps({"built_at": built_at}) + "\n")
        for r in manifest:
            if r["id"] in texts:
                f.write(json.dumps(chunk_record(r, texts[r["id"]]), ensure_ascii=False) + "\n")

    total = len(manifest)
    matched = total - len(changed) - len(missing)
    for cid in changed:
        log.info("hash differs: %s", cid)
    for cid in missing:
        log.info("not rebuilt:  %s", cid)
    log.info("%d of %d hashes match; wrote %d chunks to %s",
             matched, total, total - len(missing), CORPUS.relative_to(ROOT))
    if changed or missing:
        log.info("A source has changed since %s. The scores in data/results.json were measured on the "
                 "manifest's text; a run on this corpus is a new run.",
                 datetime.fromtimestamp(built_at, UTC).strftime("%d %B %Y"))
    return 0 if matched == total else 1


if __name__ == "__main__":
    sys.exit(main())
