import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"


def _lines(name):
    return (DATA / name).read_text().splitlines()


def load_manifest():
    lines = _lines("manifest.jsonl")
    return json.loads(lines[0])["built_at"], [json.loads(x) for x in lines[1:]]


def load_committed():
    """The chunks the repo may redistribute: Uniswap documentation (MIT)."""
    return [json.loads(x) for x in _lines("corpus.uniswap.jsonl")[1:]]


def load_corpus():
    """The corpus as the harness sees it, offline.

    Uniswap chunks carry their real text. Every other chunk keeps its manifest
    metadata with a stand-in text, because that text is fetched, not shipped.
    A fetched data/corpus.jsonl is never read here, so tests give the same result
    with or without it.
    """
    built_at, manifest = load_manifest()
    real = {c["id"]: c for c in load_committed()}
    chunks = []
    for m in manifest:
        if m["id"] in real:
            chunks.append(real[m["id"]])
            continue
        chunks.append({"id": m["id"], "text": f"{m['protocol']} {m['kind']} {m['id']}",
                       "protocol": m["protocol"], "kind": m["kind"], "observed_at": m["observed_at"],
                       "source": m["source_url"], **({"status": m["status"]} if m["status"] else {})})
    return built_at, chunks


def load_queries():
    return json.loads((DATA / "queries.json").read_text())["queries"]
