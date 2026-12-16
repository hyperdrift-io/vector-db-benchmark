"""The published data is what the README says it is."""
from collections import Counter

import hashlib
import json

from conftest import DATA, load_committed, load_corpus, load_manifest, load_queries


def test_manifest_lists_365_chunks_in_four_kinds():
    _, rows = load_manifest()
    assert len(rows) == 365
    assert Counter(r["kind"] for r in rows) == {"pool": 45, "docs": 110, "governance": 44, "incident": 166}
    assert len({r["id"] for r in rows}) == 365
    for r in rows:
        assert r["source_url"].startswith("https://") and len(r["sha256"]) == 64, r["id"]


def test_manifest_names_one_source_per_chunk():
    _, rows = load_manifest()
    assert Counter(r["source"] for r in rows) == {
        "uniswap-docs": 17, "aave-docs": 60, "compound-docs": 19, "curve-docs": 14,
        "snapshot": 44, "defillama-pools": 45, "defillama-hacks": 166}


def test_repo_ships_only_the_uniswap_text_and_it_matches_the_manifest():
    _, rows = load_manifest()
    by_id = {r["id"]: r for r in rows}
    shipped = load_committed()
    assert len(shipped) == 17
    for c in shipped:
        m = by_id[c["id"]]
        assert m["source"] == "uniswap-docs" and c["source"].startswith("https://docs.uniswap.org/")
        assert hashlib.sha256(c["text"].encode()).hexdigest() == m["sha256"], c["id"]


def test_41_questions_in_six_groups():
    qs = load_queries()
    assert len(qs) == 41
    assert Counter(q["group"] for q in qs) == {
        "hydra": 4, "pool": 10, "docs": 10, "governance": 5, "incident": 6, "exact": 6}


def test_every_label_exists_in_the_corpus():
    _, rows = load_manifest()
    ids = {r["id"] for r in rows}
    for q in load_queries():
        assert q["relevant"], q["id"]
        assert set(q["relevant"]) <= ids, q["id"]


def test_every_question_filter_uses_known_fields():
    allowed = {"kinds", "protocols", "fresh_days", "status"}
    for q in load_queries():
        assert set(q["filters"]) <= allowed, q["id"]


def test_published_results_cover_the_fourteen_configs():
    r = json.loads((DATA / "results.json").read_text())
    assert r["chunks"] == 365 and r["queries"] == 41
    assert len(r["configs"]) == 14
    best = {c["name"]: c["mrr"] for c in r["configs"]}
    assert best["Weaviate: hybrid + filters"] == 0.988
    assert best["pgvector: 1024-d halfvec HNSW, dense only"] == 0.785
