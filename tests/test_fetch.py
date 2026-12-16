"""The fetch script builds chunks the way the manifest was made, and reports drift.

Inputs here are invented stand-ins, so the tests stay offline and quote no source.
"""
import json

from conftest import load_manifest

from vecbench import fetch, sources

READER = "Title: Example page\n\nMarkdown Content:\n# Heading\n\n" + ("A sentence about nothing in particular. " * 6)


def test_doc_chunks_have_stable_ids_and_a_context_header():
    out = sources.doc_chunks("Aave v3", "https://example.org/page", READER)
    assert out
    key = sources.doc_key("https://example.org/page")
    assert list(out) == [f"docs:{key}:{i}" for i in range(len(out))]
    assert all(t.startswith("Aave v3 documentation, Example page.") for t in out.values())


def test_a_not_found_page_yields_no_chunks():
    assert sources.doc_chunks("Aave v3", "https://example.org/x", "Title: 404 Not Found\n\nMarkdown Content:\nx" * 30) == {}


def test_incident_and_proposal_ids_follow_the_manifest_pattern():
    cid, text = sources.incident_chunk({"name": "Some Bridge", "date": 1_700_000_000, "chain": ["Ethereum"],
                                        "classification": "Bridge", "technique": "Key theft",
                                        "amount": 2_500_000, "description": "Invented."})
    assert cid == "hack:some-bridge:2023-11-14" and "Loss $2.5M" in text
    cid, text = sources.proposal_chunk({"id": "0x" + "ab" * 32, "title": "T", "body": "B", "state": "closed",
                                        "start": 1_700_000_000, "end": 1_700_086_400,
                                        "space": {"id": "curve.eth"}, "choices": ["For", "Against"]})
    assert cid == "gov:0xabababababababab" and text.startswith("Curve governance proposal on Snapshot")


def test_pool_text_names_the_day_from_the_manifest_timestamp():
    meta = {"symbol": "ABC", "chain": "Ethereum", "exposure": "single", "stablecoin": False}
    text = sources.pool_text("Aave v3", meta, {"tvlUsd": 3e9, "apy": 1.0}, 1_700_000_000)
    assert "daily snapshot for 2023-11-14" in text and "TVL $3.00B" in text


def test_compare_reports_changed_and_missing_hashes():
    rows = [{"id": "a", "sha256": fetch.sha256("one")}, {"id": "b", "sha256": fetch.sha256("two")},
            {"id": "c", "sha256": fetch.sha256("three")}]
    changed, missing = fetch.compare(rows, {"a": "one", "b": "2"})
    assert changed == ["b"] and missing == ["c"]


def test_every_manifest_source_has_a_fetcher_or_ships_in_the_repo():
    _, rows = load_manifest()
    assert {r["source"] for r in rows} - {"uniswap-docs"} <= set(fetch.FETCHERS)


def test_chunk_record_carries_the_metadata_the_harness_filters_on():
    row = {"id": "x", "kind": "governance", "protocol": "Curve", "observed_at": 5, "status": "open",
           "source_url": "https://example.org"}
    rec = fetch.chunk_record(row, "text")
    assert json.loads(json.dumps(rec)) == {"id": "x", "text": "text", "protocol": "Curve", "kind": "governance",
                                          "observed_at": 5, "source": "https://example.org", "status": "open"}
