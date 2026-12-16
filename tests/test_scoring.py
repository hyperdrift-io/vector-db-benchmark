from conftest import load_corpus, load_queries

from vecbench.bench import filters_for, score
from vecbench.core import Filters, Hit, rrf


def hits(*ids):
    return [Hit(id=i, text="", score=1.0) for i in ids]


def test_first_place_scores_one():
    s = score(hits("a", "b"), {"a"}, set(), 10)
    assert (s["hit@1"], s["mrr"], s["recall@5"], s["stale_first"]) == (1.0, 1.0, 1.0, 0.0)


def test_second_place_is_half_and_a_stale_first_is_flagged():
    s = score(hits("old", "a"), {"a"}, {"old"}, 10)
    assert s["hit@1"] == 0.0 and s["mrr"] == 0.5 and s["stale_first"] == 1.0


def test_a_miss_scores_zero():
    s = score(hits("x", "y"), {"a"}, set(), 10)
    assert s["mrr"] == 0.0 and s["recall@5"] == 0.0 and s["ndcg@10"] == 0.0


def test_recall_counts_every_relevant_id_in_the_top_five():
    s = score(hits("a", "x", "b", "y", "z", "c"), {"a", "b", "c"}, set(), 10)
    assert abs(s["recall@5"] - 2 / 3) < 1e-9


def test_rrf_prefers_what_both_rankings_agree_on():
    fused = rrf([hits("a", "b", "c"), hits("c", "a", "d")], limit=3)
    assert [h.id for h in fused][:2] == ["a", "c"]


def test_freshness_window_drops_old_snapshots_but_keeps_docs():
    now = 1_000_000
    f = Filters(fresh_since=now - 86400)
    assert not f.keeps({"kind": "pool", "observed_at": now - 2 * 86400})
    assert f.keeps({"kind": "pool", "observed_at": now - 3600})
    assert f.keeps({"kind": "docs", "observed_at": 0})


def test_question_filters_translate_to_store_filters():
    built_at, _ = load_corpus()
    q = next(x for x in load_queries() if x["id"] == "gov-1")
    f = filters_for(q, built_at)
    assert f.kinds == ["governance"] and f.protocols == ["Aave v3"]
    assert f.status == "open" and f.fresh_since == built_at - 30 * 86400
