"""Condition signatures and run-time assertions (added 2026-11-29, before the code freeze).

Why: two bugs appeared while porting (scoring_v2 recursion; A silently running D's reader because of a shadowed name),
and D - early abstain has no frozen offline reference run. So every run now proves that the intended variant is the one
running:
  1. build-time signature: each graph records the switches and the node functions it was actually built with, plus the
     sha256 of every system prompt it sends. run_port.py asserts it equals EXPECTED[cond] before the first item.
  2. per-item assertions on the trace (check_item): behaviour that only the intended variant can produce.
     A failed assertion stops the run (the item is not written), so a wrong variant cannot fill a run file.
  3. run-level event counts (events), written to the summary: e.g. D - early abstain must show steps that continued
     after a broken chain; D - question-entity exclusion must show zero question-entity skips."""
import hashlib


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


EXPECTED = {
    "D":        {"graph": "m_graph", "qent": True,  "early": True,  "reader_node": "kept_reader"},
    "DNOQENT":  {"graph": "m_graph", "qent": False, "early": True,  "reader_node": "kept_reader"},
    "DNOEARLY": {"graph": "m_graph", "qent": True,  "early": False, "reader_node": "kept_reader"},
    "A":        {"graph": "m_graph", "qent": True,  "early": True,  "reader_node": "cot_reader"},
    "P1":       {"graph": "p1_graph", "rule": "strict", "fix": False},
    "P1FIX":    {"graph": "p1_graph", "rule": "strict", "fix": True},
    "SOFTFIX":  {"graph": "p1_graph", "rule": "soft",   "fix": True},
    "P0":       {"graph": "p0_graph"},
    "ABSTAIN":  {"graph": None},
}


def check_signature(cond, sig):
    exp = EXPECTED[cond]
    got = {k: sig.get(k) for k in exp}
    assert got == exp, f"condition {cond}: graph built as {got}, expected {exp}"


def check_item(cond, r):
    """r: the record run_item returned (with trace). Raises AssertionError on behaviour the condition cannot produce."""
    t, k = r.get("trace"), (r["id"], r["answerable"])
    if cond == "ABSTAIN":
        assert r["pred"] == "unanswerable" and r["calls"] == 0, k
        return
    if cond == "P0":
        assert r["calls"] == 1 and r["retrieved"] == [], k
        return
    if cond in ("P1", "P1FIX", "SOFTFIX"):
        fx = r.get("fix") or []
        if cond == "P1":
            assert fx == [], f"{k}: frozen P1 used the fix"
        else:
            assert r["pred"].strip() != "", f"{k}: P1-fix left an empty answer"
        return
    # D family
    steps = t["steps"]
    exp = EXPECTED[cond]
    skipped = sum(len(s.get("qent_skip") or []) for s in steps)
    if not exp["qent"]:
        assert skipped == 0, f"{k}: question-entity exclusion fired in {cond}"
    early_at = t.get("early_abstain_at")
    if exp["early"]:
        # a step whose chain stayed broken must be the last one recorded, and the item must have abstained there
        broken_cont = [s["n"] for s in steps if s.get("chain_broken") and "answer" in s]
        assert not broken_cont, f"{k}: {cond} continued after a broken chain at steps {broken_cont}"
        if early_at is not None:
            assert steps[-1].get("chain_broken") and r["pred"] == "unanswerable", k
    else:
        assert early_at is None, f"{k}: {cond} abstained early"
    if early_at is None:
        assert t.get("reader") == ("cot" if exp["reader_node"] == "cot_reader" else "kept"), f"{k}: wrong reader {t.get('reader')}"
        assert ("cot" in t) == (exp["reader_node"] == "cot_reader"), k


def events(cond, traces):
    """Run-level counts of the behaviour that distinguishes each variant (reported, not asserted: a small subset may
    legitimately contain none)."""
    if cond not in EXPECTED or EXPECTED[cond]["graph"] != "m_graph":
        return None
    T = [x["trace"] for x in traces]
    return {
        "items": len(T),
        "early_abstain_items": sum(t.get("early_abstain_at") is not None for t in T),
        "items_continued_after_broken_chain": sum(any(s.get("chain_broken") and "answer" in s for s in t["steps"]) for t in T),
        "question_entity_skips": sum(len(s.get("qent_skip") or []) for t in T for s in t["steps"]),
        "items_with_question_entity_skip": sum(any(s.get("qent_skip") for s in t["steps"]) for t in T),
        "cot_reader_items": sum(t.get("reader") == "cot" for t in T),
        "kept_reader_items": sum(t.get("reader") == "kept" for t in T),
    }
