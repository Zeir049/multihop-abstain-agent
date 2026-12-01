"""Offline component check on dev2: would taking the final answer from the step chain beat the reader?

Uses the existing frozen-M traces (no new model calls). Policies:
  reader      what the frozen M output (reader over kept paragraphs)
  last_step   final answer = last plan step's extracted span (fallback to reader if that step gave NONE)
Paired against the reader policy on the same items, for each paragraph order.
"""

import json
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import score_item, score_run  # noqa: E402


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


for o in ("o0", "o1", "o2"):
    items = [json.loads(l) for l in open(f"/root/vtool/dev2/{o}/items.jsonl", encoding="utf-8")]
    by = {(i["id"], i["answerable"]): i for i in items}
    tr = [json.loads(l) for l in open(f"/root/vtool/agent/runs/dev2_{o}/m3_research_trace.jsonl", encoding="utf-8")]
    base, alt = [], []
    for r in tr:
        t = r["trace"] or {}
        last = (t.get("steps") or [{}])[-1].get("answer")
        pred2 = r["pred"] if "early_abstain_at" in t or not last or last == "NONE" else last
        base.append(r)
        alt.append({**r, "pred": pred2})
    mb, ma = score_run(items, base), score_run(items, alt)
    ks = [(r["id"], r["answerable"]) for r in tr if r["answerable"]]
    sb = {(r["id"], r["answerable"]): score_item(r["pred"], by[(r["id"], r["answerable"])])["em"] for r in base}
    sa = {(r["id"], r["answerable"]): score_item(r["pred"], by[(r["id"], r["answerable"])])["em"] for r in alt}
    only_b = sum(sb[k] > sa[k] for k in ks)
    only_a = sum(sa[k] > sb[k] for k in ks)
    print(f"{o}: answerable EM reader {mb['EM_answerable']*50:.0f}/50 -> last_step {ma['EM_answerable']*50:.0f}/50 "
          f"(only reader {only_b}, only last_step {only_a}, p={p_exact(only_b, only_a):.3f}); "
          f"F1_ans {mb['F1_answerable']:.3f} -> {ma['F1_answerable']:.3f}; unanswerable acc {mb['abstain_acc_unanswerable']:.2f} -> {ma['abstain_acc_unanswerable']:.2f}")
