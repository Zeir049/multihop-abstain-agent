"""Exact p for D vs P1-fix overall on dev3; dev3 item that was empty in frozen P1 but did not trigger; soft P1-fix on dev2 o0."""
import json
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
items = lambda d: {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"{d}/items.jsonl", encoding="utf-8"))}  # noqa: E731
n, k = 75 + 52, 52
print("D vs P1-fix overall exact two-sided p =", round(min(1, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4))
R = "/root/vtool/agent/runs"
F, X = load(f"{R}/dev3/p1_text_strict_trace.jsonl"), load(f"{R}/dev3/p1fix_text_strict_trace.jsonl")
for key in F:
    if F[key]["pred"].strip() == "" and not X[key]["trace"]["fix"]:
        print("frozen empty, fix not triggered:", key, "fix pred", repr(X[key]["pred"]), "calls", F[key]["calls"], X[key]["calls"],
              "| first query frozen", [s["query"] for s in F[key]["trace"]][:2], "fix", [s["query"] for s in X[key]["trace"]["searches"]][:2])
by = items("/root/vtool/dev2/o0")
for name in ("p1_text_strict", "p1fix_text_strict", "p1fix_text_soft"):
    run = load(f"{R}/dev2_o0/{name}_trace.jsonl")
    em = {kk: score_item(run[kk]["pred"], by[kk])["em"] for kk in by}
    fx = [x for r in run.values() if isinstance(r["trace"], dict) for x in r["trace"]["fix"]]
    print(f"dev2 o0 {name:18s} overall {sum(em.values()):.0f} answerable {sum(em[kk] for kk in by if kk[1]):.0f} "
          f"unanswerable {sum(em[kk] for kk in by if not kk[1]):.0f} false_abstain {sum(is_abstain(run[kk]['pred']) for kk in by if kk[1])} "
          f"mean calls {sum(r['calls'] for r in run.values()) / len(run):.2f} empty {sum(r['pred'].strip() == '' for r in run.values())} "
          f"fix triggers {len(fx)} {[x['result'] for x in fx]}")
