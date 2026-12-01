"""Paired comparison of two runs on the design set: flips per item and exact two-sided sign/McNemar p-values."""

import json
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import score_item  # noqa: E402

A, B = sys.argv[1], sys.argv[2]
items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/eval/design_set/items.jsonl", encoding="utf-8"))}
load = lambda c: {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/design_set/{c}.jsonl", encoding="utf-8"))}  # noqa: E731
ra, rb = load(A), load(B)


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


for label, sel, metric in [("correct (all 60)", lambda k: True, "em"),
                           ("correct (answerable)", lambda k: k[1], "em"),
                           ("abstained (answerable)", lambda k: k[1], "abstained"),
                           ("correct (unanswerable)", lambda k: not k[1], "em")]:
    ks = [k for k in items if sel(k)]
    sa = [float(score_item(ra[k]["pred"], items[k])[metric]) for k in ks]
    sb = [float(score_item(rb[k]["pred"], items[k])[metric]) for k in ks]
    only_a = sum(x > y for x, y in zip(sa, sb))
    only_b = sum(y > x for x, y in zip(sa, sb))
    print(f"{label:24s} {A}={sum(sa):.0f} {B}={sum(sb):.0f}  only {A}: {only_a}  only {B}: {only_b}  exact p={p_exact(only_a, only_b):.3f}")

moved = [k for k in items if k[1] and score_item(ra[k]["pred"], items[k])["abstained"] and not score_item(rb[k]["pred"], items[k])["abstained"]]
print(f"answerable items {A} abstained on but {B} answered: {len(moved)}; of these {B} got right: "
      f"{sum(score_item(rb[k]['pred'], items[k])['em'] for k in moved):.0f}")
