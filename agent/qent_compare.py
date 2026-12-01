"""Paired comparison: frozen M (m3_research) vs M with question entities exempt from the bridge rule (m3_research_qent).
Raw predictions (before the consistency check). Also counts rule abstentions."""

import json
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import score_item, score_run  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "m3_research"
NEW = sys.argv[2] if len(sys.argv) > 2 else "m3_research_qent"


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


SETS = [(f"/root/vtool/dev2/{o}", f"dev2_{o}") for o in ("o0", "o1", "o2")] + [("/root/vtool/eval/design_set", "design_set")]
for d, rn in SETS:
    items = [json.loads(l) for l in open(f"{d}/items.jsonl", encoding="utf-8")]
    by = {(i["id"], i["answerable"]): i for i in items}
    runs = {c: {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/{rn}/{c}_trace.jsonl", encoding="utf-8"))}
            for c in (BASE, NEW)}
    n = len(items) // 2
    print(f"\n{rn}")
    for c, r in runs.items():
        s = score_run(items, list(r.values()))
        ea = sum("early_abstain_at" in (x["trace"] or {}) for k, x in r.items() if k[1]), sum("early_abstain_at" in (x["trace"] or {}) for k, x in r.items() if not k[1])
        print(f"  {c:18s} answerable {s['EM_answerable'] * n:3.0f}/{n} unanswerable {s['abstain_acc_unanswerable'] * n:3.0f}/{n} all {s['EM'] * 2 * n:3.0f} "
              f"calls {s['mean_calls']:.2f} | rule abstain ans/unans {ea[0]}/{ea[1]}")
    for label, sel in [("answerable", lambda k: k[1]), ("unanswerable", lambda k: not k[1])]:
        ks = [k for k in by if sel(k)]
        a = [score_item(runs[BASE][k]["pred"], by[k])["em"] for k in ks]
        b = [score_item(runs[NEW][k]["pred"], by[k])["em"] for k in ks]
        oa, ob = sum(x > y for x, y in zip(a, b)), sum(y > x for x, y in zip(a, b))
        print(f"   {label:12s} only base {oa:2d}  only new {ob:2d}  p={p_exact(oa, ob):.3f}")
