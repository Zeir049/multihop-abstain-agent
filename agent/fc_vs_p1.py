"""Offline: frozen M + final chain check (no extra model calls) vs P1, paired per item, on dev2 and the design set."""

import json
import re
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, normalize, score_item, score_run  # noqa: E402


def mentions(text, ent):
    t, e = normalize(text), normalize(ent)
    if len(e) >= 2 and e in t:
        return True
    return any(len(p) >= 3 and p in t for p in (normalize(x) for x in re.split(r"[,;()]", ent)))


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def fc(pred, trace, paras):
    steps = trace.get("steps", [])
    deps = steps[-1].get("depends_on", []) if steps else []
    bridges = [b for b in (steps[j - 1].get("answer") for j in deps if 0 < j <= len(steps)) if b and b != "NONE"]
    if is_abstain(pred) or not bridges:
        return pred
    ok = any(mentions(p["title"] + " " + p["paragraph_text"], pred) and all(mentions(p["title"] + " " + p["paragraph_text"], b) for b in bridges) for p in paras)
    return pred if ok else "unanswerable"


COND = sys.argv[1] if len(sys.argv) > 1 else "m3_research"
SETS = [(f"/root/vtool/dev2/{o}", f"dev2_{o}") for o in ("o0", "o1", "o2")] + [("/root/vtool/eval/design_set", "design_set")]
for d, rn in SETS:
    items = [json.loads(l) for l in open(f"{d}/items.jsonl", encoding="utf-8")]
    by = {(i["id"], i["answerable"]): i for i in items}
    pools = {p["pool_id"]: {q["idx"]: q for q in p["paragraphs"]} for p in map(json.loads, open(f"{d}/pools.jsonl", encoding="utf-8"))}
    m = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/{rn}/{COND}_trace.jsonl", encoding="utf-8"))}
    p1 = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/{rn}/p1_text_strict.jsonl", encoding="utf-8"))}
    mfc = {k: {**r, "pred": fc(r["pred"], r["trace"] or {}, [pools[by[k]["pool_id"]][i] for i in r["retrieved"]])} for k, r in m.items()}
    s1, s2 = score_run(items, list(p1.values())), score_run(items, list(mfc.values()))
    n = len(items) // 2
    print(f"\n{rn}: P1 vs M+fc | answerable {s1['EM_answerable'] * n:.0f} vs {s2['EM_answerable'] * n:.0f} | unanswerable {s1['abstain_acc_unanswerable'] * n:.0f} vs "
          f"{s2['abstain_acc_unanswerable'] * n:.0f} | false-abstain {s1['false_abstain_rate'] * n:.0f} vs {s2['false_abstain_rate'] * n:.0f} | "
          f"pair-joint {s1['pair_joint_acc'] * n:.0f} vs {s2['pair_joint_acc'] * n:.0f} | all {s1['EM'] * 2 * n:.0f} vs {s2['EM'] * 2 * n:.0f} | calls {s1['mean_calls']:.2f} vs {s2['mean_calls']:.2f}")
    for label, sel in [("all", lambda k: True), ("answerable", lambda k: k[1]), ("unanswerable", lambda k: not k[1])]:
        ks = [k for k in by if sel(k)]
        a = [score_item(p1[k]["pred"], by[k])["em"] for k in ks]
        b = [score_item(mfc[k]["pred"], by[k])["em"] for k in ks]
        oa, ob = sum(x > y for x, y in zip(a, b)), sum(y > x for x, y in zip(a, b))
        print(f"   correct {label:12s} only P1 {oa:2d}  only M+fc {ob:2d}  p={p_exact(oa, ob):.3f}")
