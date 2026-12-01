"""Size the confirmation set (dev3) from dev2 effect estimates, before dev3 exists.

Per-item discordance rates (only-A-right, only-B-right) are estimated on dev2 (3 orders pooled) for each planned
comparison, then the two-sided exact sign test (alpha 0.05) is simulated for n pairs.
M_final = m3_research_qent + final chain check (fc, no extra calls; same code as fc_vs_p1.py).
"""

import json
import random
import re
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, normalize, score_item  # noqa: E402


def mentions(text, ent):
    t, e = normalize(text), normalize(ent)
    if len(e) >= 2 and e in t:
        return True
    return any(len(p) >= 3 and p in t for p in (normalize(x) for x in re.split(r"[,;()]", ent)))


def fc(pred, trace, paras):
    steps = trace.get("steps", [])
    deps = steps[-1].get("depends_on", []) if steps else []
    bridges = [b for b in (steps[j - 1].get("answer") for j in deps if 0 < j <= len(steps)) if b and b != "NONE"]
    if is_abstain(pred) or not bridges:
        return pred
    ok = any(mentions(p["title"] + " " + p["paragraph_text"], pred) and all(mentions(p["title"] + " " + p["paragraph_text"], b) for b in bridges) for p in paras)
    return pred if ok else "unanswerable"


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


rows = {"answerable": [], "unanswerable": [], "false_abstain": []}
for o in ("o0", "o1", "o2"):
    d = f"/root/vtool/dev2/{o}"
    items = {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"{d}/items.jsonl", encoding="utf-8"))}
    pools = {p["pool_id"]: {q["idx"]: q for q in p["paragraphs"]} for p in map(json.loads, open(f"{d}/pools.jsonl", encoding="utf-8"))}
    load = lambda c: {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/dev2_{o}/{c}_trace.jsonl", encoding="utf-8"))}  # noqa: E731
    p1, mq, mc = load("p1_text_strict"), load("m3_research_qent"), load("m3_research")
    for k, it in items.items():
        P = pools[it["pool_id"]]
        mf = fc(mq[k]["pred"], mq[k]["trace"] or {}, [P[i] for i in mq[k]["retrieved"]])
        e = lambda pr: score_item(pr, it)["em"]  # noqa: E731
        preds = {"P1": p1[k]["pred"], "M_core": mc[k]["pred"], "M_final": mf, "ABSTAIN": "unanswerable"}
        if k[1]:
            rows["answerable"].append({c: e(p) for c, p in preds.items()})
            rows["false_abstain"].append({c: float(is_abstain(p)) for c, p in preds.items()})
        else:
            rows["unanswerable"].append({c: e(p) for c, p in preds.items()})


def rates(rs, a, b):
    n = len(rs)
    return sum(r[a] > r[b] for r in rs) / n, sum(r[b] > r[a] for r in rs) / n


plans = [("answerable EM", "answerable", "M_final", "P1", 1),
         ("false abstention (lower better)", "false_abstain", "P1", "M_final", 1),
         ("unanswerable EM", "unanswerable", "M_final", "P1", 1),
         ("overall EM vs P1", "overall", "M_final", "P1", 2),
         ("overall EM vs always-abstain", "overall", "M_final", "ABSTAIN", 2),
         ("answerable EM, M_final vs M_core", "answerable", "M_final", "M_core", 1)]
rows["overall"] = rows["answerable"] + rows["unanswerable"]
rng = random.Random(0)
print("dev2-estimated per-item rates (A better / B better) and simulated power of the two-sided exact sign test, alpha 0.05")
for name, key, a, b, per_pair in plans:
    pa, pb = rates(rows[key], a, b)
    pw = []
    for npairs in (50, 100, 150, 200):
        n, hits = npairs * per_pair, 0
        for _ in range(2000):
            x = y = 0
            for _ in range(n):
                u = rng.random()
                x += u < pa
                y += pa <= u < pa + pb
            hits += x > y and p_two(x, y) < 0.05
        pw.append(f"n={npairs}: {hits / 2000:.2f}")
    print(f"  {name:36s} A {pa:.3f} B {pb:.3f} | " + "  ".join(pw))
