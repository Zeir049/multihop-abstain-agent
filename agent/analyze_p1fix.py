"""P1-fix checks (docs/eval_analysis_plan.md §2), scoring v2.
  1. invariance: items where the fix did not trigger must match frozen P1 (dev2 o0/o1/o2, dev3)
  2. trigger log: count and result of every re-generation; pre-set fallback rule on dev2
     (non-"empty_again" results < half of triggers -> replace P1-fix by "empty -> abstain")
  3. dev3: D vs P1-fix (fills the blank row), sign tests, bootstrap, and 75-pair power vs P1-fix
"""
import json
import random
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

R = "/root/vtool/agent/runs"
SETS = {"dev2_o0": "/root/vtool/dev2/o0", "dev2_o1": "/root/vtool/dev2/o1", "dev2_o2": "/root/vtool/dev2/o2", "dev3": "/root/vtool/dev3"}
load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731


def items_of(d):
    return {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"{d}/items.jsonl", encoding="utf-8"))}


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


tot_trig = tot_ok = 0
print("== invariance and triggers (AWQ offline)")
for name, d in SETS.items():
    by = items_of(d)
    F = load(f"{R}/{name}/p1_text_strict_trace.jsonl")
    X = load(f"{R}/{name}/p1fix_text_strict_trace.jsonl")
    trig = [k for k in by if X[k]["trace"]["fix"]]
    non = [k for k in by if k not in trig]
    same_non = sum(X[k]["pred"] == F[k]["pred"] for k in non)
    res = [x["result"] for k in trig for x in X[k]["trace"]["fix"]]
    ok = sum(r != "empty_again" and r != "empty->unanswerable" for r in res)
    froz_empty = sum(F[k]["pred"].strip() == "" for k in by)
    fix_empty = sum(X[k]["pred"].strip() == "" for k in by)
    if name.startswith("dev2"):
        tot_trig += len(res)
        tot_ok += ok
    em = lambda P: sum(score_item(P[k]["pred"], by[k])["em"] for k in by)  # noqa: E731
    print(f"{name}: not triggered {len(non)}: same pred as frozen {same_non}/{len(non)} | triggered items {len(trig)} "
          f"(frozen empty answers {froz_empty}), results {dict((r, res.count(r)) for r in sorted(set(res)))} | "
          f"empty preds left {fix_empty} | overall frozen {em(F):.0f} -> fix {em(X):.0f}")
    for k in trig:
        print(f"    {k} frozen {F[k]['pred']!r:.40} -> fix {X[k]['pred']!r:.60} | {X[k]['trace']['fix']}")
print(f"dev2 pre-set rule: resolved (not empty again) {tot_ok}/{tot_trig} -> "
      f"{'keep P1-fix' if tot_trig and tot_ok >= tot_trig / 2 else 'REPLACE by empty->abstain'}")

print("\n== dev3: D vs P1-fix (scoring v2)")
by = items_of(SETS["dev3"])
D = {k: r["pred"] for k, r in load(f"{R}/dev3/m3_research_qent_fc.jsonl").items()}
X = {k: r["pred"] for k, r in load(f"{R}/dev3/p1fix_text_strict.jsonl").items()}
P1 = {k: r["pred"] for k, r in load(f"{R}/dev3/p1_text_strict.jsonl").items()}
P1p = {k: ("unanswerable" if v.strip() == "" else v) for k, v in P1.items()}
ids = sorted({k[0] for k in by})
A = [k for k in by if k[1]]


def summ(pr):
    em = {k: score_item(pr[k], by[k])["em"] for k in by}
    ansf = sum(score_item(pr[(i, True)], by[(i, True)])["f1"] for i in ids if not is_abstain(pr[(i, True)]) and is_abstain(pr[(i, False)]))
    return em, {"overall": sum(em.values()), "answerable": sum(em[k] for k in A), "unanswerable": sum(em[k] for k in by if not k[1]),
                "false_abstain": sum(is_abstain(pr[k]) for k in A), "pair_joint": sum(em[(i, True)] == 1 and em[(i, False)] == 1 for i in ids),
                "AnSf": round(100 * ansf / len(ids), 2)}


emD, sD = summ(D)
for nm, pr in (("D", D), ("P1-fix", X), ("P1 frozen", P1), ("P1' (empty->abstain)", P1p), ("ABSTAIN", {k: "unanswerable" for k in by})):
    print(f"{nm:22s}", summ(pr)[1])
emX, _ = summ(X)
w = sum(emD[k] > emX[k] for k in by); l = sum(emD[k] < emX[k] for k in by)
fw = sum(not is_abstain(D[k]) and is_abstain(X[k]) for k in A); fl = sum(is_abstain(D[k]) and not is_abstain(X[k]) for k in A)
aw = sum(emD[k] > emX[k] for k in A); al = sum(emD[k] < emX[k] for k in A)
rng = random.Random(0)
diffs = sorted(sum(emD[(i, t)] - emX[(i, t)] for i in (rng.choice(ids) for _ in ids) for t in (True, False)) for _ in range(10000))
print(f"D vs P1-fix: overall {sum(emD.values()) - sum(emX.values()):+.0f} [{diffs[249]:+.0f}, {diffs[9749]:+.0f}] "
      f"(D better {w}, worse {l}, p={p_two(w, l):.2g}) | H1 false abstain D fewer {fw}, more {fl}, p={p_two(fw, fl):.2g} | "
      f"H2 answerable D better {aw}, worse {al}, p={p_two(aw, al):.2g}")

print("\n== 75-pair power vs P1-fix (dev3 discordance rates, exact two-sided sign test, 4000 sims)")
comps = {"H1 false abstention (D fewer)": [(float(is_abstain(X[k])), float(is_abstain(D[k]))) for k in A],
         "H2 answerable EM (D higher)": [(emD[k], emX[k]) for k in A],
         "overall EM D vs P1-fix": [(emD[k], emX[k]) for k in by]}
rng = random.Random(0)
for nm, rows in comps.items():
    pa = sum(a > b for a, b in rows) / len(rows); pb = sum(b > a for a, b in rows) / len(rows)
    n = 75 * (2 if nm.startswith("overall") else 1)
    hit = dirn = 0
    for _ in range(4000):
        x = y = 0
        for _ in range(n):
            u = rng.random()
            x += u < pa
            y += pa <= u < pa + pb
        hit += x > y and p_two(x, y) < 0.05
        dirn += x > y
    print(f"{nm:30s} rates {pa:.3f}/{pb:.3f} | power {hit / 4000:.2f}, P(direction correct) {dirn / 4000:.2f}")
