"""P1 empty-answer audit on dev3 (frozen AWQ logs, no re-run).

- Count empty predictions (pred.strip() == "") in P1 and D, split by answerable / unanswerable.
- How D treats empty LLM outputs: reader output empty -> final check (mentions(text, "") is False) -> 'unanswerable'
  when the last step has bridges; empty step extraction -> 'NONE' -> bridge rule -> abstain.
- Sensitivity: P1 rescored with empty -> 'unanswerable'; D vs P1 and D vs P1' with exact sign tests (two-sided)
  and a pair-level bootstrap for the overall difference.
"""
import json
import random
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, score_item  # noqa: E402

D_DIR, R = "/root/vtool/dev3", "/root/vtool/agent/runs/dev3"
items = [json.loads(l) for l in open(f"{D_DIR}/items.jsonl", encoding="utf-8")]
by = {(i["id"], i["answerable"]): i for i in items}
load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
P1 = load(f"{R}/p1_text_strict_trace.jsonl")
D = load(f"{R}/m3_research_qent_fc_trace.jsonl")
empty = lambda r: r["pred"].strip() == ""  # noqa: E731

print("== empty predictions (dev3, 300 pairs, frozen AWQ runs)")
for name, run in (("P1", P1), ("D", D)):
    a = sum(empty(run[k]) for k in by if by[k]["answerable"])
    u = sum(empty(run[k]) for k in by if not by[k]["answerable"])
    print(f"{name}: empty {a + u} (answerable {a}, unanswerable {u})")
both = sum(empty(P1[(i, True)]) and empty(P1[(i, False)]) for i in {k[0] for k in by})
print(f"P1 pairs with both twins empty: {both}")

# P1: where does the empty answer come from? (calls == 7 -> forced final answer after 6 searches)
forced = sum(empty(P1[k]) and P1[k]["calls"] == 7 for k in by)
print(f"P1 empty with forced final answer (7 calls): {forced}; other: {sum(empty(P1[k]) for k in by) - forced}")

# D: empty LLM outputs and what the code did with them
rd_empty = [k for k in by if D[k]["trace"].get("final_check", {}).get("reader_pred", None) == ""]
ex_none = [k for k in by if any(s.get("answer") == "NONE" for s in D[k]["trace"].get("steps", []))]
print(f"D: reader output empty and caught by final check -> unanswerable: {len(rd_empty)} "
      f"(answerable {sum(by[k]['answerable'] for k in rd_empty)}, unanswerable {sum(not by[k]['answerable'] for k in rd_empty)})")
print(f"D: items with an empty/NONE step extraction (-> bridge rule): {len(ex_none)}")
print(f"D: empty final predictions that reached scoring: {sum(empty(D[k]) for k in by)}")


def preds(run, fix=False):
    return {k: ("unanswerable" if fix and empty(run[k]) else run[k]["pred"]) for k in by}


def summary(pr):
    em = {k: score_item(pr[k], by[k])["em"] for k in by}
    ids = sorted({k[0] for k in by})
    ansf = sum(score_item(pr[(i, True)], by[(i, True)])["f1"] for i in ids if not is_abstain(pr[(i, True)]) and is_abstain(pr[(i, False)]))
    return em, {
        "overall/600": sum(em.values()),
        "answerable/300": sum(em[k] for k in by if by[k]["answerable"]),
        "unanswerable/300": sum(em[k] for k in by if not by[k]["answerable"]),
        "false_abstain/300": sum(is_abstain(pr[k]) for k in by if by[k]["answerable"]),
        "pair_joint/300": sum(em[(i, True)] == 1 and em[(i, False)] == 1 for i in ids),
        "AnSf": round(100 * ansf / len(ids), 2),
    }


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)


pD, pP, pPf = preds(D), preds(P1), preds(P1, fix=True)
emD, sD = summary(pD)
emP, sP = summary(pP)
emPf, sPf = summary(pPf)
print("\n== scores")
for name, s in (("D", sD), ("P1 (frozen scoring)", sP), ("P1' (empty -> abstain)", sPf), ("ABSTAIN", summary({k: "unanswerable" for k in by})[1])):
    print(f"{name:24s}", s)

print("\n== D vs P1 / P1' (exact two-sided sign test on discordant items)")
A = [k for k in by if by[k]["answerable"]]
for name, em_p, pr_p in (("P1", emP, pP), ("P1'", emPf, pPf)):
    w = sum(emD[k] > em_p[k] for k in by); l = sum(emD[k] < em_p[k] for k in by)
    fa_w = sum(not is_abstain(pD[k]) and is_abstain(pr_p[k]) for k in A); fa_l = sum(is_abstain(pD[k]) and not is_abstain(pr_p[k]) for k in A)
    a_w = sum(emD[k] > em_p[k] for k in A); a_l = sum(emD[k] < em_p[k] for k in A)
    print(f"vs {name}: overall diff {sum(emD.values()) - sum(em_p.values()):+.0f} (D better {w}, worse {l}, p={sign_test(w, l):.2g}) | "
          f"H1 false abstain (D fewer {fa_w}, more {fa_l}, p={sign_test(fa_w, fa_l):.2g}) | "
          f"H2 answerable EM (D better {a_w}, worse {a_l}, p={sign_test(a_w, a_l):.2g})")
    ids = sorted({k[0] for k in by})
    rng = random.Random(0)
    diffs = []
    for _ in range(10000):
        s = [rng.choice(ids) for _ in ids]
        diffs.append(sum(emD[(i, t)] - em_p[(i, t)] for i in s for t in (True, False)))
    diffs.sort()
    print(f"   overall diff 95% bootstrap CI (pairs, 10,000): [{diffs[249]:+.0f}, {diffs[9749]:+.0f}]")
