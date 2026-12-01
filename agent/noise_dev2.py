"""dev2 (train-based development set): noise floor across paragraph orders, P1 vs M, and M's loss split.

  per order    frozen scorer metrics for each condition
  noise        items whose outcome changes between two orders of the SAME condition (nothing else changed)
  paired       M vs P1 within each order: flips and exact two-sided sign-test p
  loss split   M's answerable items: all supporting paragraphs shown or not, and how many were correct
"""

import json
import sys
from itertools import combinations
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import score_item, score_run  # noqa: E402

ORDERS = ["o0", "o1", "o2"]
CONDS = sys.argv[1:] or ["p1_text_strict", "m3_research"]
P1, M = "p1_text_strict", "m3_research"
key = lambda r: (r["id"], bool(r["answerable"]))  # noqa: E731


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


items = {o: load(f"/root/vtool/dev2/{o}/items.jsonl") for o in ORDERS}
runs = {(o, c): {key(r): r for r in load(f"/root/vtool/agent/runs/dev2_{o}/{c}.jsonl")} for o in ORDERS for c in CONDS}


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def outcome(o, c, k):
    it = next(i for i in items[o] if key(i) == k)
    return score_item(runs[(o, c)][k]["pred"], it)


print("== per order (frozen scorer) ==")
cols = ["EM", "EM_answerable", "abstain_acc_unanswerable", "false_abstain_rate", "pair_joint_acc", "evidence_all_hit", "mean_calls", "mean_ptok"]
print(f"{'cond':16s} {'ord':3s} " + " ".join(f"{c[:12]:>12s}" for c in cols))
for c in CONDS:
    for o in ORDERS:
        m = score_run(items[o], list(runs[(o, c)].values()))
        print(f"{c:16s} {o:3s} " + " ".join(f"{m[x]:12.3f}" for x in cols))

print("\n== noise: same condition, different paragraph order ==")
keys = [key(i) for i in items["o0"]]
for c in CONDS:
    for a, b in combinations(ORDERS, 2):
        flip_correct = sum(outcome(a, c, k)["em"] != outcome(b, c, k)["em"] for k in keys)
        flip_ans = sum(outcome(a, c, k)["em"] != outcome(b, c, k)["em"] for k in keys if k[1])
        flip_abs = sum(outcome(a, c, k)["abstained"] != outcome(b, c, k)["abstained"] for k in keys if k[1])
        print(f"{c:16s} {a} vs {b}: correctness flips {flip_correct}/100 (answerable {flip_ans}/50), answerable abstention flips {flip_abs}/50")

if P1 in CONDS and M in CONDS:
    print("\n== paired M vs P1 within each order ==")
    for o in ORDERS:
        for label, sel, met in [("answerable correct", lambda k: k[1], "em"), ("answerable abstained", lambda k: k[1], "abstained"),
                                ("unanswerable correct", lambda k: not k[1], "em"), ("all correct", lambda k: True, "em")]:
            ks = [k for k in keys if sel(k)]
            a = [float(outcome(o, P1, k)[met]) for k in ks]
            b = [float(outcome(o, M, k)[met]) for k in ks]
            oa, ob = sum(x > y for x, y in zip(a, b)), sum(y > x for x, y in zip(a, b))
            print(f"{o} {label:22s} P1={sum(a):.0f} M={sum(b):.0f}  only P1 {oa}  only M {ob}  p={p_exact(oa, ob):.3f}")

    print("\n== M loss split (answerable) ==")
    for o in ORDERS:
        rows = []
        for it in items[o]:
            if not it["answerable"]:
                continue
            r = runs[(o, M)][key(it)]
            allhit = set(it["supporting_idx"]) <= set(r["retrieved"])
            rows.append((allhit, score_item(r["pred"], it)["em"] == 1))
        a_n = sum(1 for h, _ in rows if h)
        a_c = sum(1 for h, ok in rows if h and ok)
        n_c = sum(1 for h, ok in rows if not h and ok)
        print(f"{o}: all evidence shown {a_n}/50 -> correct {a_c} (reading loss {a_n - a_c}); "
              f"evidence missing {50 - a_n} -> correct {n_c} (retrieval loss {50 - a_n - n_c})")
