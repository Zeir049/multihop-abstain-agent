"""Pick the demo pairs from the existing dev3 run records (no model calls). Rules: demo/demo_examples.md §1.

  python demo/select_examples.py            -> prints the lists, writes demo/selected_pairs.json
"""
import json
import os
import sys

ROOT = os.environ.get("VTOOL_ROOT", "/root/vtool")
sys.path.insert(0, f"{ROOT}/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402  -- the evaluation's scoring, unchanged

RUNS = f"{ROOT}/port/runs"
D_RUNS = ["dev3full_local_D", "dev3full_local_D_rep", "dev3full_local_Dconfirm"]
P_RUNS = ["dev3full_local_P1FIX", "dev3full_local_P1FIX_rep"]


def load(name):
    out = {}
    for line in open(f"{RUNS}/{name}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        out[(r["id"], r["answerable"])] = r["pred"]
    return out


def main():
    items = {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"{ROOT}/dev3/items.jsonl", encoding="utf-8"))}
    ids = sorted({k[0] for k in items})
    hop = {i: items[(i, True)]["hop"] for i in ids}
    D = {n: load(n) for n in D_RUNS}
    P = {n: load(n) for n in P_RUNS}
    for runs in (D, P):
        for n, r in runs.items():
            assert set(r) == set(items), f"{n}: {len(r)} records vs {len(items)} items"

    ok = lambda pred, k: score_item(pred, items[k])["em"] == 1  # noqa: E731
    both = lambda run, i: ok(run[(i, True)], (i, True)) and ok(run[(i, False)], (i, False))  # noqa: E731

    succ = [i for i in ids if all(both(r, i) for r in D.values()) and all(not both(r, i) for r in P.values())]
    succ_order = [i for i in succ if hop[i] == 2] + [i for i in succ if hop[i] != 2]
    fail = [i for i in ids if all(is_abstain(r[(i, True)]) for r in D.values())]

    def preds(i):
        return {n: {"answerable": r[(i, True)], "unanswerable": r[(i, False)]} for n, r in {**D, **P}.items()}

    res = {"n_pairs": len(ids),
           "success_candidates": len(succ), "success_candidates_2hop": sum(hop[i] == 2 for i in succ),
           "success_order": succ_order, "failure_candidates": len(fail), "failure_order": fail,
           "success": succ_order[:3], "failure": fail[:1],
           "preds": {i: preds(i) for i in succ_order[:6] + fail[:3]},
           "gold": {i: items[(i, True)]["answer"] for i in succ_order[:6] + fail[:3]},
           "hop": {i: hop[i] for i in succ_order + fail}}
    with open(f"{ROOT}/demo/selected_pairs.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f"pairs {len(ids)} | success candidates {len(succ)} (2hop {res['success_candidates_2hop']}) | failure candidates {len(fail)}")
    print("success (order):", succ_order[:8])
    print("failure (order):", fail[:5])
    for i in succ_order[:6] + fail[:3]:
        print(f"\n{i}  hop={hop[i]}  gold={items[(i, True)]['answer']!r}")
        for n, p in preds(i).items():
            print(f"  {n:26s} A: {p['answerable'][:50]!r:54s} U: {p['unanswerable'][:40]!r}")


if __name__ == "__main__":
    main()
