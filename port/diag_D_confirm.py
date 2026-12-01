"""Report-only diagnosis of the D confirmation run (below 580/600): where do the differing items first diverge, and do the
fixed directions still hold with the confirmation run in place of D. Changes nothing."""
import json
import sys
from collections import Counter
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

R = "/root/vtool/port/runs/dev3full_local_"
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
L = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
old, new = L(f"{R}D.jsonl"), L(f"{R}Dconfirm.jsonl")
to, tn = L(f"{R}D_trace.jsonl"), L(f"{R}Dconfirm_trace.jsonl")
diff = [k for k in old if old[k]["pred"] != new[k]["pred"]]


def steps(t):
    t = t.get("trace") or {}
    return t.get("steps") or []


first = Counter()
for k in diff:
    a, b = to[k].get("trace") or {}, tn[k].get("trace") or {}
    if a.get("plan") != b.get("plan"):
        first["plan (first call)"] += 1
        continue
    sa, sb = steps(to[k]), steps(tn[k])
    i = next((j for j, (x, y) in enumerate(zip(sa, sb)) if x != y), None)
    if i is not None or len(sa) != len(sb):
        first[f"step {i if i is not None else min(len(sa), len(sb))}"] += 1
    else:
        first["reader / final check"] += 1
print("differing items", len(diff), "| first point of divergence", dict(first))
print("calls differ in", sum(old[k]["calls"] != new[k]["calls"] for k in diff), "of them")
em = lambda p: {k: score_item(p[k]["pred"], by[k])["em"] for k in by}  # noqa: E731
eo, en = em(old), em(new)
print("correct flips: existing right only", sum(eo[k] > en[k] for k in by), "| confirmation right only", sum(en[k] > eo[k] for k in by))


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


A = [k for k in by if k[1]]
for c in ("P1FIX", "SOFTFIX", "ABSTAIN", "A"):
    o = em(L(f"{R}{c}.jsonl"))
    w = sum(en[k] > o[k] for k in by); l_ = sum(en[k] < o[k] for k in by)
    aw = sum(en[k] > o[k] for k in A); al = sum(en[k] < o[k] for k in A)
    print(f"confirmation D vs {c:8s} overall {sum(en.values()) - sum(o.values()):+.0f} (p={p_two(w, l_):.2g}) | answerable {aw - al:+d} (p={p_two(aw, al):.2g})")
p1 = L(f"{R}P1FIX.jsonl")
fa = lambda p: sum(is_abstain(p[k]["pred"]) for k in A)  # noqa: E731
print("false abstain: confirmation D", fa(new), "| P1-fix", fa(p1))
