"""Pre-registered analysis for the dev3 confirmation run (written before dev3 was built; see docs/dev3_preregistration.md).

Conditions (one run each, paragraph order as built):
  P1        p1_text_strict                 basic text ReAct, strict abstain rule, same search tool
  M_core    m3_research                    plan + per-hop search/extraction + bridge rule + re-search (frozen 11/15)
  M_qent    m3_research_qent_fc, fc undone question entities exempt from the bridge rule (reader answer before fc)
  M_final   m3_research_qent_fc            M_qent + final chain check            <- the candidate under test
  ABSTAIN   always "unanswerable"
Primary (two-sided exact sign test on paired items, Holm over the two, family alpha 0.05; direction must favor M_final):
  H1 false abstention on answerable items: M_final < P1
  H2 answerable EM: M_final > P1
Secondary (paired bootstrap over question pairs, 10,000 resamples, 95% CI of the difference; descriptive):
  overall EM M_final - P1, overall EM M_final - ABSTAIN, unanswerable accuracy M_final - P1, pair-joint accuracy M_final - P1
"""

import json
import random
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, score_item, score_run  # noqa: E402

D, R = "/root/vtool/dev3", "/root/vtool/agent/runs/dev3"


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


items = [json.loads(l) for l in open(f"{D}/items.jsonl", encoding="utf-8")]
by = {(i["id"], i["answerable"]): i for i in items}
load = lambda c: {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{R}/{c}_trace.jsonl", encoding="utf-8"))}  # noqa: E731
runs = {"P1": load("p1_text_strict"), "M_core": load("m3_research"), "M_final": load("m3_research_qent_fc")}
runs["M_qent"] = {k: {**r, "pred": ((r.get("trace") or {}).get("final_check") or {}).get("reader_pred", r["pred"])} for k, r in runs["M_final"].items()}
runs["ABSTAIN"] = {k: {"id": k[0], "answerable": k[1], "pred": "unanswerable", "retrieved": [], "calls": 0, "ptok": 0, "gtok": 0} for k in by}

n = len(items) // 2
print(f"dev3: {len(items)} items ({n} pairs)\n")
cols = [("EM", 2 * n, "overall"), ("EM_answerable", n, "answerable"), ("abstain_acc_unanswerable", n, "unanswerable"),
        ("false_abstain_rate", n, "false abst."), ("pair_joint_acc", n, "pair joint"), ("F1_answerable", None, "F1 ans"),
        ("evidence_all_hit", None, "evid. all"), ("mean_calls", None, "calls"), ("mean_ptok", None, "in tok"), ("mean_gtok", None, "out tok")]
print(f"{'condition':9s} " + " ".join(f"{c[2]:>12s}" for c in cols))
S = {}
for c in ("ABSTAIN", "P1", "M_core", "M_qent", "M_final"):
    S[c] = s = score_run(items, list(runs[c].values()))
    cell = lambda k, m: f"{s[k] * m:.0f}/{m}" if m else f"{s.get(k, float('nan')):.3f}"  # noqa: E731  (display-only fix, 11/16)
    print(f"{c:9s} " + " ".join(f"{cell(k, m):>12s}" for k, m, _ in cols))
for h in (2, 3, 4):
    print(f"  answerable EM {h}-hop: " + "  ".join(f"{c} {S[c].get(f'EM_answerable_{h}hop', float('nan')):.3f}" for c in ("P1", "M_core", "M_qent", "M_final")))

print("\nPRIMARY (exact sign test, two-sided, Holm)")
A = [k for k in by if k[1]]
fa = lambda c, k: float(is_abstain(runs[c][k]["pred"]))  # noqa: E731
em = lambda c, k: score_item(runs[c][k]["pred"], by[k])["em"]  # noqa: E731
h1 = (sum(fa("P1", k) > fa("M_final", k) for k in A), sum(fa("M_final", k) > fa("P1", k) for k in A))  # (favors M, favors P1)
h2 = (sum(em("M_final", k) > em("P1", k) for k in A), sum(em("P1", k) > em("M_final", k) for k in A))
res = [("H1 false abstention M_final < P1", h1, p_two(*h1)), ("H2 answerable EM M_final > P1", h2, p_two(*h2))]
order = sorted(range(2), key=lambda i: res[i][2])
holm_ok, alive = {}, True
for rank, i in enumerate(order):
    name, (b, c), p = res[i]
    alive = alive and p < 0.05 / (2 - rank) and b > c
    holm_ok[i] = alive
for i, (name, (b, c), p) in enumerate(res):
    print(f"  {name:36s} favors M {b:3d} / favors P1 {c:3d}  p={p:.4f}  -> {'CONFIRMED' if holm_ok[i] else 'NOT confirmed'}")

print("\nSECONDARY (paired bootstrap over pairs, 95% CI of the difference, in items)")
ids = sorted({k[0] for k in by})
rng = random.Random(0)


def diff(stat, a, b):
    vals = []
    for _ in range(10000):
        sample = [rng.choice(ids) for _ in ids]
        vals.append(sum(stat(a, i) - stat(b, i) for i in sample))
    vals.sort()
    point = sum(stat(a, i) - stat(b, i) for i in ids)
    return point, vals[250], vals[9749]


overall = lambda c, i: em(c, (i, True)) + em(c, (i, False))  # noqa: E731
unans = lambda c, i: em(c, (i, False))  # noqa: E731
joint = lambda c, i: float(em(c, (i, True)) == 1 and em(c, (i, False)) == 1)  # noqa: E731
for label, stat, a, b in [("overall EM  M_final - P1", overall, "M_final", "P1"), ("overall EM  M_final - ABSTAIN", overall, "M_final", "ABSTAIN"),
                          ("unanswerable M_final - P1", unans, "M_final", "P1"), ("pair joint  M_final - P1", joint, "M_final", "P1"),
                          ("overall EM  M_final - M_core", overall, "M_final", "M_core")]:
    pt, lo, hi = diff(stat, a, b)
    print(f"  {label:32s} {pt:+5.0f}  [{lo:+.0f}, {hi:+.0f}]")
