"""Offline: abstain when the decomposed agent (M) and the direct ReAct agent (P1) disagree.

Policy: keep M's answer only if P1 gives the same normalized answer (or both abstain); otherwise output
"unanswerable". Idea from Madhwal et al. (Findings of ACL 2026, arXiv 2602.04853), which used direct vs
decomposed disagreement as a training-free error signal in closed-book QA; untested with retrieval.
Cost of the policy = M's calls + P1's calls (both must run).
"""

import json
import sys

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, normalize, score_run, token_f1  # noqa: E402

items = [json.loads(l) for l in open("/root/vtool/eval/design_set/items.jsonl", encoding="utf-8")]
load = lambda c: {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/design_set/{c}.jsonl", encoding="utf-8"))}  # noqa: E731
p1 = load("p1_text_strict")


def agree(a, b, soft):
    if is_abstain(a) and is_abstain(b):
        return True
    if is_abstain(a) or is_abstain(b):
        return False
    return normalize(a) == normalize(b) or (soft and token_f1(a, b) >= 0.5)


print(f"{'M run':16s} {'policy':10s} {'EM':>5s} {'ansEM':>6s} {'unans':>6s} {'falseAbs':>8s} {'pairJ':>6s} {'calls':>6s}")
for c in sys.argv[1:]:
    m = load(c)
    for label, soft in [("M alone", None), ("agree", False), ("agree~", True)]:
        recs = []
        for k, r in m.items():
            pred = r["pred"] if soft is None or agree(r["pred"], p1[k]["pred"], soft) else "unanswerable"
            recs.append({**r, "pred": pred, "calls": r["calls"] + (0 if soft is None else p1[k]["calls"])})
        s = score_run(items, recs)
        print(f"{c:16s} {label:10s} {s['EM']:5.3f} {s['EM_answerable']:6.3f} {s['abstain_acc_unanswerable']:6.3f} "
              f"{s['false_abstain_rate']:8.3f} {s['pair_joint_acc']:6.3f} {s['mean_calls']:6.2f}")
