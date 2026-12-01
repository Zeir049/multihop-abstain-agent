"""Offline test of final-check repairs on existing M traces (no model calls). Development data only: dev2 (3 orders),
dev3 (spent by the confirmation run, now development), design set.

Diagnosis on dev3 (11/16):
  * 9 answerable answers the reader got right were rejected; several because fc required a bridge that is just a
    question entity ("Brandt Jobe") or a whole sentence -- the bridge rule already exempts question entities, fc did not.
  * 42 unanswerable items leaked; 21 because the last step declared no dependency, so no connectivity check ran
    at all; some leaked although every step extraction was NONE.
Variants (each adds to the previous):
  V0  frozen fc (M_final)
  VA  fc ignores bridges already named in the question (same principle as the qent rule)
  VB  + abstain when the last step found no answer (NONE): the final answer has no evidence of its own
  VC  + if the plan has >= 2 steps but the last step declared no dependency, the answer must still co-occur in some
        retrieved paragraph with at least one earlier step answer (the chain must connect somewhere)
Decision rule (written before running): a variant is carried forward only if overall EM improves on BOTH dev2
(mean of 3 orders) and dev3, and answerable EM drops by at most 1% of answerable items on each.
"""

import json
import re
import sys

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, normalize, score_run  # noqa: E402


def mentions(text, ent):
    t, e = normalize(text), normalize(ent)
    if len(e) >= 2 and e in t:
        return True
    return any(len(p) >= 3 and p in t for p in (normalize(x) for x in re.split(r"[,;()]", ent)))


def decide(variant, pred, trace, paras, question):
    if is_abstain(pred):
        return pred
    steps = trace.get("steps", [])
    if not steps:
        return pred
    texts = [p["title"] + " " + p["paragraph_text"] for p in paras]
    answers = [s.get("answer") for s in steps]
    valid = lambda b: b and b != "NONE"  # noqa: E731
    in_q = lambda b: normalize(b) in normalize(question)  # noqa: E731
    deps = steps[-1].get("depends_on", [])
    bridges = [answers[j - 1] for j in deps if 0 < j <= len(steps) and valid(answers[j - 1])]
    if variant != "V0":
        bridges = [b for b in bridges if not in_q(b)]
    if variant in ("VB", "VC") and not valid(answers[-1]):
        return "unanswerable"
    if bridges:
        ok = any(mentions(t, pred) and all(mentions(t, b) for b in bridges) for t in texts)
        return pred if ok else "unanswerable"
    if variant == "VC" and len(steps) >= 2 and not deps:
        earlier = [a for a in answers[:-1] if valid(a) and not in_q(a)]
        if earlier and not any(mentions(t, pred) and any(mentions(t, b) for b in earlier) for t in texts):
            return "unanswerable"
    return pred


SETS = [(f"/root/vtool/dev2/{o}", f"dev2_{o}", "m3_research_qent_fc") for o in ("o0", "o1", "o2")] + \
       [("/root/vtool/dev3", "dev3", "m3_research_qent_fc"), ("/root/vtool/eval/design_set", "design_set", "m3_research_qent")]
res = {}
for d, rn, cond in SETS:
    items = [json.loads(l) for l in open(f"{d}/items.jsonl", encoding="utf-8")]
    by = {(i["id"], i["answerable"]): i for i in items}
    pools = {p["pool_id"]: {q["idx"]: q for q in p["paragraphs"]} for p in map(json.loads, open(f"{d}/pools.jsonl", encoding="utf-8"))}
    recs = [json.loads(l) for l in open(f"/root/vtool/agent/runs/{rn}/{cond}_trace.jsonl", encoding="utf-8")]
    n = len(items) // 2
    for v in ("V0", "VA", "VB", "VC"):
        out = []
        for r in recs:
            t = r["trace"] or {}
            reader = (t.get("final_check") or {}).get("reader_pred", r["pred"])
            if "early_abstain_at" in t:
                reader = "unanswerable"
            P = pools[by[(r["id"], r["answerable"])]["pool_id"]]
            out.append({**r, "pred": decide(v, reader, t, [P[i] for i in r["retrieved"]], by[(r["id"], r["answerable"])]["question"])})
        s = score_run(items, out)
        res[(rn, v)] = (s["EM_answerable"] * n, s["abstain_acc_unanswerable"] * n, s["EM"] * 2 * n, n)
        print(f"{rn:10s} {v}  answerable {s['EM_answerable'] * n:5.0f}/{n}  unanswerable {s['abstain_acc_unanswerable'] * n:5.0f}/{n}  all {s['EM'] * 2 * n:5.0f}/{2 * n}")
print("\ndecision rule (vs V0):")
for v in ("VA", "VB", "VC"):
    d2 = [res[(f"dev2_{o}", v)][k] - res[(f"dev2_{o}", "V0")][k] for o in ("o0", "o1", "o2") for k in (0, 2)]
    d2_ans, d2_all = sum(d2[0::2]) / 3, sum(d2[1::2]) / 3
    d3_ans, d3_all = res[("dev3", v)][0] - res[("dev3", "V0")][0], res[("dev3", v)][2] - res[("dev3", "V0")][2]
    ok = d2_all > 0 and d3_all > 0 and d2_ans >= -0.5 and d3_ans >= -3
    print(f"  {v}: dev2 mean answerable {d2_ans:+.1f}, all {d2_all:+.1f} | dev3 answerable {d3_ans:+.0f}, all {d3_all:+.0f} -> {'carry forward' if ok else 'reject'}")
