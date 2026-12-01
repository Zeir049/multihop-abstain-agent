"""Where do the answerable items go wrong in the current best M (m3_research_qent), dev2 three orders?

Classes per answerable item:
  correct
  rule_abstain  -> split by: all evidence retrieved? / failing bridge looks like a gold intermediate answer?
  wrong         -> split by: all evidence retrieved? / near miss (lenient match to gold: containment or F1 >= 0.5)?
                   / some step answer already matched gold final (reader overrode it)?
Lenient matching is diagnostic only; the score stays exact match.
"""

import json
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/eval")
from scoring import evidence, normalize, score_item, token_f1  # noqa: E402


def lenient(a, golds):
    a = normalize(a)
    return bool(a) and any((g := normalize(x)) and (g in a or a in g or token_f1(a, x) >= 0.5) for x in golds)


tot = Counter()
for o in ("o0", "o1", "o2"):
    items = {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"/root/vtool/dev2/{o}/items.jsonl", encoding="utf-8"))}
    c = Counter()
    for r in map(json.loads, open(f"/root/vtool/agent/runs/dev2_{o}/m3_research_qent_trace.jsonl", encoding="utf-8")):
        k = (r["id"], r["answerable"])
        if not k[1]:
            continue
        it, t = items[k], r["trace"] or {}
        gold = [it["answer"]] + it.get("answer_aliases", [])
        inter = [d["answer"] for d in it["question_decomposition"]]
        ev = "ev_all" if evidence(r, it)[0] == 1 else "ev_miss"
        steps = t.get("steps", [])
        plan_len = "len_ok" if len(t.get("plan", [])) == len(it["question_decomposition"]) else "len_diff"
        if score_item(r["pred"], it)["em"] == 1:
            c["correct"] += 1
        elif "early_abstain_at" in t:
            st = steps[-1] if steps else {}
            bad_dep = [steps[j - 1]["answer"] for j in st.get("depends_on", []) if 0 < j <= len(steps)]
            br_ok = "bridge_looks_right" if bad_dep and all(lenient(b, inter) for b in bad_dep) else "bridge_wrong_or_none"
            c[f"rule_abstain {ev} {br_ok}"] += 1
            c[f"rule_abstain {plan_len}"] += 1
        else:
            near = "near_miss" if lenient(r["pred"], gold) else "far"
            override = "step_had_gold" if any(lenient(s.get("answer", ""), gold) for s in steps) else "no_step_gold"
            c[f"wrong {ev} {near} {override}"] += 1
            c[f"wrong {plan_len}"] += 1
    tot += c
print("answerable items, summed over 3 orders (150):")
for k, v in sorted(tot.items()):
    print(f"  {k:55s} {v:3d}  ({v / 3:.1f} per order)")
