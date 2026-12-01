"""Where do M's answerable errors start? (design set, one run)

For each answerable item: outcome (correct / rule abstain / wrong answer), whether every supporting
paragraph was shown, and the first plan step whose answer matches no gold sub-answer (cascade origin).
Also: unanswerable items the rule missed, by which hop lost its evidence.
"""

import json
import re
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/eval")
from scoring import normalize, score_item, token_f1  # noqa: E402

COND = sys.argv[1] if len(sys.argv) > 1 else "m3_research"
items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/eval/design_set/items.jsonl", encoding="utf-8"))}
raw_un = {r["id"]: r for r in map(json.loads, open("/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl", encoding="utf-8")) if not r["answerable"]}


def ok(a, golds):
    a = normalize(a or "")
    if not a or a == "none":
        return False
    for g in golds:
        g = normalize(g)
        if a == g or token_f1(a, g) >= 0.6 or (len(g) >= 3 and g in a) or (len(a) >= 3 and a in g):
            return True
    return False


out, origin, allhit_correct = Counter(), Counter(), Counter()
miss_hop = Counter()
for r in map(json.loads, open(f"/root/vtool/agent/runs/design_set/{COND}_trace.jsonl", encoding="utf-8")):
    it = items[(r["id"], r["answerable"])]
    t = r["trace"]
    s = score_item(r["pred"], it)
    if not it["answerable"]:
        if not s["abstained"]:
            dec = raw_un[it["id"]]["question_decomposition"]
            m = [h for h, d in enumerate(dec) if d["paragraph_support_idx"] is None]
            pos = "none" if not m else ("first" if m[0] == 0 else ("last" if m[0] == len(dec) - 1 else "middle"))
            miss_hop[pos] += 1
        continue
    golds = [d["answer"] for d in it["question_decomposition"]]
    allhit = set(it["supporting_idx"]) <= set(r["retrieved"])
    kind = "correct" if s["em"] == 1 else ("rule_abstain" if "early_abstain_at" in t else ("abstain_other" if s["abstained"] else "wrong_answer"))
    out[kind] += 1
    allhit_correct[(allhit, kind == "correct")] += 1
    if kind != "correct":
        first_bad = next((st["n"] for st in t["steps"] if st.get("answer") is not None and not ok(st.get("answer"), golds)), None)
        origin[f"{kind}: first wrong step = {first_bad if first_bad else 'none (all step answers ok)'}"] += 1
print(f"{COND} answerable outcomes: {dict(out)}")
print("all supporting shown vs correct:", {f"allhit={a} correct={c}": n for (a, c), n in sorted(allhit_correct.items())})
for k, v in sorted(origin.items()):
    print(f"  {k}: {v}")
print("unanswerable items NOT caught, by missing hop:", dict(miss_hop))
