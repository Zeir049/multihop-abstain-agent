"""dev2 order o0, frozen M: answerable items whose supporting paragraphs were all shown but the answer was not
correct ("reading loss"). Splits them into rule abstention vs wrong answer, finds the first plan step whose
answer matches no gold sub-answer, and prints a few cases for manual reading."""

import json
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/eval")
from scoring import normalize, score_item, token_f1  # noqa: E402

O = sys.argv[1] if len(sys.argv) > 1 else "o0"
N_SHOW = int(sys.argv[2]) if len(sys.argv) > 2 else 6
items = {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"/root/vtool/dev2/{O}/items.jsonl", encoding="utf-8"))}


def ok(a, golds):
    a = normalize(a or "")
    if not a or a == "none":
        return False
    return any(a == normalize(g) or token_f1(a, g) >= 0.6 or (len(normalize(g)) >= 3 and normalize(g) in a) or (len(a) >= 3 and a in normalize(g)) for g in golds)


kinds, origin, shown = Counter(), Counter(), 0
for r in map(json.loads, open(f"/root/vtool/agent/runs/dev2_{O}/m3_research_trace.jsonl", encoding="utf-8")):
    it = items[(r["id"], r["answerable"])]
    if not it["answerable"] or not set(it["supporting_idx"]) <= set(r["retrieved"]) or score_item(r["pred"], it)["em"] == 1:
        continue
    t = r["trace"]
    golds = [d["answer"] for d in it["question_decomposition"]]
    kind = "rule_abstain" if "early_abstain_at" in t else "wrong_answer"
    kinds[kind] += 1
    first_bad = next((s["n"] for s in t["steps"] if s.get("answer") is not None and not ok(s.get("answer"), golds)), None)
    origin[f"{kind}: first wrong step {first_bad or 'none (steps ok, final wrong)'}"] += 1
    plan_ok = len(t.get("plan", [])) == len(it["question_decomposition"])
    origin[f"plan length matches gold hops: {plan_ok}"] += 1
    if shown < N_SHOW:
        shown += 1
        print(f"\n[{kind}] Q: {it['question']}\n  gold: {golds} -> {it['answer']} | pred: {r['pred']!r}")
        for s in t["steps"]:
            print(f"   step {s['n']}: {s['q']!r} -> {s.get('answer')!r}  (switched={s.get('switched_to_candidate')}, broken={s.get('chain_broken')})")
print("\nreading-loss kinds:", dict(kinds))
for k, v in sorted(origin.items()):
    print(f"  {k}: {v}")
