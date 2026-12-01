"""Count causes of M's rule-caused false abstentions on answerable design items.

For the step that triggered early abstention, look at each doubted earlier step j:
  extract_none_with_support   step j answered NONE although its gold supporting paragraph was in its results
  retrieval_miss              step j answered NONE and its gold supporting paragraph was not retrieved
  bridge_too_long             step j's answer is not an exact gold sub-answer, but a comma/paren component is
  wrong_entity                step j's answer matches no gold sub-answer (or component)
  placeholder_missing         (added flag) the triggering step's query does not contain step j's answer
"""

import json
import re
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/eval")
from scoring import normalize  # noqa: E402

COND = sys.argv[1] if len(sys.argv) > 1 else "m_none"
items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/eval/design_set/items.jsonl", encoding="utf-8"))}
raw = {r["id"]: r for r in map(json.loads, open("/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl", encoding="utf-8")) if r["answerable"]}
pools = {p["pool_id"]: p for p in map(json.loads, open("/root/vtool/eval/design_set/pools.jsonl", encoding="utf-8"))}


def parts(s):
    return [normalize(x) for x in re.split(r"[,;()]", s) if len(normalize(x)) >= 3]


cause, placeholder, n = Counter(), 0, 0
for r in map(json.loads, open(f"/root/vtool/agent/runs/design_set/{COND}_trace.jsonl", encoding="utf-8")):
    it = items[(r["id"], r["answerable"])]
    t = r["trace"]
    if not it["answerable"] or "early_abstain_at" not in t:
        continue
    n += 1
    pool = pools[it["pool_id"]]
    where = {(q["title"], q["paragraph_text"]): q["idx"] for q in pool["paragraphs"]}
    rp = raw[it["id"]]["paragraphs"]
    gold_sup = {where[(rp[d["paragraph_support_idx"]]["title"], rp[d["paragraph_support_idx"]]["paragraph_text"])] for d in it["question_decomposition"]}
    golds = [normalize(d["answer"]) for d in it["question_decomposition"]]
    st = t["steps"][t["early_abstain_at"] - 1]
    for j in st["depends_on"]:
        prev = t["steps"][j - 1]
        a = prev.get("answer") or "NONE"
        if a == "NONE":
            cause["extract_none_with_support" if gold_sup & set(prev["top"]) else "retrieval_miss"] += 1
        elif normalize(a) in golds:
            cause["bridge_exact_but_next_not_found"] += 1
        elif any(p in golds or any(p in g or g in p for g in golds) for p in parts(a)):
            cause["bridge_too_long"] += 1
        else:
            cause["wrong_entity"] += 1
        if a != "NONE" and normalize(a) not in normalize(st["q"]):
            placeholder += 1
print(f"{COND}: rule false abstentions {n}; doubted-bridge causes {dict(cause)}; triggering query lacks the bridge: {placeholder}")
