"""v4 diagnostics: how often a second bridge candidate existed, was tried, and rescued the chain."""

import json
import sys

sys.path.insert(0, "/root/vtool/eval")
from scoring import normalize, score_item  # noqa: E402

COND = sys.argv[1] if len(sys.argv) > 1 else "m4_research"
items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/eval/design_set/items.jsonl", encoding="utf-8"))}
m3 = {(r["id"], r["answerable"]): r for r in map(json.loads, open("/root/vtool/agent/runs/design_set/m3_research_trace.jsonl", encoding="utf-8"))}
two = tried = rescued = rescued_ok = hop1_same = hop1_total = 0
for r in map(json.loads, open(f"/root/vtool/agent/runs/design_set/{COND}_trace.jsonl", encoding="utf-8")):
    k = (r["id"], r["answerable"])
    t = r["trace"]
    for s in t["steps"]:
        if len(s.get("candidates") or []) == 2:
            two += 1
        if s.get("switched_to_candidate"):
            rescued += 1
            rescued_ok += score_item(r["pred"], items[k])["em"] == 1
    tried += t.get("candidate_checks", 0)
    a4 = (t["steps"][0].get("answer") or "") if t["steps"] else ""
    a3 = (m3[k]["trace"]["steps"][0].get("answer") or "") if m3[k]["trace"]["steps"] else ""
    if items[k]["answerable"] and a4 and a3:
        hop1_total += 1
        hop1_same += normalize(a4) == normalize(a3)
print(f"{COND}: steps with 2 candidates {two}, alternative checks {tried}, chain rescued by switching {rescued} "
      f"(final answer correct in {rescued_ok}); answerable hop-1 answer same as v3: {hop1_same}/{hop1_total}")
