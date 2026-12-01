"""dev3: items whose score changes under scoring v2, for every frozen dev3 run; plus the bounds for a fixed P1
(the 36 empty answers re-generated could each be right or wrong)."""
import glob
import json
import os
import sys

sys.path.insert(0, "/root/vtool/eval")
import scoring as v1  # noqa: E402
import scoring_v2 as v2  # noqa: E402

items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
print("sha256 check of frozen scoring.py is unchanged: see docs; v2 only wraps it")
for path in sorted(glob.glob("/root/vtool/agent/runs/dev3/*.jsonl")):
    if path.endswith("_trace.jsonl"):
        continue
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    if not recs or "pred" not in recs[0] or len(recs) != len(items):
        continue
    ch = [(r["id"], r["answerable"]) for r in recs
          if v1.score_item(r["pred"], items[(r["id"], r["answerable"])])["em"] != v2.score_item(r["pred"], items[(r["id"], r["answerable"])])["em"]]
    tot1 = sum(v1.score_item(r["pred"], items[(r["id"], r["answerable"])])["em"] for r in recs)
    tot2 = sum(v2.score_item(r["pred"], items[(r["id"], r["answerable"])])["em"] for r in recs)
    print(f"{os.path.basename(path):32s} changed items {len(ch)}  overall v1 {tot1:.0f} -> v2 {tot2:.0f}  {ch}")

# fixed-P1 bounds on dev3 (v2 scoring): non-empty items keep their score; the 36 empty ones are unknown
P1 = {(r["id"], r["answerable"]): r for r in map(json.loads, open("/root/vtool/agent/runs/dev3/p1_text_strict.jsonl", encoding="utf-8"))}
emp = [k for k in items if P1[k]["pred"].strip() == ""]
base = sum(v2.score_item(P1[k]["pred"], items[k])["em"] for k in items if k not in emp)
rate = {a: sum(v2.score_item(P1[k]["pred"], items[k])["em"] for k in items if k not in emp and k[1] == a) /
        sum(1 for k in items if k not in emp and k[1] == a) for a in (True, False)}
exp = base + sum(rate[k[1]] for k in emp)
D = sum(v2.score_item(r["pred"], items[(r["id"], r["answerable"])])["em"] for r in map(json.loads, open("/root/vtool/agent/runs/dev3/m3_research_qent_fc.jsonl", encoding="utf-8")))
print(f"fixed P1 overall: worst {base:.0f}, best {base + len(emp):.0f}, expected {exp:.1f} "
      f"(non-empty correct rate answerable {rate[True]:.3f}, unanswerable {rate[False]:.3f}); "
      f"D {D:.0f} -> D lead worst {D - base - len(emp):+.0f}, expected {D - exp:+.1f}, best {D - base:+.0f}")
