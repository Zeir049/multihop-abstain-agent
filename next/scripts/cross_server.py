"""Cross-server difference (plan §9.5): the same condition run on two server instances (session 1 vs session 2).
Same paired method as analyze_extract.py. Usage: python cross_server.py E0 [P1FIX]   -> compares dev4_<c> with dev4_s2_<c>"""
import json
import os
import sys

os.makedirs("/root/vtool/next/docs/s2", exist_ok=True)
CONDS = sys.argv[1:] or ["E0"]
sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

R = "/root/vtool/next/runs"
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/next/dev4/items.jsonl", encoding="utf-8"))}
load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
out = {}
for c in CONDS:
    a, b = load(f"{R}/dev4_{c}.jsonl"), load(f"{R}/dev4_s2_{c}.jsonl")
    ea = {k: score_item(a[k]["pred"], by[k])["em"] for k in by}
    eb = {k: score_item(b[k]["pred"], by[k])["em"] for k in by}
    A = [k for k in by if k[1]]
    U = [k for k in by if not k[1]]
    out[c] = {
        "identical_pred": sum(a[k]["pred"] == b[k]["pred"] for k in by),
        "identical_calls": sum(a[k]["calls"] == b[k]["calls"] for k in by),
        "identical_gtok": sum(a[k]["gtok"] == b[k]["gtok"] for k in by),
        "n": len(by),
        "s1": {"overall": sum(ea.values()), "answerable": sum(ea[k] for k in A), "unanswerable": sum(ea[k] for k in U),
               "false_abstain": sum(is_abstain(a[k]["pred"]) for k in A)},
        "s2": {"overall": sum(eb.values()), "answerable": sum(eb[k] for k in A), "unanswerable": sum(eb[k] for k in U),
               "false_abstain": sum(is_abstain(b[k]["pred"]) for k in A)},
        "items_correct_only_s1": sum(ea[k] > eb[k] for k in by), "items_correct_only_s2": sum(ea[k] < eb[k] for k in by),
        "mean_gtok": [sum(r["gtok"] for r in a.values()) / len(a), sum(r["gtok"] for r in b.values()) / len(b)],
        "mean_latency_s": [sum(r["latency_s"] for r in a.values()) / len(a), sum(r["latency_s"] for r in b.values()) / len(b)],
    }
print(json.dumps(out, indent=1))
json.dump(out, open("/root/vtool/next/docs/s2/cross_server.json", "w"), indent=1)
