"""D confirmation run vs the existing dev3-full D run (criteria in docs/d_confirm_prereg_2026-11-29.md)."""
import json
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402
from signature import EXPECTED  # noqa: E402,F401

R = "/root/vtool/port/runs/dev3full_local_"
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
L = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
old, new = L(f"{R}D.jsonl"), L(f"{R}Dconfirm.jsonl")
s = json.load(open(f"{R}Dconfirm_summary.json"))
ks = sorted(set(old) & set(new))
same = sum(old[k]["pred"] == new[k]["pred"] for k in ks)
kinds = Counter()
for k in ks:
    a, b = old[k]["pred"], new[k]["pred"]
    if a == b:
        continue
    if a.strip().lower() == b.strip().lower():
        kinds["case/space only"] += 1
    elif is_abstain(a) != is_abstain(b):
        kinds["abstain vs answer"] += 1
    else:
        kinds["different answer"] += 1
em = lambda p: sum(score_item(p[k]["pred"], by[k])["em"] for k in ks)  # noqa: E731
sig_ids = s.get("signature_ids_in_trace")
over = s.get("context", {}).get("items_over_limit")
ok = len(ks) == 600 and same >= 580 and sig_ids and len(sig_ids) == 1 and sig_ids[0] == s.get("signature_id") and over == 0
print(f"items {len(ks)} | same pred {same}/600 (criterion >= 580) | differences {dict(kinds)}")
print(f"score: existing D {em(old):.0f}, confirmation {em(new):.0f} | calls/item existing "
      f"{sum(old[k]['calls'] for k in ks) / len(ks):.2f}, confirmation {sum(new[k]['calls'] for k in ks) / len(ks):.2f}")
print(f"signature {s.get('signature_id')} | ids in trace {sig_ids} | over 8192 {over} | events {s.get('events')}")
print("PASS (criteria 1-3 except the server-log count printed above)" if ok else "BELOW CRITERIA: report as is, change nothing")
