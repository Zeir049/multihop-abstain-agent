"""Check example-table claims in the merged proposal against raw pilot outputs."""

import json
import os

D = os.path.expanduser("~/vtool/react/results")
Q = "That Wasn't Me"
for cond in ["tool", "text", "text_noabs", "pool5_text_strict"]:
    p = os.path.join(D, cond + ".jsonl")
    for r in map(json.loads, open(p, encoding="utf-8")):
        if Q in r.get("question", "") or (cond.startswith("pool") and r["id"].startswith("2hop") and False):
            print(f"{cond:12s} answerable={r['answerable']!s:5s} searches={len(r['searches'])} final={r['final']!r} correct={r['correct']}")
# pool files have no question text; match by id from the text run
ids = {(r["id"], r["answerable"]) for r in map(json.loads, open(os.path.join(D, "text.jsonl"), encoding="utf-8")) if Q in r["question"]}
for r in map(json.loads, open(os.path.join(D, "pool5_text_strict.jsonl"), encoding="utf-8")):
    if (r["id"], r["answerable"]) in ids:
        print(f"pool5_text   answerable={r['answerable']!s:5s} searches={len(r['searches'])} final={r['final']!r} correct={r['correct']}")
