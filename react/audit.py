"""Audit the pilot outputs: EM harshness, malformed finals, design/eval leakage."""

import json
import os

D = os.path.expanduser("~/vtool/react/results")
for c in ["text", "text_soft", "text_noabs", "tool", "tool_noabs", "fullctx_strict", "fullctx_noabs"]:
    R = [json.loads(l) for l in open(os.path.join(D, c + ".jsonl"), encoding="utf-8")]
    a = [r for r in R if r["answerable"]]
    near = [r for r in a if not r["correct"] and r["f1"] >= 0.5]
    bad = [r for r in R if r["final"].lower().startswith(("thought", "action", "<tool_call>")) or not r["final"].strip()]
    print(f"{c:15s} EM {sum(r['correct'] for r in a):2d}/30, wrong-by-EM but F1>=0.5: {len(near):2d} "
          f"{[(r['final'][:30], r['answer'][:30]) for r in near[:3]]} | malformed finals {len(bad)} {[r['final'][:40] for r in bad[:2]]}")
