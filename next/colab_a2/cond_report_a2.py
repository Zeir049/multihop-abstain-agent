"""After one condition of an A2 T4 session (next/docs/a2_t4_plan.md sections 5-6): cost/context line, per-call
context check (counted input + max_tokens <= 8192 for every call) and signature check. Prints no scores.
Usage: python cond_report_a2.py <run.jsonl> <COND> <n_expected>
Exit 2 if the signature differs from the expected id, a call overflows, or the run is incomplete."""
import json
import sys

SIG = {"E0": "955ebcd3bbd4140d", "E2": "11fc3992c72a5b55", "D": "3f2d605d87ac0be8", "P1FIX": "50aba2909e0245f4"}
NUM_CTX = 8192
run, cond, n_exp = sys.argv[1], sys.argv[2], int(sys.argv[3])
s = json.load(open(run.replace(".jsonl", "_summary.json"), encoding="utf-8"))
calls = [json.loads(l) for l in open(run.replace(".jsonl", "_calls.jsonl"), encoding="utf-8")]
over_calls = sum(c["counted"] + c["max_tokens"] > NUM_CTX for c in calls)
max_need = max((c["counted"] + c["max_tokens"] for c in calls), default=0)
n_rows = sum(1 for _ in open(run, encoding="utf-8"))
sig_ok = s["signature_id"] == SIG[cond] and s["signature_ids_in_trace"] == [SIG[cond]]
c, cx = s["cost"], s["context"]
rep = {"cond": cond, "items": s["n_items"], "rows": n_rows, "calls/item": round(c["mean_calls"], 2),
       "s/item": round(c["sum_latency_s"] / max(1, s["n_items"]), 2), "sum_latency_min": round(c["sum_latency_s"] / 60, 1),
       "peak_vram_gb": round(s["peak_vram_gb"], 2), "items_over_limit": cx["items_over_limit"],
       "max_input_plus_max_output(items)": cx["max_input_plus_max_output"], "calls_logged": len(calls),
       "calls_over_8192": over_calls, "max_counted_plus_max_tokens(calls)": max_need, "resumed_from": s["resumed_from"],
       "signature_id": s["signature_id"], "signature_ok": sig_ok}
print(json.dumps(rep, ensure_ascii=False))
bad = []
if not sig_ok:
    bad.append(f"signature {s['signature_id']} {s['signature_ids_in_trace']} != {SIG[cond]}")
if over_calls or cx["items_over_limit"]:
    bad.append(f"context overflow: {over_calls} call(s), {cx['items_over_limit']} item(s) over {NUM_CTX} -- this session is not used")
if s["n_items"] != n_exp or n_rows != n_exp:
    bad.append(f"incomplete: {s['n_items']} items, {n_rows} rows, expected {n_exp}")
if bad:
    print("STOP:", "; ".join(bad))
    sys.exit(2)
