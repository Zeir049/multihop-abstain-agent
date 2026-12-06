"""Confirmation judgment (docs/confirm_plan.md, option A). Written and tested on dev4 BEFORE conf1 was opened.
Only E2 vs E0 is judged. D and P1FIX are report-only (accuracy/cost/paired vs E0 come from analyze_extract.py).

Criteria (all must hold for "확증 통과"):
  primary  : pair-bootstrap 95% lower bound of overall correct (E2 - E0) > -M, M = 12 items
  tokens   : output tokens per item (all calls) of E2 at least 30% below E0
  time     : latency per item of E2 at least 20% below E0
  safety   : unanswerable correct drop (E0 - E2, point estimate) <= M
Bootstrap of the overall difference is identical to analyze_extract.paired (pair ids sorted, random.Random(0),
10000 resamples, percentiles 249/9749). Reduction ratios (tokens, time): same resampling scheme, seed 1, reported only.
Env: XITEMS (items.jsonl), XPFX (run prefix), XR (runs dir), XOUT (output dir). This script never writes "채택"."""
import json
import os
import random
import statistics as st
import sys

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import score_item  # noqa: E402

M = 12
TOK_MIN, TIME_MIN = 0.30, 0.20
SIG = {"E0": "955ebcd3bbd4140d", "E2": "11fc3992c72a5b55", "D": "3f2d605d87ac0be8", "P1FIX": "50aba2909e0245f4"}
R = os.environ.get("XR", "/root/vtool/next/runs")
PFX = os.environ.get("XPFX", "dev4_")
OUT = os.environ.get("XOUT", "/root/vtool/next/docs")
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open(os.environ.get("XITEMS", "/root/vtool/next/dev4/items.jsonl"), encoding="utf-8"))}
ids = sorted({k[0] for k in by})
U = [k for k in by if not k[1]]


def load(c):
    rows = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{R}/{PFX}{c}.jsonl", encoding="utf-8"))}
    summ = json.load(open(f"{R}/{PFX}{c}_summary.json", encoding="utf-8"))
    return rows, summ


checks = {}
runs = {}
for c in SIG:
    if not os.path.exists(f"{R}/{PFX}{c}_summary.json"):
        checks[c] = "missing"
        continue
    rows, summ = load(c)
    runs[c] = rows
    checks[c] = {"n_items": len(rows), "complete": set(rows) == set(by), "signature_ok": summ["signature_id"] == SIG[c]
                 and summ["signature_ids_in_trace"] == [SIG[c]], "items_over_8192": summ["context"]["items_over_limit"],
                 "max_input_plus_max_output": summ["context"]["max_input_plus_max_output"], "resumed_from": summ["resumed_from"]}
for c in ("E0", "E2"):
    ok = isinstance(checks.get(c), dict) and checks[c]["complete"] and checks[c]["signature_ok"] and checks[c]["items_over_8192"] == 0
    if not ok:
        print(json.dumps(checks, indent=1))
        sys.exit(f"STOP: {c} run incomplete or not matching the plan; no judgment made")

e0, e2 = runs["E0"], runs["E2"]
em0 = {k: score_item(e0[k]["pred"], by[k])["em"] for k in by}
em2 = {k: score_item(e2[k]["pred"], by[k])["em"] for k in by}

# primary: identical to analyze_extract.paired("overall")
rng = random.Random(0)
per_pair = {i: sum(em2[(i, t)] - em0[(i, t)] for t in (True, False)) for i in ids}
diffs = sorted(sum(per_pair[rng.choice(ids)] for _ in ids) for _ in range(10000))
d_all = sum(em2.values()) - sum(em0.values())
lo, hi = diffs[249], diffs[9749]


def ratio_ci(field, seed=1):
    a = {i: sum(e2[(i, t)][field] for t in (True, False)) for i in ids}
    b = {i: sum(e0[(i, t)][field] for t in (True, False)) for i in ids}
    rng = random.Random(seed)
    red = []
    for _ in range(10000):
        s = [rng.choice(ids) for _ in ids]
        red.append(1 - sum(a[i] for i in s) / sum(b[i] for i in s))
    red.sort()
    return 1 - sum(a.values()) / sum(b.values()), [red[249], red[9749]]


tok_red, tok_ci = ratio_ci("gtok")
time_red, time_ci = ratio_ci("latency_s")
un_drop = sum(em0[k] for k in U) - sum(em2[k] for k in U)

crit = {"primary_lower_bound_gt_-12": lo > -M, "tokens_reduction_ge_30pct": tok_red >= TOK_MIN,
        "time_reduction_ge_20pct": time_red >= TIME_MIN, "unanswerable_drop_le_12": un_drop <= M}
if crit["primary_lower_bound_gt_-12"]:
    if not (crit["tokens_reduction_ge_30pct"] and crit["time_reduction_ge_20pct"]):
        label = "확증 실패: 비용 이득이 확인되지 않음"
    elif not crit["unanswerable_drop_le_12"]:
        label = "확증 실패: 답할 수 없음 하락"
    else:
        label = "확증 통과"
elif hi < 0:
    label = "확증 실패: E2가 E0보다 낮음"
else:
    label = "확증 실패: 결론 없음(검정력 부족 가능)"

res = {"set": PFX, "margin_items": M, "checks": checks,
       "primary": {"E0_overall": sum(em0.values()), "E2_overall": sum(em2.values()), "diff": d_all, "ci95": [lo, hi],
                   "E2_higher": sum(em2[k] > em0[k] for k in by), "E2_lower": sum(em2[k] < em0[k] for k in by)},
       "tokens": {"E0_per_item": sum(r["gtok"] for r in e0.values()) / len(e0), "E2_per_item": sum(r["gtok"] for r in e2.values()) / len(e2),
                  "reduction": round(tok_red, 4), "reduction_ci95": [round(x, 4) for x in tok_ci]},
       "time": {"E0_mean_s": st.mean(r["latency_s"] for r in e0.values()), "E2_mean_s": st.mean(r["latency_s"] for r in e2.values()),
                "E0_median_s": st.median(r["latency_s"] for r in e0.values()), "E2_median_s": st.median(r["latency_s"] for r in e2.values()),
                "E0_total_min": sum(r["latency_s"] for r in e0.values()) / 60, "E2_total_min": sum(r["latency_s"] for r in e2.values()) / 60,
                "reduction": round(time_red, 4), "reduction_ci95": [round(x, 4) for x in time_ci]},
       "unanswerable": {"E0": sum(em0[k] for k in U), "E2": sum(em2[k] for k in U), "drop": un_drop},
       "criteria": crit, "result": label}
print(json.dumps(res, ensure_ascii=False, indent=1))
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(f"{OUT}/confirm_judgment.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
