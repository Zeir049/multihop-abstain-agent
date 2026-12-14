"""Analysis of the A2 reproduction run on Colab T4 (plan: next/docs/a2_t4_plan.md section 10). Report only, no judgment.
Scoring: eval/scoring_v2.py (frozen, imported). Paired comparisons as next/scripts/confirm_judge.py and
next/scripts/analyze_extract.py: exact two-sided sign test on items that flip; pair bootstrap 95% interval
(300 pair ids resampled with replacement, 10,000 times, random.Random(0), sorted values 249 and 9749).
Missing or incomplete T4 runs are reported as missing and skipped.

Env: XITEMS (items.jsonl, default next/conf1), XT4 (T4 runs dir, default next/runs_t4), XLOC (local runs dir,
default next/runs), XPFX (default conf1_), XOUT (output json, default next/docs/a2_t4_results.json).
Usage: python analyze_a2_t4.py"""
import glob
import json
import os
import random
import re
import statistics as st
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

NUM_CTX = 8192
CONDS = ["P1FIX", "E2", "D", "E0"]
SIG = {"E0": "955ebcd3bbd4140d", "E2": "11fc3992c72a5b55", "D": "3f2d605d87ac0be8", "P1FIX": "50aba2909e0245f4"}
ITEMS = os.environ.get("XITEMS", "/root/vtool/next/conf1/items.jsonl")
T4 = os.environ.get("XT4", "/root/vtool/next/runs_t4")
LOC = os.environ.get("XLOC", "/root/vtool/next/runs")
PFX = os.environ.get("XPFX", "conf1_")
OUT = os.environ.get("XOUT", "/root/vtool/next/docs/a2_t4_results.json")

by = {(i["id"], i["answerable"]): i for i in map(json.loads, open(ITEMS, encoding="utf-8"))}
ids = sorted({k[0] for k in by})
A = [k for k in by if k[1]]
U = [k for k in by if not k[1]]
N = len(by)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def resume_rows(run_path):
    """Row indices that are the first item after a resume point (session_rules §4): taken from the
    resume_points_*.txt files (wc -l output written before every run call) for this run file."""
    name = os.path.basename(run_path)
    pts = set()
    for f in glob.glob(os.path.join(os.path.dirname(run_path), "resume_points_*.txt")):
        for line in open(f, encoding="utf-8"):
            m = re.match(r"\s*(\d+)\s+(\S+)$", line)
            if m and os.path.basename(m.group(2)) == name:
                pts.add(int(m.group(1)))
    return sorted(p for p in pts if 0 < p < N)


def load(d, c):
    p = f"{d}/{PFX}{c}.jsonl"
    if not os.path.exists(p) or not os.path.exists(p.replace(".jsonl", "_summary.json")):
        return None
    rows = jl(p)
    rec = {(r["id"], r["answerable"]): r for r in rows}
    if set(rec) != set(by) or len(rows) != N:
        return {"incomplete": f"{len(rows)} rows / {len(rec)} distinct of {N}"}
    summ = json.load(open(p.replace(".jsonl", "_summary.json"), encoding="utf-8"))
    calls = jl(p.replace(".jsonl", "_calls.jsonl")) if os.path.exists(p.replace(".jsonl", "_calls.jsonl")) else []
    trace = {(t["id"], t["answerable"]): t for t in jl(p.replace(".jsonl", "_trace.jsonl"))}
    return {"rows": rows, "rec": rec, "summ": summ, "calls": calls, "trace": trace, "path": p}


def em_of(rec):
    return {k: score_item(rec[k]["pred"], by[k])["em"] for k in by}


def table(r):
    rec, rows, summ, calls = r["rec"], r["rows"], r["summ"], r["calls"]
    em = em_of(rec)
    skip = resume_rows(r["path"])
    lat_all = [float(x["latency_s"]) for x in rows]
    lat = [v for i, v in enumerate(lat_all) if i not in set(skip)]
    return {
        "overall": sum(em.values()), "answerable": sum(em[k] for k in A), "unanswerable": sum(em[k] for k in U),
        "false_abstain": sum(is_abstain(rec[k]["pred"]) for k in A),
        "pair_joint": sum(em[(i, True)] == 1 and em[(i, False)] == 1 for i in ids),
        "s_per_item_mean": st.mean(lat), "s_per_item_median": st.median(lat),
        "time_rows_excluded_after_resume": skip,
        "calls_per_item": st.mean(x["calls"] for x in rows),
        "in_tok_per_item": st.mean(x["ptok"] for x in rows), "out_tok_per_item": st.mean(x["gtok"] for x in rows),
        "max_input_plus_max_output_items": max(x["ctx_need_max"] for x in rows),
        "max_input_counted_calls": max((c["counted"] for c in calls), default=None),
        "max_counted_plus_max_tokens_calls": max((c["counted"] + c["max_tokens"] for c in calls), default=None),
        "calls_logged": len(calls), "calls_in_rows": sum(x["calls"] for x in rows),
        "calls_over_8192": sum(c["counted"] + c["max_tokens"] > NUM_CTX for c in calls),
        "items_over_8192": sum(x["ctx_need_max"] > NUM_CTX for x in rows),
        "peak_vram_gb": max(float(x.get("peak_vram_gb") or 0) for x in rows),
        "signature_id": summ["signature_id"], "signature_ids_in_trace": summ["signature_ids_in_trace"],
        "signature_ok": summ["signature_id"] == SIG[summ["cond"]] and summ["signature_ids_in_trace"] == [SIG[summ["cond"]]],
        "total_min_sum_latency": sum(lat_all) / 60, "wall_min_last_call": summ["wall_s"] / 60, "resumed_from": summ["resumed_from"],
    }


def paired(a, b, seed=0):
    """a = E2, b = the other condition. Differences a - b (same scheme as analyze_extract.paired)."""
    ea, eb = em_of(a), em_of(b)
    fa = {k: float(is_abstain(a[k]["pred"])) for k in A}
    fb = {k: float(is_abstain(b[k]["pred"])) for k in A}
    out = {}
    for name, keys, va, vb in [("overall", list(by), ea, eb), ("answerable", A, ea, eb), ("unanswerable", U, ea, eb),
                               ("false_abstain", A, fa, fb)]:
        ks = set(keys)
        up = sum(va[k] > vb[k] for k in ks)
        dn = sum(va[k] < vb[k] for k in ks)
        rng = random.Random(seed)
        per_pair = {i: sum(va[(i, t)] - vb[(i, t)] for t in (True, False) if (i, t) in ks) for i in ids}
        diffs = sorted(sum(per_pair[rng.choice(ids)] for _ in ids) for _ in range(10000))
        out[name] = {"diff": sum(va[k] for k in ks) - sum(vb[k] for k in ks), "ci95": [diffs[249], diffs[9749]],
                     "E2_higher": up, "E2_lower": dn, "p_sign": p_two(up, dn)}
    out["identical_pred"] = sum(a[k]["pred"] == b[k]["pred"] for k in by)
    return out


def internals(r):
    """Extraction internals of E0/E2 (as analyze_extract.extract_stats)."""
    tr = r["trace"]
    steps = [s for t in tr.values() for s in t["trace"]["steps"] if "x_attempts" in s]
    att = [x for s in steps for x in s["x_attempts"]]
    return {"extract_calls": len(att), "hit_max_calls": sum(bool(x["hit_max"]) for x in att),
            "parse_fail_and_hit_max": sum((not x["parsed"]) and bool(x["hit_max"]) for x in att),
            "parse_fail_calls": sum(not x["parsed"] for x in att),
            "none_answer_steps": sum(s["answer"] == "NONE" for s in steps),
            "early_abstain_items": sum(t["trace"].get("early_abstain_at") is not None for t in tr.values())}


def sign(x):
    return (x > 0) - (x < 0)


res = {"items": ITEMS, "t4_dir": T4, "local_dir": LOC, "status": {}, "table": {"t4": {}, "local": {}},
       "paired": {"t4": {}, "local": {}}, "local_vs_t4": {}, "e2_internals": {}, "sentence": {}, "direction_changes": []}
R = {"t4": {}, "local": {}}
for where, d in (("t4", T4), ("local", LOC)):
    for c in CONDS:
        r = load(d, c)
        if r is None:
            res["status"][f"{where}_{c}"] = "missing"
        elif "incomplete" in r:
            res["status"][f"{where}_{c}"] = "incomplete: " + r["incomplete"]
        else:
            res["status"][f"{where}_{c}"] = "ok"
            R[where][c] = r
            res["table"][where][c] = table(r)

for where in ("t4", "local"):
    if "E2" in R[where]:
        for c in ("P1FIX", "D", "E0"):
            if c in R[where]:
                res["paired"][where][f"E2_vs_{c}"] = paired(R[where]["E2"]["rec"], R[where][c]["rec"])
        for c in ("E2", "E0"):
            if c in R[where]:
                res["e2_internals"].setdefault(c, {})[where] = internals(R[where][c])

for c in CONDS:
    if c in R["t4"] and c in R["local"]:
        a, b = R["t4"][c]["rec"], R["local"][c]["rec"]
        ta, tb = res["table"]["t4"][c], res["table"]["local"][c]
        res["local_vs_t4"][c] = {"identical_pred": sum(a[k]["pred"] == b[k]["pred"] for k in by),
                                 "identical_calls": sum(a[k]["calls"] == b[k]["calls"] for k in by),
                                 "identical_out_tok": sum(a[k]["gtok"] == b[k]["gtok"] for k in by),
                                 "score_diff_t4_minus_local": {m: ta[m] - tb[m] for m in
                                                               ("overall", "answerable", "unanswerable", "false_abstain", "pair_joint")},
                                 "time_ratio_t4_over_local": ta["s_per_item_mean"] / tb["s_per_item_mean"],
                                 "paired_t4_minus_local": paired(a, b)}

for where in ("t4", "local"):
    t = res["table"][where]
    if "E2" in t and "P1FIX" in t:
        e, p = t["E2"], t["P1FIX"]
        d, k, tt, v = int(round(e["overall"] - p["overall"])),e["calls_per_item"] / p["calls_per_item"], \
            e["s_per_item_mean"] / p["s_per_item_mean"], e["peak_vram_gb"]
        res["sentence"][where] = {"acc_diff": d, "calls_x": k, "time_x": tt, "peak_vram_gb": v,
                                  "text": f"사후 결과, conf1, 평가 세트 아님: P1 대비 정확도 {d:+d}/600, 호출 수 ×{k:.2f}, "
                                          f"추론 시간 ×{tt:.2f}, 최대 VRAM {v:.1f} GB"}

# (바) direction changes between local and T4 (reported, whatever they are)
for name, pt in res["paired"]["t4"].items():
    pl = res["paired"]["local"].get(name)
    if not pl:
        continue
    for m in ("overall", "answerable", "unanswerable", "false_abstain"):
        if sign(pt[m]["diff"]) != sign(pl[m]["diff"]):
            res["direction_changes"].append({"what": f"{name} {m} (E2 - other)", "local": pl[m]["diff"], "t4": pt[m]["diff"]})
        lo_t, lo_l = pt[m]["ci95"][0] > 0 or pt[m]["ci95"][1] < 0, pl[m]["ci95"][0] > 0 or pl[m]["ci95"][1] < 0
        if lo_t != lo_l:
            res["direction_changes"].append({"what": f"{name} {m}: interval excludes 0 in one place only",
                                             "local_ci95": pl[m]["ci95"], "t4_ci95": pt[m]["ci95"]})
tl, tt4 = res["table"]["local"], res["table"]["t4"]
for c in CONDS:
    if c != "E2" and c in tt4 and "E2" in tt4 and c in tl and "E2" in tl:
        for m, lab in (("s_per_item_mean", "time"), ("calls_per_item", "calls"), ("out_tok_per_item", "output tokens")):
            rl, rt = tl["E2"][m] / tl[c][m], tt4["E2"][m] / tt4[c][m]
            if sign(rl - 1) != sign(rt - 1):
                res["direction_changes"].append({"what": f"E2/{c} {lab} ratio crosses 1", "local": rl, "t4": rt})
order_l = sorted((c for c in CONDS if c in tt4 and c in tl), key=lambda c: tl[c]["s_per_item_mean"])
order_t = sorted(order_l, key=lambda c: tt4[c]["s_per_item_mean"])
if order_l != order_t:
    res["direction_changes"].append({"what": "order of conditions by s/item differs", "local": order_l, "t4": order_t})

json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ("status", "sentence", "direction_changes")}, ensure_ascii=False, indent=1))
print("wrote", OUT)
