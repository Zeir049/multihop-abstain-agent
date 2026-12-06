"""Analysis of the extract-shortening experiment on dev4 (plan: next/docs/extract_short_plan.md). Report only.
Scoring v2 (frozen eval/scoring_v2.py). Paired comparison as port/analyze_dev3full.py: exact two-sided sign test on
items that flip, pair bootstrap (300 pair ids resampled, 10000 times, seed 0) 95% interval.
Usage: python analyze_extract.py [COND ...]   (default: E0 E1 E2 E0rep; missing runs are skipped)"""
import json
import os
import random
import statistics as st
import sys
from collections import Counter
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

R = os.environ.get("XR", "/root/vtool/next/runs")
OUT = os.environ.get("XOUT", "/root/vtool/next/docs")
PFX = os.environ.get("XPFX", "dev4_")
CONDS = sys.argv[1:] or ["E0", "E1", "E2", "E0rep", "P1FIX", "D", "E2b"]
POSTHOC = {"P1FIX", "D", "E2b"}   # added after the first run (plan section 9)
EXTRACT_MAX = {"E0": 200, "E0rep": 200, "E1": 96, "E2": 48}
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open(os.environ.get("XITEMS", "/root/vtool/next/dev4/items.jsonl"), encoding="utf-8"))}
ids = sorted({k[0] for k in by})
A = [k for k in by if k[1]]
U = [k for k in by if not k[1]]
load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def em_of(pr):
    return {k: score_item(pr[k], by[k])["em"] for k in by}


def acc(pr):
    em = em_of(pr)
    ansf = sum(score_item(pr[(i, True)], by[(i, True)])["f1"] for i in ids
               if not is_abstain(pr[(i, True)]) and is_abstain(pr[(i, False)]))
    out = {"overall": sum(em.values()), "answerable": sum(em[k] for k in A), "unanswerable": sum(em[k] for k in U),
           "false_abstain": sum(is_abstain(pr[k]) for k in A),
           "pair_joint": sum(em[(i, True)] == 1 and em[(i, False)] == 1 for i in ids),
           "AnSf": round(100 * ansf / len(ids), 2), "empty_pred": sum(pr[k].strip() == "" for k in by)}
    for h in (2, 3, 4):
        out[f"hop{h}_ans"] = sum(em[k] for k in A if by[k]["hop"] == h)
        out[f"hop{h}_unans"] = sum(em[k] for k in U if by[k]["hop"] == h)
        out[f"hop{h}_all"] = out[f"hop{h}_ans"] + out[f"hop{h}_unans"]
    return {k: (int(v) if isinstance(v, float) and v.is_integer() and k != "AnSf" else v) for k, v in out.items()}


def paired(a, b, seed=0):
    """a = variant, b = reference (E0). Differences a - b."""
    ea, eb = em_of(a), em_of(b)
    fa = {k: float(is_abstain(a[k])) for k in A}
    fb = {k: float(is_abstain(b[k])) for k in A}
    rows = {}
    for name, keys, va, vb in [("overall", list(by), ea, eb), ("answerable", A, ea, eb), ("unanswerable", U, ea, eb),
                               ("false_abstain", A, fa, fb)]:
        ks = set(keys)
        up = sum(va[k] > vb[k] for k in ks)
        dn = sum(va[k] < vb[k] for k in ks)
        rng = random.Random(seed)
        per_pair = {i: sum(va[(i, t)] - vb[(i, t)] for t in (True, False) if (i, t) in ks) for i in ids}
        diffs = sorted(sum(per_pair[rng.choice(ids)] for _ in ids) for _ in range(10000))
        rows[name] = {"diff": sum(va[k] for k in ks) - sum(vb[k] for k in ks), "ci95": [diffs[249], diffs[9749]],
                      "variant_higher": up, "variant_lower": dn, "p_sign": round(p_two(up, dn), 4)}
    rows["identical_pred"] = sum(a[k] == b[k] for k in by)
    return rows


def extract_stats(tr, calls, ref_tr=None):
    steps = [s for t in tr.values() for s in t["trace"]["steps"] if "x_attempts" in s]
    att = [x for s in steps for x in s["x_attempts"]]
    first = [s["x_attempts"][0] for s in steps]
    non_none_first = [x for x in first if not x.get("none")]
    n_items = len(tr)
    ex = {
        "extract_steps": len(steps), "extract_calls": len(att),
        "extract_calls_per_item": len(att) / n_items,
        "extract_gtok_per_item": sum(x["gtok"] for x in att) / n_items,
        "extract_ptok_per_item": sum(x["ptok"] for x in att) / n_items,
        "extract_sec_per_item": sum(x["sec"] for x in att) / n_items,
        "extract_gtok_per_call": st.mean(x["gtok"] for x in att) if att else 0,
        "extract_gtok_per_call_median": st.median(x["gtok"] for x in att) if att else 0,
        "extract_sec_per_call": st.mean(x["sec"] for x in att) if att else 0,
        "first_attempt_fmt_pass_excl_none": (sum(bool(x.get("fmt")) for x in non_none_first) / len(non_none_first)) if non_none_first else None,
        "step_fmt_ok_final": sum(bool(s["format_ok"]) for s in steps) / len(steps),
        "step_fmt_ok_final_excl_none": (lambda ss: sum(bool(s["format_ok"]) for s in ss) / len(ss))([s for s in steps if s["answer"] != "NONE"]),
        "retry_rate": sum(len(s["x_attempts"]) == 2 for s in steps) / len(steps),
        "parse_fail_calls": sum(not x["parsed"] for x in att),
        "parse_fail_first_attempt": sum(not x["parsed"] for x in first),
        "parse_fail_and_hit_max": sum((not x["parsed"]) and x["hit_max"] for x in att),
        "hit_max_calls": sum(x["hit_max"] for x in att),
        "steps_final_parse_fail": sum(not s["x_attempts"][-1]["parsed"] for s in steps),
        "none_answer_steps": sum(s["answer"] == "NONE" for s in steps),
        "early_abstain_items": sum(t["trace"].get("early_abstain_at") is not None for t in tr.values()),
        "final_check_overrode": sum((t["trace"].get("final_check") or {}).get("passed") is False for t in tr.values()),
        "reader_items": sum(t["trace"].get("reader") == "cot" for t in tr.values()),
        "mean_steps_planned": st.mean(len(t["trace"]["plan"]) for t in tr.values()),
    }
    qw = [x["quote_words"] for x in att if "quote_words" in x]
    if qw:
        ex.update({"quote_words_mean": st.mean(qw), "quote_words_median": st.median(qw),
                   "quote_over_12_words": sum(q > 12 for q in qw) / len(qw)})
    # per-node output tokens from the call log (max_tokens identifies the node: plan 300, reader 600, extract otherwise)
    node = Counter()
    for c in calls:
        kind = {300: "plan", 600: "reader"}.get(c["max_tokens"], "extract")
        node[kind + "_gtok"] += c["gen"]
        node[kind + "_ptok"] += c["counted"]
        node[kind + "_calls"] += 1
    ex["per_node_per_item"] = {k: v / n_items for k, v in sorted(node.items())}
    if ref_tr is not None:     # step answers vs E0 at the same (item, step n) with the same sub-question
        same = tot = s1_same = s1_tot = 0
        for k, t in tr.items():
            rs = {s["n"]: s for s in ref_tr[k]["trace"]["steps"] if "answer" in s}
            for s in t["trace"]["steps"]:
                r = rs.get(s["n"])
                if "answer" not in s or r is None or r["q"] != s["q"]:
                    continue
                eq = s["answer"].strip().lower() == r["answer"].strip().lower()
                tot += 1
                same += eq
                if s["n"] == 1:
                    s1_tot += 1
                    s1_same += eq
        ex["step_answer_same_as_E0"] = {"same": same, "compared": tot, "rate": same / tot if tot else None,
                                        "step1_same": s1_same, "step1_compared": s1_tot}
        ex["early_abstain_same_as_E0"] = sum((t["trace"].get("early_abstain_at") is None) == (ref_tr[k]["trace"].get("early_abstain_at") is None)
                                             for k, t in tr.items())
    return ex


res = {"conds": {}, "paired_vs_E0": {}}
P, TR = {}, {}
for c in CONDS:
    f = f"{R}/{PFX}{c}.jsonl"
    if not os.path.exists(f):
        continue
    runs = load(f)
    if len(runs) != len(by):
        print(f"{c}: incomplete ({len(runs)}/{len(by)}), skipped")
        continue
    P[c] = {k: r["pred"] for k, r in runs.items()}
    TR[c] = load(f"{R}/{PFX}{c}_trace.jsonl")
    calls = [json.loads(l) for l in open(f"{R}/{PFX}{c}_calls.jsonl")]
    summ = json.load(open(f"{R}/{PFX}{c}_summary.json"))
    rr = list(runs.values())
    cost = {"gtok_per_item": st.mean(r["gtok"] for r in rr), "ptok_per_item": st.mean(r["ptok"] for r in rr),
            "calls_per_item": st.mean(r["calls"] for r in rr), "latency_s_per_item": st.mean(r["latency_s"] for r in rr),
            "latency_s_total": sum(r["latency_s"] for r in rr), "latency_s_median": st.median(r["latency_s"] for r in rr)}
    res["conds"][c] = {"accuracy": acc(P[c]), "cost": cost,
                       "extract": (extract_stats(TR[c], calls, TR.get("E0") if c != "E0" else None)
                                   if c not in ("P1FIX", "D") else None),
                       "posthoc": c in POSTHOC,
                       "context": summ["context"], "signature": summ["signature"], "signature_id": summ["signature_id"],
                       "signature_ids_in_trace": summ["signature_ids_in_trace"], "events": summ["events"],
                       "resumed_from": summ["resumed_from"], "compare": summ.get("compare")}

if "E0" in P:
    base = res["conds"]["E0"]
    for c in P:
        if c == "E0":
            continue
        res["paired_vs_E0"][c] = paired(P[c], P["E0"])
    verdict = {}
    for c in ("E1", "E2", "E2b"):
        if c not in P:
            continue
        x = res["conds"][c]
        red = 1 - x["cost"]["gtok_per_item"] / base["cost"]["gtok_per_item"]
        d_all = base["accuracy"]["overall"] - x["accuracy"]["overall"]
        d_un = base["accuracy"]["unanswerable"] - x["accuracy"]["unanswerable"]
        crit = {"1_gtok_reduction>=30%": red >= 0.30, "2_overall_drop<=6": d_all <= 6, "3_unans_drop<=6": d_un <= 6}
        verdict[c] = {"gtok_reduction": round(red, 4), "overall_drop": d_all, "unanswerable_drop": d_un,
                      "criteria": crit, "pass": all(crit.values()), "posthoc": c in POSTHOC}
    passed = [c for c in verdict if verdict[c]["pass"]]
    verdict["candidate"] = min(passed, key=lambda c: res["conds"][c]["cost"]["gtok_per_item"]) if passed else None
    res["verdict"] = verdict
    if "E0rep" in P:
        e0r = res["conds"]["E0rep"]
        res["noise"] = {"identical_pred": sum(P["E0"][k] == P["E0rep"][k] for k in by), "n": len(by),
                        "identical_calls": sum(TR["E0"][k]["calls"] == TR["E0rep"][k]["calls"] for k in by),
                        "identical_gtok": sum(TR["E0"][k]["gtok"] == TR["E0rep"][k]["gtok"] for k in by),
                        "score_diff_rep_minus_E0": {m: e0r["accuracy"][m] - base["accuracy"][m]
                                                    for m in ("overall", "answerable", "unanswerable", "false_abstain", "pair_joint")}}

json.dump(res, open(f"{OUT}/extract_short_results.json", "w"), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
