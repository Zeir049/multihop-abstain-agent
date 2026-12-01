"""Post-hoc (after the evaluation set was scored): D without the reader call, recomputed from D's existing records.
Definitions written before computing: docs/dlite_posthoc_2026-12-01.md. M stays D; L1/L2 are reported as post-hoc results only.
No model call. Reads run records, never writes them.

  L1: reader replaced by the last step's answer (trace.steps[-1].answer); "NONE" -> abstain; then the final chain check as is.
  L2: as L1, but when the last step's answer is "NONE" the reader's answer (final_check.reader_pred, else pred) is used.
  Early-abstained items are identical to D in both.

Final chain check: same logic as port/m_graph.py final_check (lines 168-179), with agent/m_proto.py mentions().
Self-check first: the check recomputed with the reader's answer must reproduce the recorded final_check (bridges, passed) and
D's recorded prediction on every item; otherwise the script stops.
Cost: per-item call segments are cut from _calls.jsonl in run-file order (sequential runs) and verified against each item's
ptok/gtok; the reader call is the max_tokens=32 line. Time: not measurable (no per-call times) -> least-squares ESTIMATE.

Usage: python analyze_dlite.py [T4_DIR]     (prints the tables; module globals RES / DEV3 / EV are used by make_submission.py)"""
import json
import os
import random
import sys
from math import comb
from statistics import mean

sys.path.insert(0, "/root/vtool/agent")
sys.path.insert(0, "/root/vtool/eval")
from common import SearchTool, load_split  # noqa: E402
from m_proto import mentions  # noqa: E402
from scoring_v2 import is_abstain, score_item  # noqa: E402

ROOT = "/root/vtool"
T4_DIR = os.environ.get("DLITE_T4") or (sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else f"{ROOT}/t4_eval_runs")
ORDERS = ("o0", "o41", "o42")
VARS = ("D", "L1", "L2")


class SelfCheckError(RuntimeError):
    pass


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


# ---------------- final chain check (m_graph.py final_check, recomputed) ----------------
def bridges_of(tr):
    plan = tr.get("plan") or []
    last = plan[-1]["depends_on"] if plan else []
    ans = {s["n"]: s.get("answer") for s in tr["steps"]}
    return [ans[j] for j in last if ans.get(j) not in (None, "NONE")]


def chain_ok(P, retrieved, pred, bridges):
    texts = [P[i]["title"] + " " + P[i]["paragraph_text"] for i in retrieved]
    return any(mentions(t, pred, by_part=True) and all(mentions(t, b, by_part=True) for b in bridges) for t in texts)


# ---------------- one D run -> D / L1 / L2 predictions and costs ----------------
def analyze_run(prefix, split, label, strict_cost=True):
    """prefix: run path without suffix (e.g. .../eval_o0_D). split: directory for load_split."""
    items, pools = load_split(split)
    tool = SearchTool(pools)                               # same pool loading as run_port.py
    item_by = {(i["id"], i["answerable"]): i for i in items}
    recs = jl(f"{prefix}_trace.jsonl")
    plain = {(r["id"], r["answerable"]): r for r in jl(f"{prefix}.jsonl")}
    keys = [(r["id"], r["answerable"]) for r in recs]
    if len(set(keys)) != len(keys) or set(keys) != set(item_by) or set(plain) != set(keys):
        raise SelfCheckError(f"{label}: item sets differ")

    # --- self-check: recompute the recorded final check from the reader's answer ---
    chk = {"items": len(recs), "early": 0, "reader": 0, "with_fc": 0, "fc_match": 0, "no_fc_no_bridge": 0, "pred_match": 0}
    bad = []
    for r in recs:
        k = (r["id"], r["answerable"])
        tr = r["trace"]
        if plain[k]["pred"] != r["pred"]:
            bad.append((k, "run file and trace file disagree on pred"))
        if "early_abstain_at" in tr:
            chk["early"] += 1
            chk["pred_match"] += r["pred"] == "unanswerable"
            continue
        chk["reader"] += 1
        P = tool.pools[item_by[k]["pool_id"]]["paragraphs"]
        br, fc = bridges_of(tr), tr.get("final_check")
        if fc is None:
            if br:
                bad.append((k, f"no final_check recorded but bridges recomputed: {br}"))
            else:
                chk["no_fc_no_bridge"] += 1
                chk["pred_match"] += 1      # nothing to recompute: D's pred is the reader's output
            continue
        chk["with_fc"] += 1
        ok = chain_ok(P, r["retrieved"], fc["reader_pred"], br)
        if br == fc["bridges"] and ok == fc["passed"]:
            chk["fc_match"] += 1
        else:
            bad.append((k, f"recomputed bridges={br} passed={ok} vs recorded bridges={fc['bridges']} passed={fc['passed']}"))
        exp = fc["reader_pred"] if ok else "unanswerable"
        if exp == r["pred"]:
            chk["pred_match"] += 1
        else:
            bad.append((k, f"D pred {r['pred']!r} != recomputed {exp!r}"))
    if bad:
        raise SelfCheckError(f"{label}: self-check failed on {len(bad)} items, first: {bad[:3]}")

    # --- call segments (sequential run: calls file is in run-file order) ---
    calls = jl(f"{prefix}_calls.jsonl")
    order = [(r["id"], r["answerable"]) for r in jl(f"{prefix}.jsonl")]
    rec_by = {(r["id"], r["answerable"]): r for r in recs}
    seg, i, seg_bad = {}, 0, []
    for k in order:
        r = rec_by[k]
        s = calls[i:i + r["calls"]]
        i += r["calls"]
        reached = "early_abstain_at" not in r["trace"]
        rd = [c for c in s if c["max_tokens"] == 32]
        if (sum(c["reported"] for c in s) != r["ptok"] or sum(c["gen"] for c in s) != r["gtok"] or len(s) != r["calls"]
                or len(rd) != (1 if reached else 0) or (reached and s[-1]["max_tokens"] != 32)):
            seg_bad.append(k)
        seg[k] = s
    n32 = sum(c["max_tokens"] == 32 for c in calls)
    cost_chk = {"calls_lines": len(calls), "consumed": i, "reader_lines": n32, "reader_items": chk["reader"], "segments_bad": len(seg_bad)}
    cost_ok = not (i != len(calls) or n32 != chk["reader"] or seg_bad)
    if not cost_ok and strict_cost:
        raise SelfCheckError(f"{label}: call segmentation failed {cost_chk}, first bad {seg_bad[:3]}")
    # non-strict (dev3 repeat runs only): a resumed run whose calls file covers only part of the items -> accuracy only

    # --- time model (ESTIMATE): latency ~ a*calls + b*ptok + c*gtok, no intercept, least squares over this run's items ---
    X = [(r["calls"], r["ptok"], r["gtok"]) for r in recs]
    y = [float(r.get("latency_s") or 0) for r in recs]
    XtX = [[sum(x[a] * x[b] for x in X) for b in range(3)] for a in range(3)]
    Xty = [sum(x[a] * t for x, t in zip(X, y)) for a in range(3)]
    coef = solve3(XtX, Xty)
    fit = [sum(c * v for c, v in zip(coef, x)) for x in X]
    ym = mean(y)
    r2 = 1 - sum((a - b) ** 2 for a, b in zip(y, fit)) / sum((a - ym) ** 2 for a in y)

    # --- variants ---
    out = {v: {} for v in VARS}
    used_reader_L2 = 0
    for r in recs:
        k = (r["id"], r["answerable"])
        tr = r["trace"]
        base = {"pred": r["pred"], "calls": r["calls"], "ptok": r["ptok"], "gtok": r["gtok"], "s": float(r.get("latency_s") or 0),
                "ctx": r["ctx_need_max"]}
        out["D"][k] = base
        if "early_abstain_at" in tr:
            out["L1"][k] = out["L2"][k] = base
            continue
        P = tool.pools[item_by[k]["pool_id"]]["paragraphs"]
        br, fc = bridges_of(tr), tr.get("final_check")
        reader_ans = fc["reader_pred"] if fc else r["pred"]
        last = tr["steps"][-1].get("answer") or "NONE"
        if cost_ok:
            rc = seg[k][-1]                                # the reader call (verified above)
            rest = seg[k][:-1]
            dropped = {"pred": None, "calls": r["calls"] - 1, "ptok": r["ptok"] - rc["reported"], "gtok": r["gtok"] - rc["gen"],
                       "s": base["s"] - (coef[0] + coef[1] * rc["reported"] + coef[2] * rc["gen"]),
                       "ctx": max((c["counted"] + c["max_tokens"] for c in rest), default=0)}
        else:
            dropped = {"pred": None, "calls": float("nan"), "ptok": float("nan"), "gtok": float("nan"), "s": float("nan"), "ctx": -1}

        def final(c):
            if c == "NONE":
                return "unanswerable"
            return c if (not br or chain_ok(P, r["retrieved"], c, br)) else "unanswerable"

        out["L1"][k] = {**dropped, "pred": final(last)}
        if last == "NONE":
            used_reader_L2 += 1
            out["L2"][k] = {**base, "pred": final(reader_ans)}
        else:
            out["L2"][k] = {**dropped, "pred": final(last)}
    info = {"check": chk, "cost_check": {**cost_chk, "cost_ok": cost_ok}, "coef": coef, "r2": r2, "L2_reader_items": used_reader_L2,
            "last_none": used_reader_L2}
    return out, info


def solve3(A, b):
    M = [row[:] + [v] for row, v in zip(A, b)]
    for c in range(3):
        p = max(range(c, 3), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        for i in range(3):
            if i != c:
                f = M[i][c] / M[c][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[c])]
    return [M[i][3] / M[i][i] for i in range(3)]


# ---------------- metrics and paired comparison (same as analyze_eval.py / analyze_ablations.py) ----------------
def metrics(p, by):
    ids = sorted({k[0] for k in by})
    e = {k: score_item(p[k]["pred"], by[k])["em"] for k in by}
    A = [k for k in by if k[1]]
    U = [k for k in by if not k[1]]
    n = len(p)
    return {"overall": sum(e.values()), "answerable": sum(e[k] for k in A), "unanswerable": sum(e[k] for k in U),
            "false_abstain": sum(is_abstain(p[k]["pred"]) for k in A),
            "pair_joint": sum(e[(i, True)] == 1 and e[(i, False)] == 1 for i in ids),
            "calls": sum(x["calls"] for x in p.values()) / n, "ptok": sum(x["ptok"] for x in p.values()) / n,
            "gtok": sum(x["gtok"] for x in p.values()) / n, "s": sum(x["s"] for x in p.values()) / n,
            "ctx": max(x["ctx"] for x in p.values())}


def compare(d, v, by, seed):
    """v - D (positive = variant higher). Sign test on items, paired bootstrap over question ids (10,000)."""
    ids = sorted({k[0] for k in by})
    A = [k for k in by if k[1]]
    U = [k for k in by if not k[1]]
    ed = {k: score_item(d[k]["pred"], by[k])["em"] for k in by}
    ev = {k: score_item(v[k]["pred"], by[k])["em"] for k in by}
    w = sum(ev[k] > ed[k] for k in by); l = sum(ev[k] < ed[k] for k in by)
    aw = sum(ev[k] > ed[k] for k in A); al = sum(ev[k] < ed[k] for k in A)
    uw = sum(ev[k] > ed[k] for k in U); ul = sum(ev[k] < ed[k] for k in U)
    rng = random.Random(seed)
    diffs = sorted(sum(ev[(i, t)] - ed[(i, t)] for i in (rng.choice(ids) for _ in ids) for t in (True, False)) for _ in range(10000))
    changed = sum(v[k]["pred"] != d[k]["pred"] for k in by)
    return {"d": sum(ev.values()) - sum(ed.values()), "lo": diffs[249], "hi": diffs[9749], "w": w, "l": l, "p": p_two(w, l),
            "ad": aw - al, "ap": p_two(aw, al), "ud": uw - ul, "up": p_two(uw, ul), "changed": changed}


# ---------------- run everything ----------------
EV_BY = {(i["id"], i["answerable"]): i for i in jl(f"{ROOT}/eval/eval_set/items.jsonl")}
D3_BY = {(i["id"], i["answerable"]): i for i in jl(f"{ROOT}/dev3/items.jsonl")}

RES = {}   # (set, run) -> {"vars": {D/L1/L2: metrics}, "cmp": {L1/L2: compare}, "info": info}
DEV3 = {}
for tag in ("D", "D_rep", "Dconfirm"):
    pre = f"{ROOT}/port/runs/dev3full_local_{tag}"
    if not os.path.exists(f"{pre}_calls.jsonl"):
        continue
    out, info = analyze_run(pre, f"{ROOT}/dev3", f"dev3 {tag}", strict_cost=(tag == "D"))
    DEV3[tag] = {"vars": {v: metrics(out[v], D3_BY) for v in VARS}, "cmp": {v: compare(out["D"], out[v], D3_BY, 0) for v in ("L1", "L2")},
                 "info": info, "out": out}

EV = {}    # platform -> order -> same structure
for plat, d in (("local", f"{ROOT}/port/runs"), ("t4", T4_DIR)):
    if not all(os.path.exists(f"{d}/eval_{o}_D_calls.jsonl") for o in ORDERS):
        continue
    EV[plat] = {}
    for j, o in enumerate(ORDERS):
        out, info = analyze_run(f"{d}/eval_{o}_D", f"{ROOT}/eval/orders/{o}", f"eval {plat} {o}")
        EV[plat][o] = {"vars": {v: metrics(out[v], EV_BY) for v in VARS},
                       "cmp": {v: compare(out["D"], out[v], EV_BY, j) for v in ("L1", "L2")}, "info": info}


def ev_mean(plat, v, k):
    return mean(EV[plat][o]["vars"][v][k] for o in ORDERS)


def p1fix_cost(d, prefix_fmt, by, orders):
    """P1-fix accuracy and cost from its run files, for ratios (same computation as make_submission.cost)."""
    rows = []
    for o in orders:
        rs = jl(prefix_fmt.format(o=o))
        p = {(r["id"], r["answerable"]): {"pred": r["pred"], "calls": r["calls"], "ptok": r["ptok"], "gtok": r["gtok"],
                                         "s": float(r.get("latency_s") or 0), "ctx": r["ctx_need_max"]} for r in rs}
        rows.append(metrics(p, by))
    return {k: mean(r[k] for r in rows) for k in ("overall", "answerable", "unanswerable", "false_abstain", "pair_joint", "calls", "ptok", "gtok", "s")}


P1 = {"dev3": p1fix_cost(None, f"{ROOT}/port/runs/dev3full_local_P1FIX.jsonl", D3_BY, ("-",))}
for plat, d in (("local", f"{ROOT}/port/runs"), ("t4", T4_DIR)):
    if plat in EV and all(os.path.exists(f"{d}/eval_{o}_P1FIX.jsonl") for o in ORDERS):
        P1[plat] = p1fix_cost(None, d + "/eval_{o}_P1FIX.jsonl", EV_BY, ORDERS)


def report():
    o = []
    P = o.append
    KS = ("overall", "answerable", "unanswerable", "false_abstain", "pair_joint")
    P("== self-check: final chain check recomputed from the reader's answer vs the record")
    for tag, x in DEV3.items():
        P(f"dev3 {tag:9s} {x['info']['check']} | cost {x['info']['cost_check']}")
    for plat in EV:
        for od in ORDERS:
            x = EV[plat][od]
            P(f"eval {plat:5s} {od:4s} {x['info']['check']} | cost {x['info']['cost_check']}")
    P("\n== dev3 Ollama 600 items (scoring v2). v - D: overall [95% bootstrap, seed 0], sign test p | answerable | unanswerable")
    for tag, x in DEV3.items():
        for v in VARS:
            m = x["vars"][v]
            line = (f"{tag:9s} {v:3s} " + " / ".join(f"{m[k]:.0f}" for k in KS) +
                    f" | calls {m['calls']:.2f} in {m['ptok']:.0f} out {m['gtok']:.0f} s {m['s']:.2f}{' (est.)' if v != 'D' else ''} maxctx {m['ctx']}")
            if v != "D":
                c = x["cmp"][v]
                line += (f" | {v}-D {c['d']:+.0f} [{c['lo']:+.0f}, {c['hi']:+.0f}] (higher {c['w']}, lower {c['l']}, p={c['p']:.2g})"
                         f" ans {c['ad']:+d} (p={c['ap']:.2g}) unans {c['ud']:+d} (p={c['up']:.2g}) changed preds {c['changed']}")
            P(line)
        i = x["info"]
        P(f"{tag:9s} last step NONE (L2 uses reader) {i['L2_reader_items']} | time model a={i['coef'][0]:.3f}s/call "
          f"b={1000 * i['coef'][1]:.3f}ms/in-tok c={1000 * i['coef'][2]:.2f}ms/out-tok R2={i['r2']:.3f}")
    P(f"P1-fix dev3: " + " / ".join(f"{P1['dev3'][k]:.0f}" for k in KS) + f" | calls {P1['dev3']['calls']:.2f} s {P1['dev3']['s']:.2f}")
    for plat in EV:
        P(f"\n== evaluation set, {plat}, per order (scoring v2). v - D per order (seed o0=0, o41=1, o42=2)")
        for od in ORDERS:
            x = EV[plat][od]
            for v in VARS:
                m = x["vars"][v]
                line = (f"{od:4s} {v:3s} " + " / ".join(f"{m[k]:.0f}" for k in KS) +
                        f" | calls {m['calls']:.2f} in {m['ptok']:.0f} out {m['gtok']:.0f} s {m['s']:.2f}{' (est.)' if v != 'D' else ''} maxctx {m['ctx']}")
                if v != "D":
                    c = x["cmp"][v]
                    line += (f" | {v}-D {c['d']:+.0f} [{c['lo']:+.0f}, {c['hi']:+.0f}] (higher {c['w']}, lower {c['l']}, p={c['p']:.2g})"
                             f" ans {c['ad']:+d} (p={c['ap']:.2g}) unans {c['ud']:+d} (p={c['up']:.2g}) changed {c['changed']}")
                P(line)
            i = x["info"]
            P(f"     last NONE {i['L2_reader_items']} | time model a={i['coef'][0]:.3f} b={1000 * i['coef'][1]:.3f}ms c={1000 * i['coef'][2]:.2f}ms R2={i['r2']:.3f}")
        P(f"-- {plat}: mean over the three orders")
        for v in VARS:
            P(f"{v:3s} " + " | ".join(f"{k} {ev_mean(plat, v, k):.1f}" for k in KS) +
              f" | calls {ev_mean(plat, v, 'calls'):.2f} in {ev_mean(plat, v, 'ptok'):.0f} out {ev_mean(plat, v, 'gtok'):.0f}"
              f" s {ev_mean(plat, v, 's'):.2f}{' (est.)' if v != 'D' else ''}"
              + ("" if v == "D" else f" | {v}-D mean {mean(EV[plat][od]['cmp'][v]['d'] for od in ORDERS):+.1f} "
                 f"[range {min(EV[plat][od]['cmp'][v]['d'] for od in ORDERS):+.0f}, {max(EV[plat][od]['cmp'][v]['d'] for od in ORDERS):+.0f}],"
                 f" smallest p {min(EV[plat][od]['cmp'][v]['p'] for od in ORDERS):.2g}"))
        if plat in P1:
            q = P1[plat]
            P("P1-fix " + " | ".join(f"{k} {q[k]:.1f}" for k in KS) + f" | calls {q['calls']:.2f} in {q['ptok']:.0f} out {q['gtok']:.0f} s {q['s']:.2f}")
    return "\n".join(o)


if __name__ == "__main__":
    print(report())
