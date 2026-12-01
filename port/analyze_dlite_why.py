"""Post hoc, cause check for docs/dlite_posthoc_2026-12-01.md §6 (rule and prediction written there before computing).
dev3 Ollama D records (D, D_rep, Dconfirm): items that reached the reader and had the final chain check applied.
2x2 per answerability: last step's answer passes the check (recomputed, same logic as m_graph.py final_check) x
reader's answer passes (recorded final_check.passed). Last-step "NONE" items are counted separately.
Prediction: on unanswerable items, (step pass, reader fail) > (step fail, reader pass), sign test p < 0.05 on D,
same direction on D_rep and Dconfirm. No model call; reads records only.
Usage: python analyze_dlite_why.py   (module global WHY is used by make_submission.py)"""
import json
import sys
from math import comb

sys.path.insert(0, "/root/vtool/agent")
sys.path.insert(0, "/root/vtool/eval")
from common import SearchTool, load_split  # noqa: E402
from m_proto import mentions  # noqa: E402
from scoring_v2 import score_item  # noqa: E402

ROOT = "/root/vtool"


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def bridges_of(tr):
    plan = tr.get("plan") or []
    last = plan[-1]["depends_on"] if plan else []
    ans = {s["n"]: s.get("answer") for s in tr["steps"]}
    return [ans[j] for j in last if ans.get(j) not in (None, "NONE")]


def chain_ok(P, retrieved, pred, bridges):
    texts = [P[i]["title"] + " " + P[i]["paragraph_text"] for i in retrieved]
    return any(mentions(t, pred, by_part=True) and all(mentions(t, b, by_part=True) for b in bridges) for t in texts)


items, pools = load_split(f"{ROOT}/dev3")
tool = SearchTool(pools)
by = {(i["id"], i["answerable"]): i for i in items}

WHY = {}
for tag in ("D", "D_rep", "Dconfirm"):
    recs = [json.loads(l) for l in open(f"{ROOT}/port/runs/dev3full_local_{tag}_trace.jsonl", encoding="utf-8")]
    res = {a: {"pp": 0, "pf": 0, "fp": 0, "ff": 0, "none": 0} for a in (True, False)}   # key: step pass/fail, reader pass/fail
    loss_cell, loss_total = 0, 0
    for r in recs:
        k = (r["id"], r["answerable"])
        tr = r["trace"]
        fc = tr.get("final_check")
        if "early_abstain_at" in tr or fc is None:
            continue
        P = tool.pools[by[k]["pool_id"]]["paragraphs"]
        br = bridges_of(tr)
        assert br == fc["bridges"] and chain_ok(P, r["retrieved"], fc["reader_pred"], br) == fc["passed"], k   # same self-check as §5.1
        last = tr["steps"][-1].get("answer") or "NONE"
        if last == "NONE":
            res[r["answerable"]]["none"] += 1
            continue
        s_ok, r_ok = chain_ok(P, r["retrieved"], last, br), fc["passed"]
        cell = ("p" if s_ok else "f") + ("p" if r_ok else "f")
        res[r["answerable"]][cell] += 1
        # L1 worse than D on an unanswerable item: D correct (abstained), L1 answered
        if not r["answerable"]:
            l1 = last if s_ok else "unanswerable"
            if score_item(r["pred"], by[k])["em"] > score_item(l1, by[k])["em"]:
                loss_total += 1
                loss_cell += cell == "pf"
    u = res[False]
    WHY[tag] = {"cells": res, "p_un": p_two(u["pf"], u["fp"]), "p_ans": p_two(res[True]["pf"], res[True]["fp"]),
                "loss_total": loss_total, "loss_in_pf": loss_cell}

if __name__ == "__main__":
    for tag, w in WHY.items():
        for a, lab in ((False, "unanswerable"), (True, "answerable")):
            c = w["cells"][a]
            n = c["pp"] + c["pf"] + c["fp"] + c["ff"]
            print(f"{tag:9s} {lab:12s} n={n:3d} | step pass & reader pass {c['pp']:3d} | step pass & reader FAIL {c['pf']:3d} | "
                  f"step FAIL & reader pass {c['fp']:3d} | both fail {c['ff']:3d} | last step NONE (excluded) {c['none']}"
                  f" | sign test pf vs fp p={w['p_un'] if not a else w['p_ans']:.2g}")
        print(f"{tag:9s} unanswerable items where L1 < D (D abstained correctly, L1 answered; final check applied, last step not NONE): "
              f"{w['loss_total']}, of which in (step pass, reader fail): {w['loss_in_pf']}")
    d = WHY["D"]
    holds = d["p_un"] < 0.05 and all(WHY[t]["cells"][False]["pf"] > WHY[t]["cells"][False]["fp"] for t in WHY)
    print(f"\nprediction (§6.3): unanswerable pf > fp with p < 0.05 on D and same direction on D_rep, Dconfirm -> {'HOLDS' if holds else 'NOT SUPPORTED'}")
