"""Renders the submission report from the run records (no hand-copied numbers in the body).
  template : docs/report_submission.tmpl.md   ({{key}} = a value computed here, {{TABLE:name}} / {{FIG:name}} = generated blocks)
  output   : docs/report_submission.md, docs/figs/*.svg, port/runs/submission_values_<date>.json
Sources (all read-only):
  local evaluation runs  port/runs/eval_*                 (main result, decided before scoring)
  T4 evaluation runs     T4_DIR/eval_*                    (supplementary; conditions without three run files -> "T4 미실행")
  dev3 official config   port/runs/dev3full_local_*      (confirmation evidence, via analyze_ablations.py)
All T4 sessions are done (2026-12-02); T4_DIR holds every condition, and the T4-beside-local sentences (2026-12-05) assert that.
Usage: python make_submission.py [T4_DIR]"""
import io
import json
import os
import re
import runpy
import sys
from contextlib import redirect_stdout
from statistics import mean

T4_DIR = sys.argv[1] if len(sys.argv) > 1 else "/root/vtool/t4_eval_runs"
ROOT = "/root/vtool"
LOCAL = f"{ROOT}/port/runs"
ORDERS = ("o0", "o41", "o42")
ALL = ["P0", "ABSTAIN", "P1", "P1FIX", "SOFTFIX", "D", "DNOFC", "DNOQENT", "DNOEARLY", "A"]
KO = {"P0": "P0 (질문만)", "ABSTAIN": "전부 기권", "P1": "동결 P1", "P1FIX": "**P1 (= P1-fix)**", "SOFTFIX": "완화 P1",
      "D": "**M (= D)**", "DNOFC": "D − 최종 사슬 검사", "DNOQENT": "D − 질문 속 개체 제외", "DNOEARLY": "D − 조기 기권", "A": "A (판독기만 CoT)"}
NOT_RUN = "T4 미실행"


def analyze(runs_dir, label):
    """Run port/analyze_eval.py on a run folder and return its globals (S, M, CMP, runs, row, ...) and its printed output."""
    os.environ["EVAL_RUNS"], os.environ["EVAL_LABEL"] = runs_dir, label
    sys.argv = ["analyze_eval.py"]
    buf_ = io.StringIO()
    with redirect_stdout(buf_):
        g = runpy.run_path(f"{ROOT}/port/analyze_eval.py")
    del os.environ["EVAL_RUNS"], os.environ["EVAL_LABEL"]
    g["_out"] = buf_.getvalue()
    return g


L = analyze(LOCAL, "local RTX 3060")
T = analyze(T4_DIR, "T4 (Colab), all conditions")
# the report cites port/runs/analyze_eval_t4_2026-12-02.txt as the source of the T4 values: it must be what these records give now
T4_TXT = f"{ROOT}/port/runs/analyze_eval_t4_2026-12-02.txt"
assert T["_out"].strip() == open(T4_TXT, encoding="utf-8").read().strip(), f"{T4_TXT} differs from analyze_eval.py on {T4_DIR}"
by, A, U, row, compare, load = L["by"], L["A"], L["U"], L["row"], L["compare"], L["load"]
LOC_C, T4_C = list(L["NAMES"]), list(T["NAMES"])

sys.argv = ["analyze_ablations.py", "local"]
buf = io.StringIO()
with redirect_stdout(buf):
    G3 = runpy.run_path(f"{ROOT}/port/analyze_ablations.py")
abl_out = buf.getvalue()


def f1(x):
    return f"{x:.1f}"


def sg(x, nd=1):
    return f"{x:+.{nd}f}".replace("-", "−")


def mr(S, c, k, nd=1):
    v = [S[o][c][k] for o in ORDERS]
    s = f"{mean(v):.{nd}f}"
    return s if max(v) == min(v) else f"{s} [{min(v):.0f}–{max(v):.0f}]"


def cost(d, c):
    if c == "DNOFC":
        c = "D"
    rs = [r for o in ORDERS for r in load(f"{d}/eval_{o}_{c}.jsonl").values()]
    sm = [json.load(open(f"{d}/eval_{o}_{c}_summary.json")) for o in ORDERS]
    return {"s": mean(float(r.get("latency_s") or 0) for r in rs), "calls": mean(r["calls"] for r in rs),
            "ptok": mean(r["ptok"] for r in rs), "gtok": mean(r["gtok"] for r in rs), "ctx": max(r["ctx_need_max"] for r in rs),
            "vram": max(s.get("peak_vram_gb", 0) for s in sm), "rlc": sum(s["context"].get("calls_reported_lt_counted", 0) for s in sm),
            "over": sum(s["context"].get("items_over_limit", 0) for s in sm)}


CL = {c: cost(LOCAL, c) for c in LOC_C}
CT = {c: cost(T4_DIR, c) for c in T4_C}
V = {}  # every number the body uses

# --- first page: report sentence (T4 first, local in parentheses) ---
for tag, G, C in (("t4", T, CT), ("loc", L, CL)):
    d = G["M"]["D"]["overall"] - G["M"]["P1FIX"]["overall"]
    V[f"{tag}_dacc"] = sg(d)
    V[f"{tag}_dacc_pp"] = sg(100 * d / 150)
    V[f"{tag}_calls_x"] = f"{C['D']['calls'] / C['P1FIX']['calls']:.2f}"
    V[f"{tag}_time_x"] = f"{C['D']['s'] / C['P1FIX']['s']:.2f}"
    V[f"{tag}_vram"] = f"{C['D']['vram']:.2f}"
    V[f"{tag}_D_s"], V[f"{tag}_P_s"] = f"{C['D']['s']:.2f}", f"{C['P1FIX']['s']:.2f}"
    V[f"{tag}_D_calls"], V[f"{tag}_P_calls"] = f"{C['D']['calls']:.2f}", f"{C['P1FIX']['calls']:.2f}"
    V[f"{tag}_D_ctx"], V[f"{tag}_P_ctx"] = str(C["D"]["ctx"]), str(C["P1FIX"]["ctx"])
    for c in G["NAMES"]:
        for k in ("overall", "answerable", "unanswerable", "false_abstain", "pair_joint", "AnSf"):
            V[f"{tag}_{c}_{k}"] = f1(G["M"][c][k])
    checks = [G["M"]["D"]["overall"] > G["M"]["P1FIX"]["overall"], G["M"]["D"]["answerable"] > G["M"]["P1FIX"]["answerable"],
              G["M"]["D"]["pair_joint"] > G["M"]["P1FIX"]["pair_joint"], G["M"]["D"]["false_abstain"] < G["M"]["P1FIX"]["false_abstain"]]
    V[f"{tag}_dir"] = f"{sum(checks)}/4"
    for c in [x for x in G["NAMES"] if x != "D"]:
        ds = [G["CMP"][(c, o)]["d"] for o in ORDERS]
        V[f"{tag}_d_{c}"] = sg(mean(ds))
        V[f"{tag}_drange_{c}"] = f"{sg(min(ds), 0)}~{sg(max(ds), 0)}"
        V[f"{tag}_dans_{c}"] = sg(mean(G["CMP"][(c, o)]["ad"] for o in ORDERS))
        V[f"{tag}_dun_{c}"] = sg(mean(G["CMP"][(c, o)]["ud"] for o in ORDERS))
        V[f"{tag}_minp_{c}"] = f"{min(G['CMP'][(c, o)]['p'] for o in ORDERS):.2g}"
    V[f"{tag}_dfa"] = sg(G["M"]["D"]["false_abstain"] - G["M"]["P1FIX"]["false_abstain"])
    V[f"{tag}_dans"] = sg(G["M"]["D"]["answerable"] - G["M"]["P1FIX"]["answerable"])
V["loc_abs_DNOEARLY"] = f"{abs(mean(L['CMP'][('DNOEARLY', o)]['d'] for o in ORDERS)):.1f}"
V["t4_abs_DNOEARLY"] = f"{abs(mean(T['CMP'][('DNOEARLY', o)]['d'] for o in ORDERS)):.1f}"
# --- 2026-12-05: T4 values beside the sentences that quoted local values only (M stays D; nothing else changes) ---
assert set(T4_C) == set(LOC_C), "the T4-beside-local sentences assume every condition has T4 records"
for tag, C in (("t4", CT), ("loc", CL)):
    for c, x in C.items():
        V[f"{tag}_{c}_calls"], V[f"{tag}_{c}_s"], V[f"{tag}_{c}_ptokc"] = f"{x['calls']:.2f}", f"{x['s']:.2f}", f"{x['ptok']:,.0f}"
V["t4_p_A"] = ", ".join(f"{T['CMP'][('A', o)]['p']:.2g}" for o in ORDERS)
V["t4_dlist_A"] = ", ".join(sg(T["CMP"][("A", o)]["d"], 0) for o in ORDERS)
for G in (L, T):   # A above M in every order on both machines
    assert all(G["CMP"][("A", o)]["d"] < 0 for o in ORDERS), "template says A is above M in every order"
assert all(T["CMP"][("A", o)]["p"] >= 0.05 for o in ORDERS), "template says no order is significant on T4 (A vs M)"
assert min(L["CMP"][("A", o)]["p"] for o in ORDERS) < 0.05, "appendix D.3 says one local order had p < 0.05"
assert abs(mean(L["CMP"][("A", o)]["ad"] for o in ORDERS)) > abs(mean(L["CMP"][("A", o)]["ud"] for o in ORDERS)), \
    "template says the local A gain came from answerable"
# final chain check: local cost (An+Sf higher without it, pair joint equal); on T4 M is higher on both
assert L["M"]["DNOFC"]["AnSf"] > L["M"]["D"]["AnSf"] and V["loc_D_pair_joint"] == V["loc_DNOFC_pair_joint"], "template: local DNOFC cost"
assert T["M"]["D"]["AnSf"] > T["M"]["DNOFC"]["AnSf"] and T["M"]["D"]["pair_joint"] > T["M"]["DNOFC"]["pair_joint"], "template: T4 M higher"
assert all(G["M"]["D"]["overall"] > G["M"]["DNOFC"]["overall"] for G in (L, T)), "template: the final check gains overall on both"
# strongest baseline differs by machine: local soft P1, T4 all-abstain
_base = ("P0", "ABSTAIN", "P1", "P1FIX", "SOFTFIX")
assert max(_base, key=lambda c: L["M"][c]["overall"]) == "SOFTFIX", "template: strongest local baseline is soft P1"
assert max(_base, key=lambda c: T["M"][c]["overall"]) == "ABSTAIN", "template: strongest T4 baseline is all-abstain"
assert CT["DNOEARLY"]["calls"] > CT["D"]["calls"] and CT["DNOEARLY"]["s"] > CT["D"]["s"], "template: early abstain saves calls on T4"
assert all(abs(G["M"]["D"]["unanswerable"] - G["M"]["P1FIX"]["unanswerable"]) < 1 for G in (L, T)), "template: unanswerable about equal"
V["n_t4_conds"] =str(len([c for c in T4_C if c != "DNOFC"]))
PLAIN = {"P0": "P0", "ABSTAIN": "전부 기권", "P1": "동결 P1", "P1FIX": "P1", "SOFTFIX": "완화 P1", "D": "M",
         "DNOQENT": "D − 질문 속 개체 제외", "DNOEARLY": "D − 조기 기권", "A": "A"}
V["t4_cond_list"] = ", ".join(PLAIN[c] for c in ("P0", "ABSTAIN", "P1FIX", "D", "P1", "SOFTFIX", "DNOQENT", "DNOEARLY", "A") if c in T4_C)
miss = [PLAIN[c] for c in ("P1", "SOFTFIX", "DNOQENT", "DNOEARLY", "A") if c not in T4_C]
V["t4_missing_sentence"] = (f"{', '.join(miss)}는 T4에서 돌리지 않았다. 이들의 시간·비용은 로컬 값이다." if miss
                            else "모든 조건을 T4에서도 돌렸다.")
V["t4_unrun_note"] = ' T4에서 돌리지 않은 조건은 "T4 미실행"으로 표시했다.' if miss else ""
V["n_loc_conds"] =str(len([c for c in LOC_C if c != "DNOFC"]))
V["rlc_total"] = str(sum(x["rlc"] for x in list(CL.values()) + list(CT.values())))
V["over_total"] = str(sum(x["over"] for x in list(CL.values()) + list(CT.values())))
V["risk_pairs"] = str(len(L["RISK"]))
V["hop2"], V["hop3"], V["hop4"] = (str(sum(1 for k in A if k[0].startswith(h))) for h in ("2", "3", "4"))
ev = {o: json.load(open(f"{LOCAL}/eval_{o}_D_summary.json"))["events"] for o in ORDERS}
V["qent_fired"] = ", ".join(str(ev[o]["items_with_question_entity_skip"]) for o in ORDERS)
V["qent_same"] = str(min(sum(L["runs"][o]["D"][k]["pred"] == L["runs"][o]["DNOQENT"][k]["pred"] for k in by) for o in ORDERS))
V["empty_P1"] = ", ".join(str(L["S"][o]["P1"]["empty"]) for o in ORDERS)
for c in [x for x in ALL if x != "DNOFC"]:
    V[f"same_{c}"] = str(sum(T["runs"][o][c][k]["pred"] == L["runs"][o][c][k]["pred"] for o in ORDERS for k in by)) if c in T4_C else NOT_RUN

# --- dev3 official configuration (confirmation) ---
r3 = {c: G3["row"](c) for c in ("D", "P1FIX", "SOFTFIX", "ABSTAIN", "P1", "P0", "DNOFC", "DNOQENT", "DNOEARLY", "A")}
for c, r in r3.items():
    V[f"d3_{c}"] = f"{r['overall']:.0f}"
    V[f"d3_{c}_calls"] = f"{r['calls']:.2f}"
    if c != "DNOFC":
        V[f"d3_{c}_s"] = f"{r['s_item']:.2f}"
V["t4_time_x_vs_loc"] = f"{CT['D']['s'] / CL['D']['s']:.1f}"
V["d3_D_ans"], V["d3_P1FIX_ans"] = f"{r3['D']['answerable']:.0f}", f"{r3['P1FIX']['answerable']:.0f}"
V["d3_D_fa"], V["d3_P1FIX_fa"] = str(r3["D"]["false_abstain"]), str(r3["P1FIX"]["false_abstain"])
PAIR = {}
for line in abl_out.splitlines():
    m = re.match(r"D vs (.+?)\s+overall\s+([+-]\d+) \[([+-]\d+), ([+-]\d+)\] \(D better (\d+), worse (\d+), p=([^)]+)\)"
                 r".*answerable ([+-]\d+) \(p=([^)]+)\).*unanswerable ([+-]\d+)", line)
    if m:
        PAIR[m.group(1).strip()] = m.groups()[1:]
NM3 = {"DNOFC": "D - final chain check", "DNOQENT": "D - question-entity exclusion", "DNOEARLY": "D - early abstain",
       "A": "A (CoT reader)", "SOFTFIX": "soft P1-fix", "P1FIX": "P1-fix", "P0": "P0", "ABSTAIN": "ABSTAIN", "P1": "frozen P1"}
for c, n in NM3.items():
    d, lo, hi, w, l, p, a, ap, u = PAIR[n]
    V[f"d3p_{c}"] = f"{sg(int(d), 0)} [{sg(int(lo), 0)}, {sg(int(hi), 0)}]"
    V[f"d3p_{c}_p"] = p
    V[f"d3p_{c}_ans"], V[f"d3p_{c}_ansp"], V[f"d3p_{c}_un"] = sg(int(a), 0), ap, sg(int(u), 0)
# H1 / H2 on dev3 (sign tests, same as the confirmation analysis)
em3, runs3, p_two, isab = G3["em"], G3["runs"], G3["p_two"], G3["is_abstain"]
A3 = G3["A"]
fw = sum(not isab(runs3["D"][k]["pred"]) and isab(runs3["P1FIX"][k]["pred"]) for k in A3)
fl = sum(isab(runs3["D"][k]["pred"]) and not isab(runs3["P1FIX"][k]["pred"]) for k in A3)
aw = sum(em3["D"][k] > em3["P1FIX"][k] for k in A3); al = sum(em3["D"][k] < em3["P1FIX"][k] for k in A3)
V["d3_h1_p"], V["d3_h2_p"] = f"{p_two(fw, fl):.2g}", f"{p_two(aw, al):.2g}"
# repeat runs on dev3: D x3, P1-fix x2
by3 = G3["by"]
L3 = lambda p: {(r["id"], r["answerable"]): r["pred"] for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
P3 = "/root/vtool/port/runs/dev3full_local_"
DR = [L3(f"{P3}D.jsonl"), L3(f"{P3}D_rep.jsonl"), L3(f"{P3}Dconfirm.jsonl")]
sc = G3["score_item"]
V["d3_D_runs"] = " / ".join(f"{sum(sc(r[k], by3[k])['em'] for k in by3):.0f}" for r in DR)
agr = [sum(DR[i][k] == DR[j][k] for k in by3) for i, j in ((0, 1), (0, 2), (1, 2))]
V["d3_D_agree"] = f"{min(agr)}~{max(agr)}/600 ({100 * min(agr) / 600:.1f}~{100 * max(agr) / 600:.1f}%)"
PR = [L3(f"{P3}P1FIX.jsonl"), L3(f"{P3}P1FIX_rep.jsonl")]
pa = sum(PR[0][k] == PR[1][k] for k in by3)
V["d3_P_agree"] = f"{pa}/600 ({100 * pa / 600:.1f}%)"
V["d3_P_runs"] = " / ".join(f"{sum(sc(r[k], by3[k])['em'] for k in by3):.0f}" for r in PR)
V["d3_D_change"] = f"{100 * (600 - max(agr)) / 600:.1f}~{100 * (600 - min(agr)) / 600:.1f}"
V["d3_P_change"] = f"{100 * (600 - pa) / 600:.1f}"

# --- A (post hoc, 2026-12-01): first-page row and report sentence. T4 values as soon as T4_DIR holds the three A runs,
#     local values marked "T4 미실행" until then. M stays D. ---
A_T4 = "A" in T4_C
for tag, G, C in (("t4", T, CT), ("loc", L, CL)):
    if "A" in G["NAMES"]:
        d = G["M"]["A"]["overall"] - G["M"]["P1FIX"]["overall"]
        V[f"{tag}_A_dacc"], V[f"{tag}_A_dacc_pp"] = sg(d), sg(100 * d / 150)
        V[f"{tag}_A_calls_x"] = f"{C['A']['calls'] / C['P1FIX']['calls']:.2f}"
        V[f"{tag}_A_time_x"] = f"{C['A']['s'] / C['P1FIX']['s']:.2f}"
_loc_A = (f"정확도 {V['loc_A_dacc']}/150 ({V['loc_A_dacc_pp']}%p), 호출 수 ×{V['loc_A_calls_x']}, 추론 시간 ×{V['loc_A_time_x']}")
if A_T4:
    V["A_report"] = (f"> A (M의 판독기만 CoT로 교체, **사후 결과**, T4 값): P1 대비 정확도 **{V['t4_A_dacc']}/150 ({V['t4_A_dacc_pp']}%p)**, "
                     f"호출 수 **×{V['t4_A_calls_x']}**, 추론 시간 **×{V['t4_A_time_x']}**.\n> (로컬 RTX 3060: {_loc_A}.)")
else:
    V["A_report"] = f"> A (M의 판독기만 CoT로 교체, **사후 결과, 로컬 RTX 3060 값, {NOT_RUN}**): P1 대비 {_loc_A}."
V["loc_A_s"], V["loc_A_ptok"], V["loc_D_ptok"] = f"{CL['A']['s']:.2f}", f"{CL['A']['ptok']:,.0f}", f"{CL['D']['ptok']:,.0f}"
assert CL["A"]["s"] > CL["D"]["s"] and CL["A"]["ptok"] > CL["D"]["ptok"], "template says A costs more than D"
# dev3 on the development backend (vLLM AWQ, frozen runs), before the evaluation set: same rule as agent/analyze_A.py
# (A = CoT answer if the rule and the final check pass, else abstain), scoring v1 as pre-registered
sys.path.insert(0, f"{ROOT}/eval")
import scoring as _v1  # noqa: E402
_AW = f"{ROOT}/agent/runs/dev3"
_cot = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{_AW}/cot_gatefree.jsonl", encoding="utf-8"))}
_dw = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{_AW}/m3_research_qent_fc.jsonl", encoding="utf-8"))}
_by3 = {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"{ROOT}/dev3/items.jsonl", encoding="utf-8"))}
V["awq_A"] = f"{sum(_v1.score_item(_cot[k]['pred'] if _cot[k]['rule_pass'] and _cot[k]['fc_pass'] else 'unanswerable', _by3[k])['em'] for k in _by3):.0f}"
V["awq_D"] = f"{sum(_v1.score_item(_dw[k]['pred'], _by3[k])['em'] for k in _by3):.0f}"
assert int(V["awq_A"]) > int(V["awq_D"]) and int(V["d3_A"]) > int(V["d3_D"]), "template says A > D on dev3 in both backends"

# --- post hoc (2026-12-01): D without the reader call, from D's records (port/analyze_dlite.py, docs/dlite_posthoc_2026-12-01.md) ---
os.environ["DLITE_T4"] = T4_DIR
sys.argv = ["analyze_dlite.py"]
with redirect_stdout(io.StringIO()):
    DL = runpy.run_path(f"{ROOT}/port/analyze_dlite.py")      # raises if the self-check fails
del os.environ["DLITE_T4"]
EVD, D3D = DL["EV"], DL["DEV3"]
V["dl_doc"] = "`docs/dlite_posthoc_2026-12-01.md`"
for plat, tag in (("local", "loc"), ("t4", "t4")):
    if plat not in EVD:
        continue
    for v in ("L1", "L2"):
        for k, fmt in (("calls", "{:.2f}"), ("ptok", "{:.0f}"), ("gtok", "{:.0f}"), ("s", "{:.2f}")):
            V[f"dl_{tag}_{v}_{k}"] = fmt.format(DL["ev_mean"](plat, v, k))
        V[f"dl_{tag}_{v}_ptokc"] = f"{DL['ev_mean'](plat, v, 'ptok'):,.0f}"   # with thousands separator, for sentences
        V[f"dl_{tag}_{v}_ctx"] = str(max(EVD[plat][o]["vars"][v]["ctx"] for o in ORDERS))
        ds = [EVD[plat][o]["cmp"][v]["d"] for o in ORDERS]
        V[f"dl_{tag}_{v}_d"] = sg(mean(ds))
    sv = DL["ev_mean"](plat, "D", "s") - DL["ev_mean"](plat, "L1", "s")
    V[f"dl_{tag}_save_s"] = f"{sv:.2f}"
    V[f"dl_{tag}_save_pct"] = f"{100 * sv / DL['ev_mean'](plat, 'D', 's'):.1f}"
# where M's time goes (T4): output tokens. Time model of analyze_dlite (latency ~ a*calls + b*in + c*out, fitted on D's items);
# output-token share of D's time = c * mean(out) / mean(s), per order; node shares of D's output tokens from the calls files
# (max_tokens 300 = plan, 200 = extract, 32 = reader).
if "t4" in EVD:
    _inf = [EVD["t4"][o]["info"] for o in ORDERS]
    _sh = [i["coef"][2] * EVD["t4"][o]["vars"]["D"]["gtok"] / EVD["t4"][o]["vars"]["D"]["s"] for i, o in zip(_inf, ORDERS)]
    V["t4_outtok_time_share"] = f"{100 * min(_sh):.0f}~{100 * max(_sh):.0f}"
    V["t4_call_fixed_s"] = f"{sg(min(i['coef'][0] for i in _inf), 2)}~{sg(max(i['coef'][0] for i in _inf), 2)}"
    _g = {300: 0, 200: 0, 32: 0}
    for o in ORDERS:
        for c in map(json.loads, open(f"{T4_DIR}/eval_{o}_D_calls.jsonl", encoding="utf-8")):
            _g[c["max_tokens"]] += c["gen"]
    _gt = sum(_g.values())
    V["t4_gshare_plan"], V["t4_gshare_extract"], V["t4_gshare_reader"] = (f"{100 * _g[m] / _gt:.0f}" for m in (300, 200, 32))
    V["t4_gtok_x"] = f"{CT['D']['gtok'] / CT['P1FIX']['gtok']:.2f}"
    V["t4_D_gtok"], V["t4_P_gtok"] = f"{CT['D']['gtok']:.0f}", f"{CT['P1FIX']['gtok']:.0f}"
    assert min(_sh) > 0.5 and _g[200] > _g[300] > _g[32], "template says: output tokens dominate time; extract > plan > reader"
_ps = [EVD[p][o]["cmp"][v]["p"] for p in EVD for o in ORDERS for v in ("L1", "L2")]
V["dl_minp_all"] = f"{min(_ps):.2g}"
_ev_d = [mean(EVD[p][o]["cmp"][v]["d"] for o in ORDERS) for p in EVD for v in ("L1", "L2")]
assert min(_ps) > 0.05 and min(_ev_d) < 0 < max(_ev_d), "template says: evaluation set mixed in direction and not significant"
for v in ("L1", "L2"):
    c = D3D["D"]["cmp"][v]
    V[f"dl_d3_{v}"] = f"{sg(c['d'], 0)} [{sg(c['lo'], 0)}, {sg(c['hi'], 0)}]"
    V[f"dl_d3_{v}_p"] = f"{c['p']:.2g}"
    V[f"dl_d3_{v}_un"] = sg(c["ud"], 0)
    V[f"dl_d3_{v}_ans"] = sg(c["ad"], 0)
    V[f"dl_d3_{v}_reps"] = ", ".join(sg(D3D[t]["cmp"][v]["d"], 0) for t in ("D_rep", "Dconfirm") if t in D3D)
    assert all(D3D[t]["cmp"][v]["d"] < 0 for t in D3D), "template says L1/L2 fell on dev3 in every run"
    assert c["ud"] < 0 and abs(c["ud"]) > abs(c["ad"]), "template says the dev3 loss came mainly from unanswerable"

# post hoc cause check (docs/dlite_posthoc_2026-12-01.md §6, port/analyze_dlite_why.py): 2x2 of check pass/fail, step vs reader answer
sys.argv = ["analyze_dlite_why.py"]
with redirect_stdout(io.StringIO()):
    WHY = runpy.run_path(f"{ROOT}/port/analyze_dlite_why.py")["WHY"]
_w = WHY["D"]
V["why_un_pf"], V["why_un_fp"] = str(_w["cells"][False]["pf"]), str(_w["cells"][False]["fp"])
V["why_ans_pf"], V["why_ans_fp"] = str(_w["cells"][True]["pf"]), str(_w["cells"][True]["fp"])
V["why_un_p"] = f"{_w['p_un']:.2g}"
assert _w["p_un"] < 0.05 and all(WHY[t]["cells"][False]["pf"] > WHY[t]["cells"][False]["fp"] for t in WHY), \
    "template says the §6.3 prediction held (unanswerable pf > fp, p < 0.05, same direction in the repeats)"
assert _w["cells"][True]["pf"] > _w["cells"][True]["fp"] and D3D["D"]["cmp"]["L1"]["ad"] <= 1, \
    "template says the same asymmetry on answerable and almost no answerable loss"

# pre-registered power (from the analysis plan; checked against the plan text below)
plan = open(f"{ROOT}/docs/eval_analysis_plan.md", encoding="utf-8").read()
V["pow_h1"], V["pow_h2"] = "0.33", "0.14"
assert "| H1 오기권 감소 | .267 / .143 | +9.2 | **0.33**" in plan and "| H2 답 가능 EM | .133 / .073 | +4.5 | **0.14**" in plan, "power values not in plan"


# ---------------- tables ----------------
def t4cell(c, k, nd=1):
    return mr(T["S"], c, k, nd) if c in T4_C else NOT_RUN


TAB = {}
# first page: P0, P1, M on T4
r = ["| 조건 | 전체 /150 | 답 가능 /75 | 답할 수 없음 /75 | 초/문항 | 호출/문항 | 입력 토큰 | 출력 토큰 | 최대 VRAM (GB) | 최대 컨텍스트 (토큰) |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for c in ("P0", "P1FIX", "D"):
    if c in T4_C:
        x = CT[c]
        r.append(f"| {KO[c]} | {t4cell(c, 'overall')} | {t4cell(c, 'answerable')} | {t4cell(c, 'unanswerable')} | {x['s']:.2f} | "
                 f"{x['calls']:.2f} | {x['ptok']:.0f} | {x['gtok']:.0f} | {x['vram']:.2f} | {x['ctx']} |")
    else:
        r.append(f"| {KO[c]} | " + " | ".join([NOT_RUN] * 9) + " |")
# A (post hoc): joins the T4 table once its T4 runs exist. Until then it goes in a separate local table (P1, M, A) under the
# T4 table, so local and T4 values (e.g. VRAM, which locally includes the Windows display) never share a column.
_lab = "A (M의 판독기만 CoT로 교체), 사후"
if A_T4:
    x = CT["A"]
    r.append(f"| {_lab} | {t4cell('A', 'overall')} | {t4cell('A', 'answerable')} | {t4cell('A', 'unanswerable')} | {x['s']:.2f} | "
             f"{x['calls']:.2f} | {x['ptok']:.0f} | {x['gtok']:.0f} | {x['vram']:.2f} | {x['ctx']} |")
TAB["first"] = "\n".join(r)
if A_T4:
    TAB["first_local"] = ""
else:
    # the template puts this right after the T4 table with no blank line, so an empty block leaves no empty lines
    r = ["", "", f"**로컬 RTX 3060 값 (A는 {NOT_RUN}이라 로컬끼리 비교한다. 같은 평가 세트, 3회 평균 [최소–최대])**", "",
         "| 조건 | 전체 /150 | 답 가능 /75 | 답할 수 없음 /75 | 초/문항 | 호출/문항 | 입력 토큰 | 출력 토큰 | 최대 VRAM (GB) | 최대 컨텍스트 (토큰) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c, lab in (("P1FIX", KO["P1FIX"]), ("D", KO["D"]), ("A", _lab)):
        x = CL[c]
        r.append(f"| {lab} | {mr(L['S'], c, 'overall')} | {mr(L['S'], c, 'answerable')} | {mr(L['S'], c, 'unanswerable')} | {x['s']:.2f} | "
                 f"{x['calls']:.2f} | {x['ptok']:.0f} | {x['gtok']:.0f} | {x['vram']:.2f} | {x['ctx']} |")
    TAB["first_local"] = "\n".join(r)

# accuracy: T4 and local side by side, all conditions
r = ["| 조건 | T4 전체 | T4 답 가능 | T4 답할 수 없음 | 로컬 전체 | 로컬 답 가능 | 로컬 답할 수 없음 | 로컬 오기권 | 로컬 쌍 동시 |",
     "|---|---|---|---|---|---|---|---|---|"]
for c in ALL:
    r.append(f"| {KO[c]} | {t4cell(c, 'overall')} | {t4cell(c, 'answerable')} | {t4cell(c, 'unanswerable')} | "
             f"{mr(L['S'], c, 'overall')} | {mr(L['S'], c, 'answerable')} | {mr(L['S'], c, 'unanswerable')} | "
             f"{mr(L['S'], c, 'false_abstain')} | {mr(L['S'], c, 'pair_joint')} |")
TAB["acc"] = "\n".join(r)

# by type: hop and unanswerable accuracy rate
def bytype(G, c):
    S = G["S"]
    hop = {h: mean(int(S[o][c]["hop_answerable"][h].split("/")[0]) for o in ORDERS) for h in ("2", "3", "4")}
    ans, ab = mean(S[o][c]["answered"] for o in ORDERS), mean(S[o][c]["abstained"] for o in ORDERS)
    return {"hop": hop, "un": mean(S[o][c]["unanswerable"] for o in ORDERS) / 75,
            "acc": (mean(S[o][c]["acc_answered"] for o in ORDERS) / ans) if ans else 0,
            "prec": (mean(S[o][c]["abst_prec"] for o in ORDERS) / ab) if ab else 0}


r = [f"| 조건 | 2홉 답 가능 /{V['hop2']} | 3홉 /{V['hop3']} | 4홉 /{V['hop4']} | 답할 수 없음 정답률 | 답했을 때 정답률 | 기권 정밀도 | "
     "T4: 2홉 / 3홉 / 4홉 / 답할 수 없음 정답률 |", "|---|---|---|---|---|---|---|---|"]
for c in ALL:
    x = bytype(L, c)
    if c in T4_C:
        y = bytype(T, c)
        t4 = f"{y['hop']['2']:.1f} / {y['hop']['3']:.1f} / {y['hop']['4']:.1f} / {y['un']:.1%}"
    else:
        t4 = NOT_RUN
    r.append(f"| {KO[c]} | {x['hop']['2']:.1f} | {x['hop']['3']:.1f} | {x['hop']['4']:.1f} | {x['un']:.1%} | {x['acc']:.1%} | "
             f"{x['prec']:.1%} | {t4} |")
TAB["bytype"] = "\n".join(r)


def pv(p):
    return f"{p:.2g}"


# D vs P1 per order, local and T4
r = ["| 장비 | 지표 | o0 | o41 | o42 | 3회 평균 차이 | 방향 |", "|---|---|---|---|---|---|---|"]
for tag, G in (("로컬 (주)", L), ("T4 (보조)", T)):
    rr = [G["CMP"][("P1FIX", o)] for o in ORDERS]
    M = G["M"]
    r.append(f"| {tag} | 전체 | " + " | ".join(f"{sg(x['d'], 0)} [{sg(x['lo'], 0)}, {sg(x['hi'], 0)}], p={pv(x['p'])}" for x in rr)
             + f" | {sg(M['D']['overall'] - M['P1FIX']['overall'])} | {'M 우위' if M['D']['overall'] > M['P1FIX']['overall'] else '반대'} |")
    r.append(f"| | 답 가능 | " + " | ".join(f"{sg(x['ad'], 0)}, p={pv(x['ap'])}" for x in rr)
             + f" | {sg(M['D']['answerable'] - M['P1FIX']['answerable'])} | {'M 우위' if M['D']['answerable'] > M['P1FIX']['answerable'] else '반대'} |")
    r.append(f"| | 쌍 동시 정답 | " + " | ".join(sg(G['S'][o]['D']['pair_joint'] - G['S'][o]['P1FIX']['pair_joint'], 0) for o in ORDERS)
             + f" | {sg(M['D']['pair_joint'] - M['P1FIX']['pair_joint'])} | {'M 우위' if M['D']['pair_joint'] > M['P1FIX']['pair_joint'] else '반대'} |")
    r.append(f"| | 오기권 (M이 적음 / 많음) | " + " | ".join(f"{x['fa']} / {x['fb']}, p={pv(x['fp'])}" for x in rr)
             + f" | {sg(M['D']['false_abstain'] - M['P1FIX']['false_abstain'])} | {'M 우위' if M['D']['false_abstain'] < M['P1FIX']['false_abstain'] else '반대'} |")
TAB["dir"] = "\n".join(r)

# other baselines vs D
r = ["| M 대 | 로컬 3회 평균 차이 (순서별 범위) | 로컬 답 가능 / 답할 수 없음 | 가장 작은 p | T4 3회 평균 차이 |", "|---|---|---|---|---|"]
for c in ("SOFTFIX", "ABSTAIN", "P1", "P0"):
    t4 = V.get(f"t4_d_{c}", NOT_RUN)
    r.append(f"| {KO[c]} | {V[f'loc_d_{c}']} ({V[f'loc_drange_{c}']}) | {V[f'loc_dans_{c}']} / {V[f'loc_dun_{c}']} | {V[f'loc_minp_{c}']} | {t4} |")
TAB["others"] = "\n".join(r)

# time / cost / memory: T4 first
r = ["| 조건 | T4 초/문항 | T4 호출 | T4 입력 토큰 | T4 출력 토큰 | T4 최대 컨텍스트 | T4 최대 VRAM (GB) | 로컬 초/문항 | 로컬 호출 | 로컬 입력 / 출력 토큰 |",
     "|---|---|---|---|---|---|---|---|---|---|"]
for c in [x for x in ALL if x != "DNOFC"]:
    if c in T4_C:
        x = CT[c]
        t4 = f"{x['s']:.2f} | {x['calls']:.2f} | {x['ptok']:.0f} | {x['gtok']:.0f} | {x['ctx']} | {x['vram']:.2f}"
    else:
        t4 = " | ".join([NOT_RUN] * 6)
    y = CL[c]
    r.append(f"| {KO[c]} | {t4} | {y['s']:.2f} | {y['calls']:.2f} | {y['ptok']:.0f} / {y['gtok']:.0f} |")
# post hoc: D without the reader call, L1 / L2 in one row (times are estimates; same runs as D, so VRAM is D's)
if "t4" in EVD:
    t4 = (f"{V['dl_t4_L1_s']} / {V['dl_t4_L2_s']} (추정) | {V['dl_t4_L1_calls']} / {V['dl_t4_L2_calls']} | "
          f"{V['dl_t4_L1_ptok']} / {V['dl_t4_L2_ptok']} | {V['dl_t4_L1_gtok']} / {V['dl_t4_L2_gtok']} | "
          f"{V['dl_t4_L1_ctx']} / {V['dl_t4_L2_ctx']} | — (M과 같은 실행)")
else:
    t4 = " | ".join([NOT_RUN] * 6)
r.append(f"| 사후 분석: M − 판독 호출 (L1 / L2) | {t4} | {V['dl_loc_L1_s']} / {V['dl_loc_L2_s']} (추정) | "
         f"{V['dl_loc_L1_calls']} / {V['dl_loc_L2_calls']} | {V['dl_loc_L1_ptok']} / {V['dl_loc_L2_ptok']} (입력) · "
         f"{V['dl_loc_L1_gtok']} / {V['dl_loc_L2_gtok']} (출력) |")
TAB["cost"] = "\n".join(r)

# ablation: dev3 (confirmation) and evaluation set (direction)
r = ["| M에서 뺀 것 | dev3 600문항: M 대비 차이 [95%], p | dev3 답 가능 / 답할 수 없음 | 평가 세트 로컬: 3회 평균 차이 (범위) | 로컬 답 가능 / 답할 수 없음 | 로컬 호출/문항 (M "
     + f"{CL['D']['calls']:.2f}) | 평가 세트 T4: 3회 평균 차이 (범위) | T4 답 가능 / 답할 수 없음 | T4 호출/문항 (M {CT['D']['calls']:.2f}) |",
     "|---|---|---|---|---|---|---|---|---|"]
for c, nm in (("DNOEARLY", "조기 기권"), ("DNOFC", "최종 사슬 검사"), ("DNOQENT", "질문 속 개체 제외"), ("A", "(교체) 판독기 → CoT 판독기 = A")):
    calls = f"{CL[c]['calls']:.2f}" if c != "DNOFC" else f"{CL['D']['calls']:.2f} (검사는 LLM 호출 없음)"
    if c in T4_C:
        t4 = f"{V[f't4_d_{c}']} ({V[f't4_drange_{c}']}) | {V[f't4_dans_{c}']} / {V[f't4_dun_{c}']} | {CT[c]['calls']:.2f}"
    else:
        t4 = " | ".join([NOT_RUN] * 3)
    r.append(f"| {nm} | {V[f'd3p_{c}']}, p={V[f'd3p_{c}_p']} | {V[f'd3p_{c}_ans']} / {V[f'd3p_{c}_un']} | {V[f'loc_d_{c}']} ({V[f'loc_drange_{c}']}) | "
             f"{V[f'loc_dans_{c}']} / {V[f'loc_dun_{c}']} | {calls} | {t4} |")
TAB["ablation"] = "\n".join(r)

# dev3 confirmation table
r = ["| 조건 | dev3 전체 /600 | M 대비 차이 [95%] | p |", "|---|---|---|---|"]
r.append(f"| {KO['D']} | {V['d3_D']} | — | — |")
for c in ("SOFTFIX", "ABSTAIN", "P1FIX", "P1", "P0"):
    r.append(f"| {KO[c]} | {V[f'd3_{c}']} | {V[f'd3p_{c}']} | {V[f'd3p_{c}_p']} |")
TAB["dev3"] = "\n".join(r)

# reproducibility
r = ["| 비교 | 같은 예측 | 점수 |", "|---|---|---|"]
r.append(f"| dev3, D 같은 설정 3회 | {V['d3_D_agree']} | {V['d3_D_runs']} /600 |")
r.append(f"| dev3, P1 같은 설정 2회 | {V['d3_P_agree']} | {V['d3_P_runs']} /600 |")
for c in ("D", "P1FIX", "P0", "ABSTAIN", "P1", "SOFTFIX", "DNOQENT", "DNOEARLY", "A"):   # every condition with its own runs
    if c in T4_C:
        r.append(f"| 평가 세트, {KO[c].strip('*')} 로컬 대 T4 | {V[f'same_{c}']}/450 | {V[f'loc_{c}_overall']} 대 {V[f't4_{c}_overall']} /150 (3회 평균) |")
TAB["repro"] = "\n".join(r)

# appendix: the 7 pool-leak-risk pairs excluded (local)
keep = set(L["ids"]) - L["RISK"]
r = [f"| 조건 | 전체 /{2 * len(keep)} (위험 {len(L['RISK'])}쌍 제외, 로컬 3회 평균) | 전체 /150 (제외 전) |", "|---|---|---|"]
for c in ("D", "SOFTFIX", "ABSTAIN", "P1FIX", "P1"):
    r.append(f"| {KO[c]} | {mean(row(L['runs'][o][c], keep=keep)['overall'] for o in ORDERS):.1f} | {V[f'loc_{c}_overall']} |")
TAB["risk"] = "\n".join(r)

# appendix: sections pulled verbatim from the verification record (so the same number check runs on this document)
DRAFT = open(f"{ROOT}/docs/report_draft_2026-11-29.md", encoding="utf-8").read().splitlines()


def draft_section(start, end):
    i = next(n for n, l in enumerate(DRAFT) if l.startswith(start))
    j = next(n for n, l in enumerate(DRAFT) if n > i and l.startswith(end))
    body = DRAFT[i + 1:j]
    text = "\n".join(("#" + l if l.startswith("#") else l) for l in body).strip()
    for old, new in REWRITE + REWRITE_T4:
        if old in text:
            REWRITE_USED[old] = REWRITE_USED.get(old, 0) + text.count(old)
            text = text.replace(old, new)
    return text


# Appendix excerpts (2026-12-01): the verification record numbers its own sections (§6 = ablation, §7 = evaluation set) and keeps
# working-note phrasing ("~라고 쓴다", "쓸 문장:"). In the excerpt only, cross-references are mapped to this report's sections and
# notes are turned into statements. The record itself is unchanged. Each pair must match exactly once and may not drop a number.
REWRITE = [
    ("한 번 실행 (§7) |", "한 번 실행 (본문 §3) |"),
    ("(근거는 §6)", "(근거는 부록 D.3)"),
    ("\"구간은 0을 넘지만 부호 검정은 경계\"라고 쓴다.", "구간은 0을 넘지만 부호 검정은 경계다."),
    ("오기권은 범위로 적는다: P1 214~229 대 D 162.", "오기권은 P1 214~229(범위) 대 D 162다."),
    ("**+23(AWQ)~+46(Ollama)**로 적는다.", "**+23(AWQ)~+46(Ollama)**이다."),
    ("공통 문장: \"P1-fix 대비 D는 두 백엔드 모두에서 답 가능 정답이 더 많다(+18~+25).\" 답할 수 없음은 \"공식 구성(Ollama)에서는 +28로 더 높았지만, 개발 백엔드(AWQ)에서는 차이가 없었다(−2).\"",
     "P1-fix 대비 D는 두 백엔드 모두에서 답 가능 정답이 더 많다(+18~+25). 답할 수 없음은 공식 구성(Ollama)에서는 +28로 더 높았지만, 개발 백엔드(AWQ)에서는 차이가 없었다(−2)."),
    ("쓸 문장: \"같은 설정 반복에서 D가 더 안정적이다.\" 백엔드 변경에서는 D 436, P1-fix 432로 둘 다 약 72%이므로 \"환경 변화 전반에 덜 민감\"은 쓰지 않는다.",
     "같은 설정 반복에서는 D가 더 안정적이다. 백엔드 변경에서는 D 436, P1-fix 432로 둘 다 약 72%이므로, D가 환경 변화 전반에 덜 민감하다고 볼 근거는 없다."),
    ("평가 세트 값(§7 비용 표)으로 적는다. 이전 판의 20쌍 비용 표는 이 둘로 대체해 뺐다.", "평가 세트 값(본문 §4 표)이다."),
    ("\"기여한다\"고 쓰지 않는다. ", ""),
    ("(§7, `eval_results_2026-11-30.md` §4)", "(본문 §3, `eval_results_2026-11-30.md` §4)"),
    ("한쪽만 \"참고 수준\"으로 낮춰 쓰지 않는다.", "따라서 두 근거를 같은 강도로 다룬다."),
    ("동결 코드로 D를 다시 돌려 확인한다. 표의 D 값은 기존 335를 쓴다", "동결 코드로 D를 다시 돌려 확인했다. 표의 D 값은 기존 실행의 335다"),
]
REWRITE_USED = {}
_num = lambda s: sorted(re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"§\s?\d+|부록 D\.\d", "", s)))  # noqa: E731  (section refs excluded)
for _o, _n in REWRITE:
    assert set(_num(_n)) <= set(_num(_o)), f"rewrite adds a number: {_n}"
    _lost = set(_num(_o)) - set(_num(_n))
    assert _lost <= {"20"}, f"rewrite drops numbers {_lost}: {_o}"   # only the note about the old 20-pair cost table

# (2026-12-05) The record's evaluation-set A sentence quotes local values only. Mark them local and add the T4 values, which are
# computed above from the T4 records (never typed). The record's local numbers must equal the recomputed local values and stay as
# they are; every number the rewrite adds comes from V.
_A_OLD = ("**평가 세트 결과는 이 예상보다 컸다:** A 85.7 대 D 78.0, 세 순서 모두 A가 높았다(−5, −8, −10, 한 순서 p=0.021). "
          "이득은 역시 답 가능에서 났다(본문 §3, `eval_results_2026-11-30.md` §4).")
assert (f"A {V['loc_A_overall']} 대 D {V['loc_D_overall']}" in _A_OLD
        and ", ".join(sg(L["CMP"][("A", o)]["d"], 0) for o in ORDERS) in _A_OLD
        and f"p={V['loc_minp_A']}" in _A_OLD), "the record's local A sentence no longer matches the local records"
_A_NEW = (_A_OLD.replace("컸다:** A ", "컸다:** 로컬에서 A ")
          + f" T4에서는 A {V['t4_A_overall']} 대 D {V['t4_D_overall']}, 세 순서 모두 A가 높았지만({V['t4_dlist_A']}), "
          f"유의한 순서는 없었다(순서별 p={V['t4_p_A']}). T4의 차이는 두 유형에 나뉘었다(답 가능 {V['t4_dans_A']}, 답할 수 없음 {V['t4_dun_A']}).")
REWRITE_T4 = [(_A_OLD, _A_NEW)]
for _o, _n in REWRITE_T4:
    assert set(_num(_o)) <= set(_num(_n)), f"T4 rewrite drops a number: {_o}"

# Appendix G states how many values port/check_report_numbers.py recomputes. The counts come from the checker itself (its list of
# checks does not depend on the report it reads), so they cannot drift from the script.
sys.argv = ["check_report_numbers.py", "/dev/null"]
with redirect_stdout(io.StringIO()):
    _CK = runpy.run_path(f"{ROOT}/port/check_report_numbers.py")["results"]
_grp = {}
for _r in _CK:
    _grp[_r[3]] = _grp.get(_r[3], 0) + 1
V["ck_dev3"], V["ck_1201"], V["ck_1205"] = str(_grp["dev3"]), str(_grp["2026-12-01"]), str(_grp["2026-12-05"])
V["ck_total"] = str(len(_CK))
assert len(_CK) == sum(_grp.values()) and set(_grp) == {"dev3", "2026-12-01", "2026-12-05"}


# ---------------- figures (plain SVG, no plotting library) ----------------
def svg_scatter():
    pts = [(CL[c]["s"], L["M"][c]["overall"], c, "local") for c in LOC_C if c != "DNOFC"]
    pts += [(CT[c]["s"], T["M"][c]["overall"], c, "t4") for c in T4_C if c != "DNOFC"]
    W, H, l, rr, t, b = 760, 470, 70, 30, 30, 60
    xmax = max(p[0] for p in pts) * 1.08 + 0.5
    ymin, ymax = 50, 90
    X = lambda x: l + (W - l - rr) * x / xmax  # noqa: E731
    Y = lambda y: t + (H - t - b) * (ymax - y) / (ymax - ymin)  # noqa: E731
    LAB = {"P0": "P0", "ABSTAIN": "전부 기권", "P1": "동결 P1", "P1FIX": "P1", "SOFTFIX": "완화 P1", "D": "M (D)",
           "DNOQENT": "D−질문 속 개체", "DNOEARLY": "D−조기 기권", "A": "A"}
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Malgun Gothic, Noto Sans KR, sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="white"/>']
    for y in range(ymin, ymax + 1, 10):
        s.append(f'<line x1="{l}" y1="{Y(y):.1f}" x2="{W - rr}" y2="{Y(y):.1f}" stroke="#e5e5e5"/>'
                 f'<text x="{l - 8}" y="{Y(y) + 4:.1f}" text-anchor="end" fill="#555">{y}</text>')
    step = 2 if xmax > 8 else 1
    for x in range(0, int(xmax) + 1, step):
        s.append(f'<line x1="{X(x):.1f}" y1="{t}" x2="{X(x):.1f}" y2="{H - b}" stroke="#f0f0f0"/>'
                 f'<text x="{X(x):.1f}" y="{H - b + 18}" text-anchor="middle" fill="#555">{x}</text>')
    s.append(f'<line x1="{l}" y1="{H - b}" x2="{W - rr}" y2="{H - b}" stroke="#333"/><line x1="{l}" y1="{t}" x2="{l}" y2="{H - b}" stroke="#333"/>')
    s.append(f'<text x="{(l + W - rr) / 2}" y="{H - 15}" text-anchor="middle">문항당 추론 시간 (초)</text>')
    s.append(f'<text x="18" y="{(t + H - b) / 2}" text-anchor="middle" transform="rotate(-90 18 {(t + H - b) / 2})">전체 정답 /150 (3회 평균)</text>')
    for x, y, c, kind in pts:
        col = "#c0392b" if c == "D" else "#1f6feb" if c in ("P1FIX", "P1", "SOFTFIX") else "#666"
        if kind == "local":
            s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="6" fill="{col}"/>')
        else:
            s.append(f'<rect x="{X(x) - 6:.1f}" y="{Y(y) - 6:.1f}" width="12" height="12" fill="white" stroke="{col}" stroke-width="2.5"/>')
        # labels: points that coincide get one label or a label below the point
        if c == "ABSTAIN" and kind == "t4":
            continue
        name = LAB[c] + (" (T4)" if kind == "t4" else "") + (" (로컬·T4 같음)" if c == "ABSTAIN" else "")
        dy = -24 if c == "DNOQENT" else -8   # D - qent sits on top of M: stack its label above M's
        if c == "SOFTFIX":                   # soft P1 (local and T4): label right beside its own point, vertically centred,
            s.append(f'<text x="{X(x) + 10:.1f}" y="{Y(y) + 5:.1f}" fill="{col}">{name}</text>')  # clear of M's dot above
            continue
        if c == "P1FIX" and kind == "local":  # soft P1's label sits above-left of local P1: put P1's label below its point
            s.append(f'<text x="{X(x) + 9:.1f}" y="{Y(y) + 20:.1f}" fill="{col}">{name}</text>')
            continue
        # a label that would run past the right edge goes on the left of its point (approx. width: CJK 13 px, other 7.5 px)
        if X(x) + 9 + sum(13 if ord(ch) > 0x2E80 else 7.5 for ch in name) > W - 4:
            s.append(f'<text x="{X(x) - 10:.1f}" y="{Y(y) + dy:.1f}" text-anchor="end" fill="{col}">{name}</text>')
            continue
        s.append(f'<text x="{X(x) + 9:.1f}" y="{Y(y) + dy:.1f}" fill="{col}">{name}</text>')
    s.append(f'<circle cx="{W - 200}" cy="{t + 12}" r="6" fill="#666"/><text x="{W - 188}" y="{t + 16}">로컬 RTX 3060 (주 결과)</text>')
    s.append(f'<rect x="{W - 206}" y="{t + 28}" width="12" height="12" fill="white" stroke="#666" stroke-width="2.5"/><text x="{W - 188}" y="{t + 38}">Colab T4 (보조)</text>')
    s.append("</svg>")
    return "\n".join(s)


def svg_graph():
    """Graph figure. Arrowheads are drawn as polygons (SVG markers are not rendered by every converter);
    edge labels sit in the gaps between boxes on a white background, never on a box or a line."""
    import math
    W, H = 1000, 330
    BH = 56

    def box(x, y, w, t, sub, col="#eef4ff"):
        return (f'<rect x="{x}" y="{y}" width="{w}" height="{BH}" rx="8" fill="{col}" stroke="#335" stroke-width="1.2"/>'
                f'<text x="{x + w / 2}" y="{y + BH / 2 - 3}" text-anchor="middle" font-weight="bold">{t}</text>'
                f'<text x="{x + w / 2}" y="{y + BH / 2 + 15}" text-anchor="middle" font-size="11" fill="#444">{sub}</text>')

    def head(x1, y1, x2, y2):
        a = math.atan2(y2 - y1, x2 - x1)
        p = [(x2, y2), (x2 - 10 * math.cos(a) + 5 * math.sin(a), y2 - 10 * math.sin(a) - 5 * math.cos(a)),
             (x2 - 10 * math.cos(a) - 5 * math.sin(a), y2 - 10 * math.sin(a) + 5 * math.cos(a))]
        return '<polygon points="' + " ".join(f"{u:.1f},{v:.1f}" for u, v in p) + '" fill="#333"/>'

    def label(x, y, t, col="#a33", anchor="middle"):
        w = 11.5 * len(t)
        x0 = x - w / 2 if anchor == "middle" else x
        return (f'<rect x="{x0 - 3:.1f}" y="{y - 12}" width="{w + 6:.1f}" height="16" fill="white"/>'
                f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="11" fill="{col}">{t}</text>')

    def arr(x1, y1, x2, y2):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" stroke-width="1.6"/>' + head(x1, y1, x2, y2)

    Y0 = 60
    xs = {"plan": (20, 120), "search": (210, 160), "extract": (450, 140), "reader": (670, 120), "final": (860, 125)}
    R = lambda k: xs[k][0] + xs[k][1]  # noqa: E731
    mid = Y0 + BH / 2
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Malgun Gothic, Noto Sans KR, sans-serif" font-size="13">',
         f'<rect width="{W}" height="{H}" fill="white"/>',
         box(xs["plan"][0], Y0, xs["plan"][1], "plan", "LLM 1회: 하위 질문"),
         box(xs["search"][0], Y0, xs["search"][1], "search_step", "BM25 검색 + 사슬 검사"),
         box(xs["extract"][0], Y0, xs["extract"][1], "extract", "LLM: 근거·답 추출"),
         box(xs["reader"][0], Y0, xs["reader"][1], "reader", "LLM 1회: 최종 답"),
         box(xs["final"][0], Y0, xs["final"][1], "final_check", "코드: 답·다리 공존"),
         box(210, 200, 160, "research", "다리 개체로 재검색 (도구 1회)", "#fff4e5"),
         box(520, 230, 150, "abstain", "조기 기권 (호출 0)", "#fdecea"),
         # main row
         arr(R("plan"), mid, xs["search"][0], mid),
         arr(R("search"), mid, xs["extract"][0], mid), label((R("search") + xs["extract"][0]) / 2, mid - 8, "이어짐"),
         arr(R("extract"), mid, xs["reader"][0], mid), label((R("extract") + xs["reader"][0]) / 2, mid - 8, "마지막 단계"),
         arr(R("reader"), mid, xs["final"][0], mid),
         # loop back for the remaining steps
         f'<path d="M {xs["extract"][0] + 70} {Y0} C {xs["extract"][0] + 70} {Y0 - 45}, {xs["search"][0] + 80} {Y0 - 45}, {xs["search"][0] + 80} {Y0 - 12}" fill="none" stroke="#333" stroke-width="1.6"/>',
         head(xs["search"][0] + 80, Y0 - 30, xs["search"][0] + 80, Y0),
         label((xs["extract"][0] + 70 + xs["search"][0] + 80) / 2, Y0 - 30, "남은 단계", "#444"),
         # broken chain -> research -> (linked) extract / (still broken) abstain
         arr(xs["search"][0] + 80, Y0 + BH, xs["search"][0] + 80, 200), label(xs["search"][0] + 88, 160, "끊김", anchor="start"),
         arr(370, 215, xs["extract"][0] + 40, Y0 + BH), label(430, 170, "이어짐", anchor="start"),
         arr(370, 240, 520, 258), label(400, 268, "그래도 끊김", anchor="start"),
         # final check outcome
         arr(xs["final"][0] + 62, Y0 + BH, xs["final"][0] + 62, 175),
         f'<text x="{xs["final"][0] + 62}" y="195" text-anchor="middle" font-size="12">통과: 답</text>',
         f'<text x="{xs["final"][0] + 62}" y="213" text-anchor="middle" font-size="12">실패: 기권</text>',
         '<text x="20" y="318" font-size="11" fill="#444">LLM 호출이 있는 노드: plan, extract, reader. 사슬 검사, 재검색, 조기 기권, 최종 검사는 코드다(LLM 호출 0).</text>',
         "</svg>"]
    return "\n".join(s)


os.makedirs(f"{ROOT}/docs/figs", exist_ok=True)
FIG = {"scatter": ("figs/accuracy_vs_time.svg", svg_scatter(), "그림 2. 조건별 전체 정답(3회 평균)과 문항당 추론 시간. 원: 로컬, 네모: T4"),
       "graph": ("figs/d_graph.svg", svg_graph(), "그림 1. 설계 D의 LangGraph 그래프")}
for k, (p, svg, _) in FIG.items():
    open(f"{ROOT}/docs/{p}", "w", encoding="utf-8").write(svg)


# ---------------- worked example (dev3 pair, not the evaluation set) ----------------
def example():
    I = "2hop__128368_704711"
    items = {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"{ROOT}/dev3/items.jsonl", encoding="utf-8"))}
    pools = {p["pool_id"]: p for p in map(json.loads, open(f"{ROOT}/dev3/pools.jsonl", encoding="utf-8"))}
    tr = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{P3}D_trace.jsonl", encoding="utf-8"))}
    out = [f"- 질문 (dev3 `{I}`): \"{items[(I, True)]['question']}\" / 정답 \"{items[(I, True)]['answer']}\"",
           f"- 계획(LLM 1회): " + " → ".join(f"{n + 1}) {s['q']}" for n, s in enumerate(tr[(I, True)]['trace']['plan'])), ""]
    out.append("| 단계 | 답 가능 쪽 | 답할 수 없음 쪽 (근거 문단 하나가 지워짐) |")
    out.append("|---|---|---|")
    ta, tu = tr[(I, True)]["trace"], tr[(I, False)]["trace"]
    pa = {p["idx"]: p for p in pools[items[(I, True)]["pool_id"]]["paragraphs"]}
    pu = {p["idx"]: p for p in pools[items[(I, False)]["pool_id"]]["paragraphs"]}
    a1, u1 = ta["steps"][0], tu["steps"][0]
    out.append(f"| 1. 검색·추출 | 문단 \"{pa[a1['source']]['title']}\"에서 \"{a1['answer']}\" 추출 | 문단 \"{pu[u1['source']]['title']}\"에서 \"{u1['answer']}\" 추출 (같음) |")
    a2, u2 = ta["steps"][1], tu["steps"][1]
    other_a = [i for i in a2["top"] if i != a1["source"] and "Omaha" in pa[i]["paragraph_text"] + pa[i]["title"]]
    other_u = [i for i in u2["top"] if i != u1["source"] and "Omaha" in pu[i]["paragraph_text"] + pu[i]["title"]]
    out.append(f"| 2. 검색 \"{a2['q']}\" | 상위 4문단에 다리 개체(Omaha)가 나오는 **다른** 문단 \"{pa[other_a[0]]['title']}\"이 있음 → 사슬 이어짐 "
               f"| 다리 개체가 나오는 문단은 1단계 출처(\"{pu[u1['source']]['title']}\")뿐 → **사슬 끊김**{' (다른 문단 0개)' if not other_u else ''} |")
    out.append(f"| 재검색 (코드) | 필요 없음 | 다리 개체 자체로 다시 검색해도 이어지는 문단 없음 |")
    out.append(f"| 2. 추출 | \"{a2['answer']}\" | 하지 않음 (조기 기권, 남은 LLM 호출 생략) |")
    fc = ta.get("final_check") or {}
    out.append(f"| 판독 → 최종 검사 | 판독기 답 \"{tr[(I, True)]['pred']}\", 답과 다리 개체가 같은 문단에 함께 나옴 → 통과 | — |")
    out.append(f"| 결과 | **{tr[(I, True)]['pred']}** (정답), LLM 호출 {tr[(I, True)]['calls']}회 | **unanswerable** (정답), LLM 호출 {tr[(I, False)]['calls']}회 |")
    assert fc.get("passed") and "early_abstain_at" in tu and tr[(I, False)]["pred"] == "unanswerable"
    return "\n".join(out)


TAB["example"] = example()

# ---------------- render ----------------
tmpl = open(f"{ROOT}/docs/report_submission.tmpl.md", encoding="utf-8").read()
missing = []


def rep_val(m):
    k = m.group(1)
    if k.startswith("TABLE:"):
        return TAB[k[6:]]
    if k.startswith("DRAFT:"):
        s, e = k[6:].split("||")
        return draft_section(s, e)
    if k.startswith("FIG:"):
        p, _, cap = FIG[k[4:]]
        return f"![{cap}]({p})\n\n*{cap}*"
    if k not in V:
        missing.append(k)
        return "{{" + k + "}}"
    return V[k]


out = re.sub(r"\{\{([^}]+)\}\}", rep_val, tmpl)
_bad = {o: REWRITE_USED.get(o, 0) for o, _ in REWRITE + REWRITE_T4 if REWRITE_USED.get(o, 0) != 1}
if _bad:
    sys.exit(f"appendix rewrites that did not match exactly once: {_bad}")
if missing:
    sys.exit(f"template keys without a value: {sorted(set(missing))}")
open(f"{ROOT}/docs/report_submission.md", "w", encoding="utf-8").write(out)
json.dump(V, open(f"{ROOT}/port/runs/submission_values_2026-12-01.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------------- hand-typed digits in the body (before the appendix) ----------------
body = tmpl.split("\n# 부록")[0]
body = re.sub(r"\{\{[^}]+\}\}", "", body)
ALLOW = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "7B", "2.5", "4-bit", "75", "150", "300", "600", "450", "8192", "41", "42",
         "o0", "o41", "o42", "100", "20", "2026", "12", "30",
         "1.1", "1.2", "1.3", "1.4",          # section numbers
         "3060",                              # GPU name (RTX 3060)
         "1024",                              # MiB -> GB conversion
         "10,000", "95",                      # bootstrap resamples, 95% interval
         "36", "40",                          # session-check threshold 36/40 (and 30/40), 40 items
         "10", "15"}                          # rubric points (배점)
hand = sorted({t for t in re.findall(r"(?<![\w.])\d+(?:[.,]\d+)?(?:-bit|B)?", body)} - ALLOW)
print(f"rendered docs/report_submission.md ({len(out)} chars), values {len(V)}, tables {len(TAB)}, figures {len(FIG)}")
print("T4 conditions:", [c for c in T4_C], "| local conditions:", len(LOC_C))
print("hand-typed numbers left in the body (outside placeholders, not structural):", hand or "none")
