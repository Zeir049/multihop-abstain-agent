"""Recomputes the report's dev3 numbers from the run records and checks that each one appears in the report as written.
Every row is labelled with backend, scoring version and P1 variant. Report only; changes nothing.
  - §5.1  AWQ (vLLM offline), dev3 600 items: D and frozen P1 on scoring v1 (pre-registered), P1-fix on scoring v2
  - §5.2  Ollama Q4_K_M local sequential, scoring v2: D, D repeat, ABSTAIN, P1-fix, P1-fix repeat, frozen P1 (+ An+Sf, empty)
  - §6    Ollama ablation table (overall / answerable / unanswerable / false abstain / pair joint) and paired comparisons
  - (2026-12-01) submission §0 A row / sentence / facts (post hoc) and §4 post-hoc L1/L2 (port/analyze_dlite.py)
Usage: python check_report_numbers.py <report.md>"""
import io
import json
import re
import runpy
import sys
from contextlib import redirect_stdout

REPORT = sys.argv[1]
rep = open(REPORT, encoding="utf-8").read().replace("**", "")
sys.path.insert(0, "/root/vtool/eval")
import scoring as v1  # noqa: E402
from scoring_v2 import is_abstain, score_item  # noqa: E402

sys.argv = ["analyze_ablations.py", "local"]
buf = io.StringIO()
with redirect_stdout(buf):
    g = runpy.run_path("/root/vtool/port/analyze_ablations.py")
abl_out = buf.getvalue()
by, ids, A, row = g["by"], g["ids"], g["A"], g["row"]
R = "/root/vtool/port/runs/dev3full_local_"
load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
for c, f in (("D_rep", f"{R}D_rep.jsonl"), ("P1FIX_rep", f"{R}P1FIX_rep.jsonl")):
    g["runs"][c] = load(f)
    g["em"][c] = {k: score_item(g["runs"][c][k]["pred"], by[k])["em"] for k in by}

results = []


def check(label, s):
    ok = s in rep
    results.append((ok, label, s))


def five(r):
    return f"{r['overall']:.0f} / {r['answerable']:.0f} / {r['unanswerable']:.0f} / {r['false_abstain']} / {r['pair_joint']}"


# §5.2: Ollama, scoring v2
for c, nm in (("D", "D"), ("D_rep", "D 반복"), ("ABSTAIN", "전부 기권"), ("P1FIX", "P1-fix"), ("P1FIX_rep", "P1-fix 반복"), ("P1", "동결 P1")):
    r = row(c)
    empty = sum(g["runs"][c][k]["pred"].strip() == "" for k in by)
    ansf = sum(score_item(g["runs"][c][(i, True)]["pred"], by[(i, True)])["f1"] for i in ids
               if not is_abstain(g["runs"][c][(i, True)]["pred"]) and is_abstain(g["runs"][c][(i, False)]["pred"]))
    a_s = f"{100 * ansf / len(ids):.1f}" if ansf else "0"     # the report writes a zero An+Sf as "0"
    s = (f"| {nm} | {r['overall']:.0f} | {r['answerable']:.0f} | {r['unanswerable']:.0f} | {r['false_abstain']} | {r['pair_joint']} | "
         f"{a_s} | {empty} |")
    check(f"§5.2 Ollama Q4_K_M, scoring v2, {nm}", s)

# §6: Ollama ablation table, scoring v2
for c, nm in (("D", "D"), ("DNOFC", "D − 최종 사슬 검사"), ("DNOQENT", "D − 질문 속 개체 제외"), ("DNOEARLY", "D − 조기 기권"), ("A", "A"),
              ("SOFTFIX", "완화 P1-fix"), ("P0", "P0"), ("ABSTAIN", "전부 기권"), ("P1FIX", "P1-fix"), ("P1", "동결 P1")):
    check(f"§6 Ollama, scoring v2, {nm} (overall/ans/unans/false abstain/pair joint)", five(row(c)))

# §6 paired comparisons (from analyze_ablations.py output; same seed and order as the record)
MAP = {"D - final chain check": "− 최종 사슬 검사", "D - question-entity exclusion": "− 질문 속 개체 제외", "D - early abstain": "− 조기 기권",
       "A (CoT reader)": "A", "soft P1-fix": "완화 P1-fix", "P1-fix": "P1-fix", "P0": "P0"}
for line in abl_out.splitlines():
    m = re.match(r"D vs (.+?)\s+overall\s+([+-]\d+) \[([+-]\d+), ([+-]\d+)\].*?p=([^)]+)\).*answerable ([+-]\d+).*unanswerable ([+-]\d+)", line)
    if m and m.group(1).strip() in MAP:
        nm = MAP[m.group(1).strip()]
        d, lo, hi, p, a, u = m.groups()[1:]
        fmt = lambda x: x.replace("-", "−") if x not in ("+0", "-0") else "0"  # noqa: E731
        head = f"| {fmt(d)} [{fmt(lo)}, {fmt(hi)}] | {p} |"
        check(f"§6 paired, Ollama, scoring v2, D vs {nm}: overall [95%] | p", head)
        # answerable and unanswerable must be the next two cells of the SAME table row (not anywhere in the report)
        # a document can hold more than one table row with this head (e.g. a summary table): any matching row passes
        cands = [l for l in rep.splitlines() if l.startswith("| ") and head in l and l.strip().startswith(f"| {nm}")]
        ok, cells = False, []
        for line in cands:
            cs = [x.strip() for x in line.split(head, 1)[1].strip().strip("|").split("|")]
            if len(cs) >= 2 and cs[0].split(" (")[0] == fmt(a) and cs[1] == fmt(u):
                ok, cells = True, cs
                break
            cells = cells or cs
        results.append((ok, f"§6 paired, Ollama, scoring v2, D vs {nm}: answerable | unanswerable cells of that row",
                        f"{fmt(a)} | {fmt(u)} (report row: {' | '.join(cells[:2]) if cells else 'row not found'})"))

# §5.2 sentence: H1 and H2 of D vs P1-fix (Ollama, scoring v2), exact sign test
em, runs, p_two = g["em"], g["runs"], g["p_two"]
fw = sum(not is_abstain(runs["D"][k]["pred"]) and is_abstain(runs["P1FIX"][k]["pred"]) for k in A)
fl = sum(is_abstain(runs["D"][k]["pred"]) and not is_abstain(runs["P1FIX"][k]["pred"]) for k in A)
aw = sum(em["D"][k] > em["P1FIX"][k] for k in A); al = sum(em["D"][k] < em["P1FIX"][k] for k in A)
rD, rF = row("D"), row("P1FIX")
check("§5.2 Ollama, scoring v2, H1 false abstain D vs P1-fix, sign test",
      f"H1 {rD['false_abstain']} 대 {rF['false_abstain']}, p={p_two(fw, fl):.2g}")
check("§5.2 Ollama, scoring v2, H2 answerable D vs P1-fix, sign test",
      f"H2 {rD['answerable']:.0f} 대 {rF['answerable']:.0f}, p={p_two(aw, al):.2g}")

# §5.1: AWQ (vLLM offline, frozen runs)
F = "/root/vtool/agent/runs/dev3"
for f, nm, ver in (("m3_research_qent_fc", "D", "v1"), ("p1_text_strict", "P1", "v1"), ("p1fix_text_strict", "P1-fix", "v2")):
    pr = load(f"{F}/{f}.jsonl")
    sc = (lambda p, it: v1.score_item(p, it)["em"]) if ver == "v1" else (lambda p, it: score_item(p, it)["em"])
    e = {k: sc(pr[k]["pred"], by[k]) for k in by}
    ab = v1.is_abstain if ver == "v1" else is_abstain
    tot, an = sum(e.values()), sum(e[k] for k in A)
    fa = sum(ab(pr[k]["pred"]) for k in A)
    if nm == "P1-fix":
        check(f"§5.1 AWQ, scoring v2, D vs P1-fix total", f"319 대 {tot:.0f}")
        check(f"§5.1 AWQ, scoring v2, P1-fix false abstain (H1)", f"H1 162 대 {fa}")
        check(f"§5.1 AWQ, scoring v2, P1-fix (table §6 AWQ column)", f"{tot:.0f} / {an:.0f} / {tot - an:.0f}")
    else:
        check(f"§5.1 AWQ, scoring {ver}, {nm} row", f"| {nm} | {tot:.0f} | {an:.0f} | {tot - an:.0f} | {fa} |")

# ---- added 2026-12-01: §0 A (post hoc) and §4 post-hoc L1/L2, recomputed from the records (not from the values file) ----
import os  # noqa: E402
from statistics import mean  # noqa: E402

M_ = lambda x, nd=0: (f"{x:+.{nd}f}" if round(x, nd) != 0 else f"{0:+.{nd}f}").replace("-", "−")  # noqa: E731
ORD = ("o0", "o41", "o42")
EVB = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/eval/eval_set/items.jsonl", encoding="utf-8"))}
EV_R = "/root/vtool/port/runs"
T4_R = "/root/vtool/t4_eval_runs"


def ev_runs(d, c):
    return [load(f"{d}/eval_{o}_{c}.jsonl") for o in ORD]


def ev_overall(rs, A_only=None):
    return [sum(score_item(r[k]["pred"], EVB[k])["em"] for k in EVB if A_only is None or k[1] == A_only) for r in rs]


def mr_(v):
    s = f"{mean(v):.1f}"
    return s if max(v) == min(v) else f"{s} [{min(v):.0f}–{max(v):.0f}]"


# A on dev3, both backends (before the evaluation set)
cot = load(f"{F}/cot_gatefree.jsonl")
dw = load(f"{F}/m3_research_qent_fc.jsonl")
awq_a = sum(v1.score_item(cot[k]["pred"] if cot[k]["rule_pass"] and cot[k]["fc_pass"] else "unanswerable", by[k])["em"] for k in by)
awq_d = sum(v1.score_item(dw[k]["pred"], by[k])["em"] for k in by)
pA = next(m.group(1) for m in (re.match(r"D vs A \(CoT reader\).*?p=([^)]+)\)", l) for l in abl_out.splitlines()) if m)
check("§0 A, dev3 AWQ (scoring v1, analyze_A rule) and Ollama (scoring v2), A vs D",
      f"AWQ {awq_a:.0f} 대 {awq_d:.0f}, 공식 구성 Ollama {row('A')['overall']:.0f} 대 {row('D')['overall']:.0f}, 후자는 p={pA}")
# A vs D cost, local evaluation set (450 items)
ra, rd = ev_runs(EV_R, "A"), ev_runs(EV_R, "D")
cm = lambda rs, f: mean(f(x) for r in rs for x in r.values())  # noqa: E731
check("§0 A, local evaluation set, s/item and input tokens, A vs D",
      f"로컬 문항당 {cm(ra, lambda x: float(x.get('latency_s') or 0)):.2f}초 대 {cm(rd, lambda x: float(x.get('latency_s') or 0)):.2f}초, "
      f"입력 토큰 {cm(ra, lambda x: x['ptok']):,.0f} 대 {cm(rd, lambda x: x['ptok']):,.0f}")
a_on_t4 = all(os.path.exists(f"{T4_R}/eval_{o}_A.jsonl") for o in ORD)
if a_on_t4:   # T4 A runs present: the A row sits in the T4 table (overall | answerable | unanswerable | s | calls | in | out)
    ta = ev_runs(T4_R, "A")
    check("§0 A row, T4 evaluation set: overall | answerable | unanswerable | s | calls | in | out",
          f"| A (M의 판독기만 CoT로 교체), 사후 | {mr_(ev_overall(ta))} | {mr_(ev_overall(ta, True))} | {mr_(ev_overall(ta, False))} | "
          f"{cm(ta, lambda x: float(x.get('latency_s') or 0)):.2f} | {cm(ta, lambda x: x['calls']):.2f} | "
          f"{cm(ta, lambda x: x['ptok']):.0f} | {cm(ta, lambda x: x['gtok']):.0f} |")
else:
    oa, aa, ua = ev_overall(ra), ev_overall(ra, True), ev_overall(ra, False)
    check("§0 A row, local evaluation set (T4 not run): overall | answerable | unanswerable | s | calls | in | out",
          f"| {mr_(oa)} | {mr_(aa)} | {mr_(ua)} | {cm(ra, lambda x: float(x.get('latency_s') or 0)):.2f} | "
          f"{cm(ra, lambda x: x['calls']):.2f} | {cm(ra, lambda x: x['ptok']):.0f} | {cm(ra, lambda x: x['gtok']):.0f} |")
    rp = ev_runs(EV_R, "P1FIX")
    d = mean(oa) - mean(ev_overall(rp))
    check("§0 A report sentence, local: accuracy vs P1-fix, calls x, time x",
          f"P1 대비 정확도 {M_(d, 1)}/150 ({M_(100 * d / 150, 1)}%p), 호출 수 ×{cm(ra, lambda x: x['calls']) / cm(rp, lambda x: x['calls']):.2f}, "
          f"추론 시간 ×{cm(ra, lambda x: float(x.get('latency_s') or 0)) / cm(rp, lambda x: float(x.get('latency_s') or 0)):.2f}")

# §4 post hoc: D without the reader call (L1 / L2), port/analyze_dlite.py (its self-check raises on any mismatch)
sys.argv = ["analyze_dlite.py"]
with redirect_stdout(io.StringIO()):
    dl = runpy.run_path("/root/vtool/port/analyze_dlite.py")
EVD, D3D, em_ = dl["EV"], dl["DEV3"], dl["ev_mean"]
c1, c2 = D3D["D"]["cmp"]["L1"], D3D["D"]["cmp"]["L2"]
check("§4 post hoc, dev3 Ollama, L1 and L2 vs D: overall [95%] (p)",
      f"L1 {M_(c1['d'])} [{M_(c1['lo'])}, {M_(c1['hi'])}](p={c1['p']:.2g}), L2 {M_(c2['d'])} [{M_(c2['lo'])}, {M_(c2['hi'])}](p={c2['p']:.2g})")
check("§4 post hoc, dev3 Ollama, unanswerable / answerable differences",
      f"답할 수 없음 L1 {M_(c1['ud'])}, L2 {M_(c2['ud'])} / 답 가능 L1 {M_(c1['ad'])}, L2 {M_(c2['ad'])}")
check("§4 post hoc, dev3 repeat runs (D_rep, Dconfirm), overall differences",
      f"L1 {', '.join(M_(D3D[t]['cmp']['L1']['d']) for t in ('D_rep', 'Dconfirm'))}, L2 {', '.join(M_(D3D[t]['cmp']['L2']['d']) for t in ('D_rep', 'Dconfirm'))}")
md = lambda p, v: M_(mean(EVD[p][o]["cmp"][v]["d"] for o in ORD), 1)  # noqa: E731
check("§4 post hoc, evaluation set, L1/L2 vs D, three-order mean (local, T4)",
      f"L1 {md('local', 'L1')}, L2 {md('local', 'L2')}(로컬 3회 평균), L1 {md('t4', 'L1')}, L2 {md('t4', 'L2')}(T4)")
check("§4 post hoc, cost row, local: s (estimate) | calls | in · out",
      f"{em_('local', 'L1', 's'):.2f} / {em_('local', 'L2', 's'):.2f} (추정) | {em_('local', 'L1', 'calls'):.2f} / {em_('local', 'L2', 'calls'):.2f} | "
      f"{em_('local', 'L1', 'ptok'):.0f} / {em_('local', 'L2', 'ptok'):.0f} (입력) · {em_('local', 'L1', 'gtok'):.0f} / {em_('local', 'L2', 'gtok'):.0f} (출력)")
check("§4 post hoc, cost row, T4: s (estimate) | calls | in | out",
      f"{em_('t4', 'L1', 's'):.2f} / {em_('t4', 'L2', 's'):.2f} (추정) | {em_('t4', 'L1', 'calls'):.2f} / {em_('t4', 'L2', 'calls'):.2f} | "
      f"{em_('t4', 'L1', 'ptok'):.0f} / {em_('t4', 'L2', 'ptok'):.0f} | {em_('t4', 'L1', 'gtok'):.0f} / {em_('t4', 'L2', 'gtok'):.0f}")
sv = {p: em_(p, "D", "s") - em_(p, "L1", "s") for p in ("local", "t4")}
check("§4 post hoc, estimated time saved per item (local, T4)",
      f"약 {sv['local']:.2f}초(로컬, {100 * sv['local'] / em_('local', 'D', 's'):.1f}%)·{sv['t4']:.2f}초(T4, {100 * sv['t4'] / em_('t4', 'D', 's'):.1f}%)")

# §4 cause of M's time on T4: output tokens (D vs P1-fix from the run files; node shares from D's calls files)
td, tp = ev_runs(T4_R, "D"), ev_runs(T4_R, "P1FIX")
g = {300: 0, 200: 0, 32: 0}
for o in ORD:
    for c in map(json.loads, open(f"{T4_R}/eval_{o}_D_calls.jsonl", encoding="utf-8")):
        g[c["max_tokens"]] += c["gen"]
gt = sum(g.values())
gd, gp = cm(td, lambda x: x["gtok"]), cm(tp, lambda x: x["gtok"])
check("§4 T4 output tokens D vs P1-fix, ratio and time ratio",
      f"P1의 {gd / gp:.2f}배({gd:.0f} 대 {gp:.0f})이고, 추론 시간은 "
      f"{cm(td, lambda x: float(x.get('latency_s') or 0)) / cm(tp, lambda x: float(x.get('latency_s') or 0)):.2f}배")
check("§4 T4 D output-token shares by node (extract, plan, reader)",
      f"추출(근거 인용 포함) {100 * g[200] / gt:.0f}%, 계획 {100 * g[300] / gt:.0f}%, 판독 {100 * g[32] / gt:.0f}%")

# §4 cause check (port/analyze_dlite_why.py): unanswerable and answerable discordant cells on dev3 D
sys.argv = ["analyze_dlite_why.py"]
with redirect_stdout(io.StringIO()):
    wy = runpy.run_path("/root/vtool/port/analyze_dlite_why.py")["WHY"]["D"]
check("§4 cause check, dev3 D unanswerable: step pass & reader fail vs reverse, sign test p",
      f"단계 답은 검사를 통과하고 판독기 답은 탈락한 문항이 {wy['cells'][False]['pf']}개, 반대는 {wy['cells'][False]['fp']}개였다(p={wy['p_un']:.2g}")
check("§4 cause check, dev3 D answerable: same cells",
      f"같은 비대칭이 답 가능에도 있어({wy['cells'][True]['pf']} 대 {wy['cells'][True]['fp']})")

print(f"{sum(ok for ok, _, _ in results)}/{len(results)} recomputed values found in the report as written")
for ok, label, s in results:
    print(("OK      " if ok else "MISSING ") + f"{label}: {s}")
