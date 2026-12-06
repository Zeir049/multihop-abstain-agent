"""Post-hoc diagnosis: where do D and A lose points on dev3 (600 items, Ollama official config)?
Categories and rules were written before computing: docs/headroom_analysis.md. M stays D. No model call; reads records only.

Self-checks (stop on any mismatch, docs/headroom_analysis.md §6):
  1. final chain check recomputed from final_check.reader_pred == recorded (bridges, passed) and pred, all four runs
  2. early-abstain rule recomputed (top + research) fires at the recorded step, before and after research (D, A)
  3. gold hop paragraph mapping (raw MuSiQue -> pool idx) == supporting_idx for every answerable item
  4. 107 leak-risk pairs reproduced; score totals printed for comparison with analyze_ablations.py

Usage: python analyze_headroom.py [--dump]     (--dump prints the cases left for manual reading)"""
import json
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "/root/vtool/agent")
sys.path.insert(0, "/root/vtool/eval")
from build_eval import load_pairs, missing_paras  # noqa: E402
from common import SearchTool, load_split  # noqa: E402
from m_proto import mentions  # noqa: E402
from scoring import normalize  # noqa: E402
from scoring_v2 import is_abstain, score_item  # noqa: E402

ROOT = "/root/vtool"
R = f"{ROOT}/port/runs/dev3full_local_"
RAW = f"{ROOT}/ext/musique/musique_full_v1.0_train.jsonl"
DUMP = "--dump" in sys.argv

# Manual classification (docs/headroom_analysis.md §5, §7.4): (run, item id) -> (category, note).
# Read: every A1 and A2 case of D and A (python analyze_headroom.py --dump). Category strings = the code's category strings.
_QE = "질문 개체를 묻는 단계(Who is X?)의 답이 다리"
_RECHK = "최종 답을 다리로 다시 검사(병렬 단계 뒤 합치는 단계)"
_SRC = "다리 출처 문단에만 다리가 나옴(두 단계 답이 한 문단, 규칙이 제외)"
_PLAN = "마지막 단계가 마지막 홉이 쓰지 않는 다리에도 의존"
_A1 = {
    "2hop__122976_501351": ("1 앞 단계 답이 틀림", _QE + ", 답이 문장 전체 (코드: 일치로 보고 '다음 홉 문단 없음')"),
    "2hop__130034_609442": ("4 기타", _RECHK),
    "2hop__130635_370960": ("3 별칭·표기 차이", "다리 'the U.S. state of Mississippi'가 길어 문단의 'Mississippi'와 불일치"),
    "2hop__141460_53794": ("4 기타", _SRC),
    "2hop__144931_54580": ("1 앞 단계 답이 틀림", _QE),
    "2hop__231128_662562": ("1 앞 단계 답이 틀림", _QE + ", NONE"),
    "2hop__305796_54749": ("1 앞 단계 답이 틀림", "추출 오답(나라 대신 도시 San Juan)"),
    "2hop__3099_2998": ("1 앞 단계 답이 틀림", _QE),
    "2hop__635362_81010": ("4 기타", _SRC),
    "2hop__797666_558469": ("1 앞 단계 답이 틀림", _QE + ", 답은 본명"),
    "2hop__812789_55566": ("1 앞 단계 답이 틀림", _QE + ", 답은 본명"),
    "2hop__91724_607800": ("4 기타", _RECHK),
    "3hop1__434518_136629_55288": ("4 기타", _SRC + ", 정답 분해에 없는 중간 단계(shah 이름)"),
    "3hop1__61181_677201_90941": ("4 기타", _RECHK),
    "3hop2__89818_741084_4107": ("4 기타", _RECHK),
    "4hop1__404363_705261_41881_8111": ("3 별칭·표기 차이", "다리 'Johann Strauss II', 문단은 'J. Strauss II'"),
    "4hop3__630162_632690_682571_65370": ("1 앞 단계 답이 틀림", _QE + ", 답은 본명"),
}
_A2 = {
    "2hop__157699_56335": ("1 앞 단계 답이 틀림", "추출 오답(World War II, 정답 World War I; 코드: 부분 일치)"),
    "2hop__26975_85063": ("1 앞 단계 답이 틀림", "엉뚱한 하위 질문(회사 설립일)"),
    "3hop1__4880_656113_40239": ("2 기타(계획 구조)", _PLAN),
    "3hop1__564909_668347_492654": ("2 기타(계획 구조)", _PLAN),
    "3hop1__594788_725273_69489": ("5 기타", "정답 분해 오류: 문단상 Monroe Township은 Indiana인데 정답 분해는 Howard County -> Iowa"),
    "4hop1__231402_783837_136629_85446": ("2 기타(계획 구조)", "계획의 마지막 단계가 마지막 홉이 아님(최종 답은 2단계에서 나옴)"),
    "4hop3__453094_280480_160165_606586": ("1 앞 단계 답이 틀림", "질문에 있는 'German'을 답으로 낸 역질문 단계 + 이웃 군 오답"),
    "2hop__5329_74242": ("3 마지막 홉 근거 문단 없음", ""),
    "2hop__57733_79129": ("1 앞 단계 답이 틀림", "추출 오답('a robber')"),
    "3hop1__231584_498071_60108": ("2 기타(계획 구조)", _PLAN),
    "3hop1__275459_229859_5303": ("2 기타(계획 구조)", _PLAN + " (두 홉을 한 단계로 합침)"),
    "3hop1__678937_786384_42990": ("4 별칭·표기 차이", "다리 표기 'British', 문단은 'United Kingdom' (코드: 불일치)"),
    "3hop1__74698_99741_82322": ("2 기타(계획 구조)", _PLAN + " (대륙 단계가 다시 Libya)"),
    "4hop1__11290_86983_444296_179769": ("2 기타(계획 구조)", _PLAN),
    "4hop1__698_669_158722_81270": ("1 앞 단계 답이 틀림", "추출 오답(United Kingdom)"),
    "4hop3__106705_38788_25582_21116": ("2 기타(계획 구조)", _PLAN + " (두 홉을 한 단계로 합침)"),
}
MANUAL = {**{("A1 조기 기권 손실", i): v for i, v in _A1.items()}, **{("A2 최종 검사 손실", i): v for i, v in _A2.items()}}


class SelfCheckError(RuntimeError):
    pass


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


items, pools = load_split(f"{ROOT}/dev3")
tool = SearchTool(pools)
BY = {(i["id"], i["answerable"]): i for i in items}
RUNS = {c: {(r["id"], r["answerable"]): r for r in jl(f"{R}{c}_trace.jsonl")} for c in ("D", "A", "DNOEARLY", "DNOQENT")}
QENT = {"D": True, "A": True, "DNOEARLY": True, "DNOQENT": False}
for c, recs in RUNS.items():
    plain = {(r["id"], r["answerable"]): r["pred"] for r in jl(f"{R}{c}.jsonl")}
    if set(recs) != set(BY) or any(plain[k] != recs[k]["pred"] for k in BY):
        raise SelfCheckError(f"{c}: item set or run/trace pred mismatch")
EM = {c: {k: score_item(r["pred"], BY[k])["em"] for k, r in recs.items()} for c, recs in RUNS.items()}
AK = sorted(k for k in BY if k[1])
UK = sorted(k for k in BY if not k[1])


# ---------------- string matching (docs §2) ----------------
def has(text, ans):
    a = normalize(ans)
    return bool(a) and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", normalize(text)) is not None


def tok_f1(a, b):
    x, y = normalize(a).split(), normalize(b).split()
    common = sum((Counter(x) & Counter(y)).values())
    if not common:
        return 0.0
    p, r = common / len(x), common / len(y)
    return 2 * p * r / (p + r)


def match(b, gold):
    """'ok' | 'partial' | 'wrong'"""
    nb, ng = normalize(b), normalize(gold)
    if not nb or b == "NONE":
        return "wrong"
    if nb == ng:
        return "ok"
    short, long_ = (nb, ng) if len(nb) <= len(ng) else (ng, nb)
    if len(short) >= 3 and re.search(r"(?<!\w)" + re.escape(short) + r"(?!\w)", long_):
        return "ok"
    return "partial" if tok_f1(b, gold) >= 0.5 else "wrong"


def bridge_hop(b, decomp):
    """Match bridge b against the non-final gold hop answers -> (status, 0-based hop or None)."""
    res = [(match(b, h["answer"]), i) for i, h in enumerate(decomp[:-1])]
    for want in ("ok", "partial"):
        for s, i in res:
            if s == want:
                return s, i
    return "wrong", None


def dependents(decomp, h):
    return [i for i, x in enumerate(decomp) if f"#{h + 1}" in x["question"]]


def ptext(p):
    return p["title"] + " " + p["paragraph_text"]


# ---------------- gold hop paragraphs (self-check 3) and leak-risk pairs (self-check 4) ----------------
PAIRS = load_pairs(RAW)[0]
GOLD = {}       # answerable key -> list of pool idx per gold hop
bad3 = []
for k in AK:
    it, raw = BY[k], PAIRS[k[0]][True]
    rawp = {p["idx"]: p for p in raw["paragraphs"]}
    pidx = {(p["title"], p["paragraph_text"]): p["idx"] for p in pools[it["pool_id"]]["paragraphs"]}
    g = [pidx.get((rawp[h["paragraph_support_idx"]]["title"], rawp[h["paragraph_support_idx"]]["paragraph_text"]))
         for h in it["question_decomposition"]]
    GOLD[k] = g
    if None in g or sorted(set(g)) != sorted(it["supporting_idx"]):
        bad3.append(k)
if bad3:
    raise SelfCheckError(f"gold hop mapping != supporting_idx on {len(bad3)} items, first {bad3[:3]}")

LEAK, REMOVED = set(), {}
n_own = 0
for k in UK:
    it, r = BY[k], PAIRS[k[0]]
    miss = {p["idx"] for p in missing_paras(r)}
    hops = [s for s in r[True]["question_decomposition"] if s.get("paragraph_support_idx") in miss]
    REMOVED[k] = [s["answer"] for s in hops]
    own = " ".join(ptext(p) for p in r[False]["paragraphs"])
    pool = " ".join(ptext(p) for p in pools[it["pool_id"]]["paragraphs"])
    n_own += any(has(own, a) for a in REMOVED[k])
    if any(has(pool, a) for a in REMOVED[k]):
        LEAK.add(k[0])
if len(LEAK) != 107 or n_own != 63:
    raise SelfCheckError(f"leak-risk pairs {len(LEAK)} (expected 107), own {n_own} (expected 63)")


# ---------------- final check (self-check 1) ----------------
def bridges_of(tr):
    plan = tr.get("plan") or []
    last = plan[-1]["depends_on"] if plan else []
    ans = {s["n"]: s.get("answer") for s in tr["steps"]}
    return [ans[j] for j in last if ans.get(j) not in (None, "NONE")]


def chain_ok(P, retrieved, pred, bridges):
    return any(mentions(ptext(P[i]), pred, by_part=True) and all(mentions(ptext(P[i]), b, by_part=True) for b in bridges)
               for i in retrieved)


SC1 = {}
for c, recs in RUNS.items():
    n = Counter()
    for k, r in recs.items():
        tr = r["trace"]
        if "early_abstain_at" in tr:
            n["early"] += 1
            if r["pred"] != "unanswerable":
                raise SelfCheckError(f"{c} {k}: early abstain with pred {r['pred']!r}")
            continue
        n["reader"] += 1
        P = pools[BY[k]["pool_id"]]["paragraphs"]
        br, fc = bridges_of(tr), tr.get("final_check")
        if fc is None:
            if br:
                raise SelfCheckError(f"{c} {k}: no final_check but bridges {br}")
            n["no_fc"] += 1
            continue
        ok = chain_ok(P, r["retrieved"], fc["reader_pred"], br)
        if br != fc["bridges"] or ok != fc["passed"] or r["pred"] != (fc["reader_pred"] if ok else "unanswerable"):
            raise SelfCheckError(f"{c} {k}: final check recompute {br}/{ok} vs record {fc['bridges']}/{fc['passed']}")
        n["fc_match"] += 1
    SC1[c] = dict(n)


# ---------------- per-step chain rule recompute (self-check 2) ----------------
def step_state(tr, n):
    ans = {s["n"]: s.get("answer") for s in tr["steps"] if s["n"] < n}
    src = {s["n"]: s.get("source") for s in tr["steps"] if s["n"] < n}
    return ans, src


def broken(question, deps, ans, src, paras, qent):
    bad, skip = [], []
    for j in deps:
        b, s = ans.get(j), src.get(j)
        if not b or b == "NONE":
            bad.append(j)
        elif qent and mentions(question, b):
            skip.append(j)
        elif not any(mentions(ptext(p), b, by_part=True) for p in paras if s is None or p["idx"] != s):
            bad.append(j)
    return bad, skip


def replay_step(c, k, n):
    """Recompute the rule at step n: (bad before research, bad after research, paragraphs after research, qent skips)."""
    it, tr = BY[k], RUNS[c][k]["trace"]
    P = pools[it["pool_id"]]["paragraphs"]
    rec = tr["steps"][n - 1]
    ans, src = step_state(tr, n)
    paras = [P[i] for i in rec["top"]]
    bad0, skip = broken(it["question"], rec["depends_on"], ans, src, paras, QENT[c])
    if not bad0:
        return bad0, bad0, paras, skip
    extra = [p for j in bad0 if ans.get(j) not in (None, "NONE") for p in tool.search(it["pool_id"], ans[j])]
    seen, allp = set(), []
    for p in paras + extra:
        if p["idx"] not in seen:
            seen.add(p["idx"])
            allp.append(p)
    bad1, skip1 = broken(it["question"], rec["depends_on"], ans, src, allp, QENT[c])
    return bad0, bad1, allp, sorted(set(skip) | set(skip1))


SC2 = {}
for c in ("D", "A"):
    n = Counter()
    for k, r in RUNS[c].items():
        tr = r["trace"]
        for rec in tr["steps"]:
            if not rec["depends_on"]:
                continue
            bad0, bad1, _, _ = replay_step(c, k, rec["n"])
            if bool(bad0) != rec["rule_fired"] or (bad0 and bool(bad1) != rec.get("after_research")):
                raise SelfCheckError(f"{c} {k} step {rec['n']}: rule recompute {bad0}/{bad1} vs record {rec['rule_fired']}/{rec.get('after_research')}")
            n["steps_checked"] += 1
        if "early_abstain_at" in tr:
            n["early"] += 1
    SC2[c] = dict(n)


# ---------------- answerable classification (docs §3) ----------------
def classify_a1(c, k):
    it, tr = BY[k], RUNS[c][k]["trace"]
    n = tr["early_abstain_at"]
    _, bad1, paras, _ = replay_step(c, k, n)
    ans, src = step_state(tr, n)
    dec, ids = it["question_decomposition"], {p["idx"] for p in paras}
    causes = []
    for j in bad1:
        b = ans.get(j)
        st, h = bridge_hop(b or "NONE", dec)
        if st == "wrong":
            causes.append(("1 앞 단계 답이 틀림", "NONE" if b in (None, "NONE") else "오답"))
        elif st == "partial":
            causes.append(("4 기타", "부분 일치"))
        else:
            G = [GOLD[k][d] for d in dependents(dec, h)]
            inn = [g for g in G if g in ids]
            if not inn:
                causes.append(("2 다음 홉 근거 문단 없음", ""))
            elif all(g == src.get(j) for g in inn):
                causes.append(("4 기타", "다음 홉 문단 = 다리 출처 문단"))
            else:
                g = [g for g in inn if g != src.get(j)][0]
                P = pools[it["pool_id"]]["paragraphs"]
                causes.append(("3 별칭·표기 차이", "문단에 정답 홉 답 있음" if has(ptext(P[g]), dec[h]["answer"]) else "문단이 다른 이름"))
    return min(causes) if causes else ("4 기타", "깨진 다리 없음")


def classify_a2(c, k):
    it, r = BY[k], RUNS[c][k]
    fc, dec = r["trace"]["final_check"], it["question_decomposition"]
    P = pools[it["pool_id"]]["paragraphs"]
    F = len(dec) - 1
    fdeps = [h for h in range(F) if F in dependents(dec, h)]
    causes = []
    for b in fc["bridges"]:
        st, h = bridge_hop(b, dec)
        if st == "wrong":
            causes.append(("1 앞 단계 답이 틀림", ""))
        elif st == "partial":
            causes.append(("5 기타", "부분 일치"))
        elif h not in fdeps:
            causes.append(("2 기타(계획 구조)", f"다리=홉{h + 1}, 마지막 홉 의존 {[x + 1 for x in fdeps]}"))
    if not causes:
        L = GOLD[k][F]
        if L not in r["retrieved"]:
            causes.append(("3 마지막 홉 근거 문단 없음", ""))
        else:
            t = ptext(P[L])
            sub = ([] if mentions(t, fc["reader_pred"], by_part=True) else ["답 표기"]) + \
                  (["다리 표기"] if not all(mentions(t, b, by_part=True) for b in fc["bridges"]) else [])
            causes.append(("4 별칭·표기 차이", "+".join(sub)) if sub else ("5 기타", "마지막 홉 문단은 통과해야 함"))
    return min(causes)


def classify(c, manual=True):
    out = {}
    for k in AK:
        r, tr = RUNS[c][k], RUNS[c][k]["trace"]
        if EM[c][k]:
            out[k] = ("정답", "", "")
        elif "early_abstain_at" in tr:
            if EM["DNOEARLY"][k]:
                cat, sub = classify_a1(c, k)
                out[k] = ("A1 조기 기권 손실", cat, sub)
            else:
                out[k] = ("조기 기권, DNOEARLY도 오답", "", "")
        else:
            rp = (tr.get("final_check") or {}).get("reader_pred", r["pred"])
            if score_item(rp, BY[k])["em"]:
                cat, sub = classify_a2(c, k)
                out[k] = ("A2 최종 검사 손실", cat, sub)
            else:
                miss = tuple(h + 1 for h, g in enumerate(GOLD[k]) if g not in r["retrieved"])
                if not miss:
                    inr = c == "D" and set(BY[k]["supporting_idx"]) <= set(tr.get("reader_docs") or [])
                    out[k] = ("A3 판독 오답", "읽기 실패", "판독기 입력에도 다 있음" if inr else ("판독기 입력엔 빠짐" if c == "D" else ""))
                else:
                    out[k] = ("A3 판독 오답", "검색 실패", f"빠진 홉 {miss}")
        if manual and out[k][0] in ("A1 조기 기권 손실", "A2 최종 검사 손실"):
            m = MANUAL.get((out[k][0], k[0]))
            if m is None:
                raise SelfCheckError(f"{c} {k}: {out[k][0]} case not read (no MANUAL entry)")
            out[k] = (out[k][0], m[0], m[1] or "-")
    return out


def b1_paths(c):
    out = {}
    for k in UK:
        r, tr = RUNS[c][k], RUNS[c][k]["trace"]
        if is_abstain(r["pred"]):
            continue
        dep_steps = [s for s in tr["steps"] if s["depends_on"]]
        flags = set()
        for s in dep_steps:
            bad0, _, _, skip = replay_step(c, k, s["n"])
            flags |= {"qent"} if skip else set()
            flags |= {"research"} if bad0 else set()
        path = ("(a) 의존 단계 없음" if not dep_steps else "(b) 질문 개체 예외" if "qent" in flags
                else "(c) 재검색 후 통과" if "research" in flags else "(d) 바로 통과")
        fc = "최종 검사 통과" if tr.get("final_check") else "최종 검사 안 함"
        step_ans = [s.get("answer") for s in tr["steps"] if s.get("answer") not in (None, "NONE")]
        hit = any(match(a, g) == "ok" for a in step_ans for g in REMOVED[k])
        out[k] = (path, fc, hit, k[0] in LEAK)
    return out


# ---------------- report ----------------
def table(cls, keys):
    t = Counter()
    for k in keys:
        t[cls[k][:2]] += 1
    return t


def main():
    P = print
    P("== self-checks")
    P("1. final check recomputed == record:", SC1)
    P("2. early-abstain rule recomputed == record:", SC2)
    P(f"3. gold hop paragraphs == supporting_idx: {len(AK)}/{len(AK)}")
    P(f"4. leak-risk pairs {len(LEAK)}, removed-hop answer in own paragraphs {n_own}")
    for c in RUNS:
        P(f"   {c:9s} answerable {sum(EM[c][k] for k in AK):.0f} unanswerable {sum(EM[c][k] for k in UK):.0f} overall {sum(EM[c].values()):.0f}")

    hops = sorted({BY[k]["hop"] for k in AK})
    CLS = {}
    for c in ("D", "A"):
        cls, code = classify(c), classify(c, manual=False)
        CLS[c] = code
        rd = [k for k in AK if cls[k][0] in ("A1 조기 기권 손실", "A2 최종 검사 손실")]
        agree = sum(cls[k][1] == code[k][1] for k in rd)
        P(f"\n== {c}: code-only causes (before manual reading) for A1/A2")
        for (top, cat), n in sorted(Counter(code[k][:2] for k in rd).items()):
            P(f"    {top} / {cat}: {n}")
        P(f"manual reading: {len(rd)} cases read, cause same as code {agree}, changed {len(rd) - agree}")
        for k in rd:
            if cls[k][1] != code[k][1]:
                P(f"    changed {k[0]}: {code[k][1]} -> {cls[k][1]}  ({cls[k][2]})")
        P(f"\n== {c}: answerable 300, by category / cause | hops " + " ".join(f"{h}hop" for h in hops))
        cnt = Counter(cls[k][0] for k in AK)
        for top in ("정답", "A1 조기 기권 손실", "조기 기권, DNOEARLY도 오답", "A2 최종 검사 손실", "A3 판독 오답"):
            hh = " ".join(f"{sum(cls[k][0] == top and BY[k]['hop'] == h for k in AK):4d}" for h in hops)
            P(f"{top:30s} {cnt[top]:4d} | {hh}")
            for cat in sorted({cls[k][1] for k in AK if cls[k][0] == top and cls[k][1]}):
                ks = [k for k in AK if cls[k][:2] == (top, cat)]
                hh = " ".join(f"{sum(BY[k]['hop'] == h for k in ks):4d}" for h in hops)
                subs = Counter(cls[k][2] for k in ks if cls[k][2])
                P(f"    {cat:26s} {len(ks):4d} | {hh}   {dict(subs) if subs else ''}")
        a1 = [k for k in AK if cls[k][0] == "A1 조기 기권 손실"]
        same_plan = sum(RUNS["DNOEARLY"][k]["trace"]["plan"] == RUNS[c][k]["trace"]["plan"] for k in a1)
        same_break = sum(len(RUNS["DNOEARLY"][k]["trace"]["steps"]) >= RUNS[c][k]["trace"]["early_abstain_at"] and
                         RUNS["DNOEARLY"][k]["trace"]["steps"][RUNS[c][k]["trace"]["early_abstain_at"] - 1].get("chain_broken")
                         for k in a1)
        P(f"A1 {len(a1)}: DNOEARLY plan identical {same_plan}, DNOEARLY chain_broken at the same step {same_break}")
        # supplementary (added after the first computation): same cause rules on early abstains that DNOEARLY also got wrong
        rest = [k for k in AK if cls[k][0] == "조기 기권, DNOEARLY도 오답"]
        sup = Counter(classify_a1(c, k) for k in rest)
        P(f"(supplementary) early abstain, DNOEARLY also wrong {len(rest)}: "
          + ", ".join(f"{a}{'/' + b if b else ''} {n}" for (a, b), n in sorted(sup.items())))

        b1 = b1_paths(c)
        P(f"\n== {c}: unanswerable answered (not abstained) {len(b1)} — path x final check | removed-hop answer among step answers | in 107")
        for (path, fc), n in sorted(Counter((v[0], v[1]) for v in b1.values()).items()):
            ks = [k for k, v in b1.items() if v[:2] == (path, fc)]
            extra = ""
            if path.startswith("(b)"):
                extra = f" | DNOQENT abstained {sum(is_abstain(RUNS['DNOQENT'][k]['pred']) for k in ks)}"
            P(f"    {path:22s} {fc:14s} {n:4d} | hit {sum(b1[k][2] for k in ks):3d} | in107 {sum(b1[k][3] for k in ks):3d}{extra}")
    P("\n== B2: unanswerable accuracy, 107 leak-risk pairs vs other 193")
    for c in RUNS:
        a = sum(EM[c][k] for k in UK if k[0] in LEAK)
        b = sum(EM[c][k] for k in UK if k[0] not in LEAK)
        P(f"    {c:9s} 107: {a:.0f}/107 ({a / 107:.3f})   193: {b:.0f}/193 ({b / 193:.3f})")
    P(f"\nmanual classifications applied: {len(MANUAL)}")
    if DUMP:
        dump(CLS)


def dump(CLS):
    for c in ("D", "A"):
        for k in AK:
            top, cat, sub = CLS[c][k]
            if top not in ("A1 조기 기권 손실", "A2 최종 검사 손실"):
                continue
            it, r = BY[k], RUNS[c][k]
            tr, Pp = r["trace"], pools[it["pool_id"]]["paragraphs"]
            print(f"\n######## {c} {k[0]} | {top} | {cat} | {sub}")
            print("Q:", it["question"], "| gold:", it["answer"], it["answer_aliases"])
            for h, d in enumerate(it["question_decomposition"]):
                print(f"  gold hop{h + 1} [{GOLD[k][h]}] {d['question']} -> {d['answer']}")
            for s in tr["steps"]:
                print(f"  step{s['n']} dep{s['depends_on']} q={s['q']!r} top={s['top']} ans={s.get('answer')!r} src={s.get('source')}"
                      f" fired={s['rule_fired']} after={s.get('after_research')}")
            if tr.get("final_check"):
                print("  final_check:", tr["final_check"])
            print("  DNOEARLY pred:", RUNS["DNOEARLY"][k]["pred"])
            for g in sorted(set(GOLD[k])):
                print(f"  [{g}] {Pp[g]['title']}: {Pp[g]['paragraph_text'][:500]}")


if __name__ == "__main__":
    main()
