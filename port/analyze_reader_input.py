"""Post-hoc: of D's 48 'gold paragraphs retrieved but not in the reader's ledger' items (and the 24 'all in the ledger'),
how many did A (CoT reader over all retrieved paragraphs) get right? Rules: docs/headroom_analysis.md §9 (written first).
No model call; reads records only. D's categories come from analyze_headroom.classify() unchanged (imported).

Usage: python analyze_reader_input.py"""
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/port")
import analyze_headroom as H  # noqa: E402  (module import runs its own self-checks; main() is not called)

BY, RUNS, AK, EM = H.BY, H.RUNS, H.AK, H.EM
score_item = H.score_item

CD, CA = H.classify("D"), H.classify("A")


def d_bucket(k):
    top, cat, sub = CD[k]
    if top == "A3 판독 오답" and cat == "읽기 실패":
        return "읽기 실패 48(장부에 빠짐)" if sub == "판독기 입력엔 빠짐" else "읽기 실패 24(장부에 다 있음)"
    return {"A1 조기 기권 손실": "조기 기권 손실(A1)", "조기 기권, DNOEARLY도 오답": "조기 기권, DNOEARLY도 오답",
            "A2 최종 검사 손실": "최종 검사 손실(A2)", "정답": "정답"}.get(top) or ("검색 실패" if cat == "검색 실패" else "기타")


def a_bucket(k):
    top, cat, _ = CA[k]
    if top == "A3 판독 오답":
        return "읽기 실패(A)" if cat == "읽기 실패" else "검색 실패"
    return {"A1 조기 기권 손실": "조기 기권 손실(A1)", "조기 기권, DNOEARLY도 오답": "조기 기권, DNOEARLY도 오답",
            "A2 최종 검사 손실": "최종 검사 손실(A2)", "정답": "정답"}.get(top, "기타")


def a_outcome(k):
    r = RUNS["A"][k]
    tr = r["trace"]
    if EM["A"][k]:
        return "1 A 정답"
    if "early_abstain_at" in tr:
        return "4 A 조기 기권"
    rp = (tr.get("final_check") or {}).get("reader_pred", r["pred"])
    return "2 판독기 답 정답, 최종 검사 탈락" if score_item(rp, BY[k])["em"] else "3 판독기 답 오답"


def gold_in_a_reader(k):
    tr = RUNS["A"][k]["trace"]
    return "reader_docs" in tr and set(BY[k]["supporting_idx"]) <= set(tr["reader_docs"])


def same_plan(k):
    return RUNS["D"][k]["trace"].get("plan") == RUNS["A"][k]["trace"].get("plan")


def main():
    P = print
    # ---- self-check (docs §9.2) ----
    a3 = [k for k in AK if CD[k][0] == "A3 판독 오답"]
    rf = [k for k in a3 if CD[k][1] == "읽기 실패"]
    S48 = [k for k in rf if d_bucket(k).startswith("읽기 실패 48")]
    S24 = [k for k in rf if d_bucket(k).startswith("읽기 실패 24")]
    aD, aA = sum(EM["D"][k] for k in AK), sum(EM["A"][k] for k in AK)
    gains = [k for k in AK if EM["A"][k] > EM["D"][k]]
    losses = [k for k in AK if EM["A"][k] < EM["D"][k]]
    got = (len(a3), len(rf), len(S24), len(S48), aD, aA, len(gains) - len(losses))
    if got != (127, 72, 24, 48, 64, 76, 12):
        raise H.SelfCheckError(f"diagnosis numbers not reproduced: {got}")
    # the 48/24 rule restated directly from the records must give the same sets
    for k in rf:
        tr = RUNS["D"][k]["trace"]
        inl = set(BY[k]["supporting_idx"]) <= set(tr["reader_docs"])
        if inl != (k in S24) or not set(BY[k]["supporting_idx"]) <= set(RUNS["D"][k]["retrieved"]):
            raise H.SelfCheckError(f"{k}: 48/24 split differs from the direct rule")
    P("== self-check (passed): D reader-wrong 127, reading failure 72 = 24 (all in ledger) + 48 (missing from ledger); "
      f"answerable D {aD:.0f}, A {aA:.0f}, gains {len(gains)} - losses {len(losses)} = +{len(gains) - len(losses)}")
    P(f"   plans identical D vs A: answerable {sum(same_plan(k) for k in AK)}/300")

    OUT = ("1 A 정답", "2 판독기 답 정답, 최종 검사 탈락", "3 판독기 답 오답", "4 A 조기 기권")
    for name, S in (("A. D의 48건 (정답 문단 검색됨, 장부에 빠짐)", S48), ("B. D의 24건 (정답 문단이 장부에도 다 있음)", S24)):
        P(f"\n== {name}: {len(S)}")
        P(f"{'A 결과':34s} {'전체':>4s} {'(A 입력에 정답 다 있음)':>8s} | {'계획 같음':>6s} {'(입력에 다)':>6s} | {'계획 다름':>6s} {'(입력에 다)':>6s}")
        for o in OUT:
            ks = [k for k in S if a_outcome(k) == o]
            sp = [k for k in ks if same_plan(k)]
            dp = [k for k in ks if not same_plan(k)]
            g = lambda xs: sum(gold_in_a_reader(k) for k in xs)  # noqa: E731
            na = "-" if o.startswith("4") else None
            P(f"{o:34s} {len(ks):4d} {na or g(ks):>8} | {len(sp):6d} {na or g(sp):>6} | {len(dp):6d} {na or g(dp):>6}")
        P(f"{'합':34s} {len(S):4d} {'':8s} | {sum(same_plan(k) for k in S):6d} {'':6s} | {sum(not same_plan(k) for k in S):6d}")

    P("\n== C. answerable 300: D wrong -> A right (by D's category), D right -> A wrong (by A's category); plan same / different")
    tg, tl = Counter(d_bucket(k) for k in gains), Counter(a_bucket(k) for k in losses)
    cats = ["조기 기권 손실(A1)", "조기 기권, DNOEARLY도 오답", "최종 검사 손실(A2)", "읽기 실패 48(장부에 빠짐)",
            "읽기 실패 24(장부에 다 있음)", "읽기 실패(A)", "검색 실패", "기타"]
    P(f"{'범주':30s} {'얻음':>4s} {'(같음/다름)':>10s} {'잃음':>4s} {'(같음/다름)':>10s} {'순':>4s}")
    for c in cats:
        g = [k for k in gains if d_bucket(k) == c]
        l = [k for k in losses if a_bucket(k) == c]
        if not g and not l:
            continue
        P(f"{c:30s} {len(g):4d} {sum(map(same_plan, g)):>5d}/{sum(not same_plan(k) for k in g):<4d} "
          f"{len(l):4d} {sum(map(same_plan, l)):>5d}/{sum(not same_plan(k) for k in l):<4d} {len(g) - len(l):+4d}")
    sg, sl = sum(map(same_plan, gains)), sum(map(same_plan, losses))
    P(f"{'합':30s} {len(gains):4d} {sg:>5d}/{len(gains) - sg:<4d} {len(losses):4d} {sl:>5d}/{len(losses) - sl:<4d} {len(gains) - len(losses):+4d}")
    if sum(tg.values()) - sum(tl.values()) != 12:
        raise H.SelfCheckError("C does not sum to +12")

    P("\n== D. plan same vs different (answerable 300)")
    for lab, f in (("계획 같음", same_plan), ("계획 다름", lambda k: not same_plan(k))):
        ks = [k for k in AK if f(k)]
        P(f"{lab}: {len(ks)} items | D right {sum(EM['D'][k] for k in ks):.0f}, A right {sum(EM['A'][k] for k in ks):.0f} | "
          f"gains {sum(k in gains for k in ks)}, losses {sum(k in losses for k in ks)} | in 48: {sum(k in S48 for k in ks)}, in 24: {sum(k in S24 for k in ks)}")


if __name__ == "__main__":
    main()
