"""Auxiliary metrics per backend (D, P1-fix), unanswerable split, and 75-pair eval-set power from dev3 discordance rates
(exact two-sided sign test, alpha 0.05, 4000 sims). Report only. Scoring v2."""
import json
import random
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
A = [k for k in by if k[1]]
U = [k for k in by if not k[1]]
L = lambda p: {(r["id"], r["answerable"]): r["pred"] for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
R, F = "/root/vtool/port/runs/dev3full_local", "/root/vtool/agent/runs/dev3"
RUNS = {"Ollama": {"D": L(f"{R}_D.jsonl"), "P1-fix": L(f"{R}_P1FIX.jsonl"), "D_rep": L(f"{R}_D_rep.jsonl"),
                   "P1-fix_rep": L(f"{R}_P1FIX_rep.jsonl")},
        "AWQ": {"D": L(f"{F}/m3_research_qent_fc.jsonl"), "P1-fix": L(f"{F}/p1fix_text_strict.jsonl")}}
em = lambda p, k: score_item(p[k], by[k])["em"]  # noqa: E731


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


print("== auxiliary metrics (scoring v2)")
for be, runs in RUNS.items():
    for c, p in runs.items():
        ans = [k for k in by if not is_abstain(p[k])]
        absd = [k for k in by if is_abstain(p[k])]
        ca = sum(em(p, k) for k in A)
        cu = sum(em(p, k) for k in U)
        print(f"{be:6s} {c:10s} answerable {ca:.0f} unanswerable {cu:.0f} | answered {len(ans)}/600 = {len(ans) / 6:.1f}% | "
              f"acc when answered {sum(em(p, k) for k in ans):.0f}/{len(ans)} = {100 * sum(em(p, k) for k in ans) / len(ans):.1f}% | "
              f"abstain precision {sum(not k[1] for k in absd)}/{len(absd)} = {100 * sum(not k[1] for k in absd) / len(absd):.1f}% | "
              f"abstain recall {sum(is_abstain(p[k]) for k in U)}/300 = {100 * sum(is_abstain(p[k]) for k in U) / 300:.1f}%")

print("\n== D vs P1-fix by item type (sign test)")
for be, runs in RUNS.items():
    pairs = [("D", "P1-fix")] + ([("D_rep", "P1-fix_rep")] if be == "Ollama" else [])
    for a, b in pairs:
        for nm, ks in (("answerable", A), ("unanswerable", U)):
            w = sum(em(runs[a], k) > em(runs[b], k) for k in ks); l = sum(em(runs[a], k) < em(runs[b], k) for k in ks)
            print(f"{be:6s} {a} vs {b} {nm:12s}: {sum(em(runs[a], k) for k in ks):.0f} vs {sum(em(runs[b], k) for k in ks):.0f} "
                  f"({w - l:+d}), better {w} worse {l}, p={p_two(w, l):.2g}")

print("\n== 75-pair eval-set power, from dev3 discordance rates (one run; the plan tests each of the 3 runs)")
rng = random.Random(0)
for be in ("Ollama", "AWQ"):
    D, X = RUNS[be]["D"], RUNS[be]["P1-fix"]
    comps = {"overall D vs P1-fix": ([(em(D, k), em(X, k)) for k in by], 150),
             "H1 false abstain (D fewer)": ([(float(is_abstain(X[k])), float(is_abstain(D[k]))) for k in A], 75),
             "H2 answerable (D higher)": ([(em(D, k), em(X, k)) for k in A], 75),
             "unanswerable (D higher)": ([(em(D, k), em(X, k)) for k in U], 75),
             "overall D vs ABSTAIN": ([(em(D, k), float(not k[1])) for k in by], 150)}
    for name, (rows, n) in comps.items():
        pa = sum(a > b for a, b in rows) / len(rows)
        pb = sum(b > a for a, b in rows) / len(rows)
        hit = dirn = 0
        for _ in range(4000):
            x = y = 0
            for _ in range(n):
                u = rng.random()
                x += u < pa
                y += pa <= u < pa + pb
            hit += x > y and p_two(x, y) < 0.05
            dirn += x > y
        print(f"{be:6s} {name:28s} rates {pa:.3f}/{pb:.3f} (expected diff on {n} items {n * (pa - pb):+.1f}) | "
              f"power {hit / 4000:.2f}, P(direction correct) {dirn / 4000:.2f}")
