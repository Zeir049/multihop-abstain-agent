"""(P1prime, scoring v2) Power of the two-sided exact sign test (alpha 0.05) on the 75-pair eval set, using dev3 per-item discordance rates."""

import json
import random
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
L = lambda c: {(r["id"], r["answerable"]): r["pred"] for r in map(json.loads, open(f"/root/vtool/agent/runs/dev3/{c}.jsonl", encoding="utf-8"))}  # noqa: E731
P1, D = L("p1_text_strict"), L("m3_research_qent_fc")
P1 = {k: ("unanswerable" if v.strip() == "" else v) for k, v in P1.items()}  # P1prime: empty -> abstain
em = lambda p, k: score_item(p, items[k])["em"]  # noqa: E731
A = [k for k in items if k[1]]
comps = {
    "false abstention (D fewer)": [(float(is_abstain(P1[k])), float(is_abstain(D[k]))) for k in A],
    "answerable EM (D higher)": [(em(D[k], k), em(P1[k], k)) for k in A],
    "overall EM D vs P1": [(em(D[k], k), em(P1[k], k)) for k in items],
    "overall EM D vs ABSTAIN": [(em(D[k], k), em("unanswerable", k)) for k in items],
}
rng = random.Random(0)
for name, rows in comps.items():
    pa = sum(a > b for a, b in rows) / len(rows)
    pb = sum(b > a for a, b in rows) / len(rows)
    n = 75 * (2 if name.startswith("overall") else 1)
    hit = dirn = 0
    for _ in range(4000):
        x = y = 0
        for _ in range(n):
            u = rng.random()
            x += u < pa
            y += pa <= u < pa + pb
        hit += x > y and p_two(x, y) < 0.05
        dirn += x > y
    print(f"{name:28s} dev3 rates {pa:.3f}/{pb:.3f} | 75 pairs: power {hit / 4000:.2f}, P(direction correct) {dirn / 4000:.2f}")
