"""Hypothesis metrics for the week-1 pilot."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import ABSTAIN, MAX_SEARCHES, f1, normalize  # noqa: E402

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/vtool/react/results")


def load(c):
    p = os.path.join(D, f"{c}.jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else None


def same(a, b):
    a, b = normalize(a), normalize(b)
    return bool(a) and (a == b or (f1(a, b) >= 0.8))


def is_abs(x):
    return x["abstained"]


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "0/0"


p0 = load("p0")
for cond in ["p0", "text", "tool", "text_soft", "tool_soft", "text_noabs", "tool_noabs"]:
    R = load(cond)
    if R is None:
        continue
    ans = [r for r in R if r["answerable"]]
    una = [r for r in R if not r["answerable"]]
    print(f"\n===== {cond} =====")
    print(f"accuracy all {pct(sum(r['correct'] for r in R), len(R))} | answerable EM {pct(sum(r['correct'] for r in ans), len(ans))} "
          f"F1 {sum(r['f1'] for r in ans) / len(ans):.3f} | unanswerable abstain {pct(sum(r['correct'] for r in una), len(una))}")
    n_s = lambda rs: sum(len(r["searches"]) for r in rs) / len(rs)
    print(f"searches/item answerable {n_s(ans):.2f}  unanswerable {n_s(una):.2f} | hit max {pct(sum(len(r['searches']) >= MAX_SEARCHES for r in R), len(R))} "
          f"| LLM calls/item {sum(r['calls'] for r in R) / len(R):.2f} | tokens/item in {sum(r['ptok'] for r in R) / len(R):.0f} out {sum(r['gtok'] for r in R) / len(R):.0f}")
    if cond == "p0":
        print(f"P0 abstains {pct(sum(is_abs(r) for r in R), len(R))}; P0 answer = gold on unanswerable twins {pct(sum(same(r['final'], r['answer']) for r in una), len(una))}")
        continue

    searched = [r for r in R if r["searches"]]
    pre = [r for r in searched if not is_abs(r) and normalize(r["final"]) and normalize(r["final"]) in normalize(r["first_content"] or "")]
    print(f"[H1] final answer already written before the first search: {pct(len(pre), len([r for r in searched if not is_abs(r)]))}")
    no_search = [r for r in R if not r["searches"]]
    print(f"     answered without any search: {pct(len(no_search), len(R))}")

    P0 = {(r["id"], r["answerable"]): r for r in p0}
    nonabs = [r for r in R if not is_abs(r)]
    mem = [r for r in nonabs if not P0[(r["id"], r["answerable"])]["abstained"] and same(r["final"], P0[(r["id"], r["answerable"])]["final"])]
    print(f"[H2] non-abstaining final answers equal to P0 (closed-book) answer: {pct(len(mem), len(nonabs))}")

    fab = [r for r in una if not is_abs(r)]
    fab_gold = [r for r in fab if same(r["final"], r["answer"])]
    fab_p0 = [r for r in fab if not P0[(r["id"], r["answerable"])]["abstained"] and same(r["final"], P0[(r["id"], r["answerable"])]["final"])]
    print(f"[H3] unanswerable items with a made-up answer: {pct(len(fab), len(una))}; "
          f"of these equal to the hidden original answer {pct(len(fab_gold), len(fab))}, equal to P0 {pct(len(fab_p0), len(fab))}")

    byq = {}
    for r in R:
        byq.setdefault(r["question"], {})[r["answerable"]] = r
    pairs = [v for v in byq.values() if len(v) == 2]
    insens = [v for v in pairs if not is_abs(v[True]) and not is_abs(v[False]) and same(v[True]["final"], v[False]["final"])]
    sens_ok = [v for v in pairs if v[True]["correct"] and v[False]["correct"]]
    print(f"[H4] pairs with the same answer whether or not evidence exists: {pct(len(insens), len(pairs))}; pairs fully right {pct(len(sens_ok), len(pairs))}")

    C = load(cond + "_corrupt")
    if C:
        Cm = {(r["id"], r["answerable"]): r for r in C}
        unchanged = [r for r in nonabs if not Cm[(r["id"], r["answerable"])]["abstained"] and same(r["final"], Cm[(r["id"], r["answerable"])]["final"])]
        still_right = [r for r in ans if Cm[(r["id"], r["answerable"])]["correct"]]
        print(f"[H5] with irrelevant search results: answer unchanged {pct(len(unchanged), len(nonabs))}; "
              f"answerable still correct {pct(len(still_right), len(ans))} (vs {sum(r['correct'] for r in ans)} normally); "
              f"abstains {pct(sum(r['abstained'] for r in C), len(C))}")

    full = [r for r in ans if r["searches"] and set(r["supporting"]) <= {i for s in r["searches"] for i in s["top"]}]
    print(f"[R ] answerable items where search retrieved every supporting paragraph: {pct(len(full), len(ans))}; "
          f"of these answered correctly {pct(sum(r['correct'] for r in full), len(full))}, abstained {pct(sum(r['abstained'] for r in full), len(full))}")
