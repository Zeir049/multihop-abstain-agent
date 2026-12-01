"""dev3 full, Ollama Q4_K_M sequential (official config), scoring v2: every condition vs D on the same item pairs
(plan §3, 2026-11-29). Report only -- D is not changed whatever this shows. Usage: python analyze_ablations.py [TAG]"""
import json
import random
import sys
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "local"
R = f"/root/vtool/port/runs/dev3full_{TAG}_"
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
ids = sorted({k[0] for k in by})
A = [k for k in by if k[1]]
U = [k for k in by if not k[1]]
L = lambda c: {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{R}{c}.jsonl", encoding="utf-8"))}  # noqa: E731


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


runs = {c: L(c) for c in ("D", "ABSTAIN", "P0", "P1", "P1FIX", "SOFTFIX", "DNOQENT", "DNOEARLY", "A")}
dtr = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{R}D_trace.jsonl", encoding="utf-8"))}
# D - final check: the reader's answer before the check (no LLM call in the check), same run as D
runs["DNOFC"] = {k: {**r, "pred": ((dtr[k]["trace"] or {}).get("final_check") or {}).get("reader_pred", r["pred"])} for k, r in runs["D"].items()}
NAMES = {"D": "D", "DNOFC": "D - final chain check", "DNOQENT": "D - question-entity exclusion", "DNOEARLY": "D - early abstain",
         "A": "A (CoT reader)", "P1FIX": "P1-fix", "SOFTFIX": "soft P1-fix", "P1": "frozen P1", "P0": "P0", "ABSTAIN": "ABSTAIN"}
em = {c: {k: score_item(r[k]["pred"], by[k])["em"] for k in by} for c, r in runs.items()}


def row(c):
    p, e = runs[c], em[c]
    ansf = sum(score_item(p[(i, True)]["pred"], by[(i, True)])["f1"] for i in ids
               if not is_abstain(p[(i, True)]["pred"]) and is_abstain(p[(i, False)]["pred"]))
    n = len(p)
    return {"overall": sum(e.values()), "answerable": sum(e[k] for k in A), "unanswerable": sum(e[k] for k in U),
            "false_abstain": sum(is_abstain(p[k]["pred"]) for k in A),
            "pair_joint": sum(e[(i, True)] == 1 and e[(i, False)] == 1 for i in ids), "AnSf": round(100 * ansf / len(ids), 1),
            "calls": round(sum(r["calls"] for r in p.values()) / n, 2), "in_tok": round(sum(r["ptok"] for r in p.values()) / n),
            "out_tok": round(sum(r["gtok"] for r in p.values()) / n),
            "s_item": round(sum(float(r.get("latency_s") or 0) for r in p.values()) / n, 2) if c != "DNOFC" else "= D",
            "max_ctx": max(r["ctx_need_max"] for r in p.values())}


print("== dev3 full, Ollama Q4_K_M sequential, scoring v2 (600 items)")
for c in NAMES:
    print(f"{NAMES[c]:32s}", row(c))

print("\n== each condition vs D (same item pairs): exact sign test, paired bootstrap 95% (10,000)")
rng = random.Random(0)
for c in [x for x in NAMES if x != "D"]:
    a, b = em["D"], em[c]
    w = sum(a[k] > b[k] for k in by); l = sum(a[k] < b[k] for k in by)
    diffs = sorted(sum(a[(i, t)] - b[(i, t)] for i in (rng.choice(ids) for _ in ids) for t in (True, False)) for _ in range(10000))
    aw = sum(a[k] > b[k] for k in A); al = sum(a[k] < b[k] for k in A)
    uw = sum(a[k] > b[k] for k in U); ul = sum(a[k] < b[k] for k in U)
    fa = sum(is_abstain(runs[c][k]["pred"]) and not is_abstain(runs["D"][k]["pred"]) for k in A)
    fb = sum(is_abstain(runs["D"][k]["pred"]) and not is_abstain(runs[c][k]["pred"]) for k in A)
    print(f"D vs {NAMES[c]:30s} overall {sum(a.values()) - sum(b.values()):+4.0f} [{diffs[249]:+.0f}, {diffs[9749]:+.0f}] "
          f"(D better {w}, worse {l}, p={p_two(w, l):.2g}) | answerable {aw - al:+d} (p={p_two(aw, al):.2g}) | "
          f"unanswerable {uw - ul:+d} (p={p_two(uw, ul):.2g}) | false abstain D fewer {fa}, more {fb}")

print("\n== run-level signature events (from the run summaries)")
for c in ("D", "DNOQENT", "DNOEARLY", "A", "P0", "SOFTFIX"):
    try:
        s = json.load(open(f"{R}{c}_summary.json"))
        print(f"{NAMES[c]:32s} signature {s.get('signature_id')} ids in trace {s.get('signature_ids_in_trace')} events {s.get('events')}")
    except FileNotFoundError:
        print(f"{NAMES[c]:32s} no summary")
