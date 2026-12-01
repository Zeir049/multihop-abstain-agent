"""dev3 full on the Colab configuration (Ollama Q4_K_M, sequential): plan §6 direction checks, AWQ comparison, noise (§8).
Report only. Scoring v2. Usage: python analyze_dev3full.py [TAG]"""
import json
import random
import sys
from collections import Counter
from math import comb

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import is_abstain, score_item  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "local"
R, F = "/root/vtool/port/runs", "/root/vtool/agent/runs/dev3"
load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
ids = sorted({k[0] for k in by})
A = [k for k in by if k[1]]


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summ(pr):
    em = {k: score_item(pr[k], by[k])["em"] for k in by}
    ansf = sum(score_item(pr[(i, True)], by[(i, True)])["f1"] for i in ids
               if not is_abstain(pr[(i, True)]) and is_abstain(pr[(i, False)]))
    return em, {"overall": sum(em.values()), "answerable": sum(em[k] for k in A),
                "unanswerable": sum(em[k] for k in by if not k[1]), "false_abstain": sum(is_abstain(pr[k]) for k in A),
                "pair_joint": sum(em[(i, True)] == 1 and em[(i, False)] == 1 for i in ids),
                "AnSf": round(100 * ansf / len(ids), 2), "empty": sum(pr[k].strip() == "" for k in by)}


def compare(nA, a, nB, b, seed=0):
    emA, emB = summ(a)[0], summ(b)[0]
    w = sum(emA[k] > emB[k] for k in by); l = sum(emA[k] < emB[k] for k in by)
    fw = sum(not is_abstain(a[k]) and is_abstain(b[k]) for k in A); fl = sum(is_abstain(a[k]) and not is_abstain(b[k]) for k in A)
    aw = sum(emA[k] > emB[k] for k in A); al = sum(emA[k] < emB[k] for k in A)
    rng = random.Random(seed)
    diffs = sorted(sum(emA[(i, t)] - emB[(i, t)] for i in (rng.choice(ids) for _ in ids) for t in (True, False))
                   for _ in range(10000))
    d = sum(emA.values()) - sum(emB.values())
    print(f"{nA} vs {nB}: overall {d:+.0f} [{diffs[249]:+.0f}, {diffs[9749]:+.0f}] ({nA} better {w}, worse {l}, p={p_two(w, l):.2g})"
          f" | H1 false abstain {nA} fewer {fw}, more {fl}, p={p_two(fw, fl):.2g}"
          f" | H2 answerable {nA} better {aw}, worse {al}, p={p_two(aw, al):.2g}")
    return d, fw - fl, aw - al


pred = lambda p: {k: r["pred"] for k, r in load(p).items()}  # noqa: E731
O = {c: pred(f"{R}/dev3full_{TAG}_{c}.jsonl") for c in ("ABSTAIN", "P1", "P1FIX", "D")}
REP = {c: pred(f"{R}/dev3full_{TAG}_{c}_rep.jsonl") for c in ("P1FIX", "D")}
AWQ = {"P1": pred(f"{F}/p1_text_strict.jsonl"), "P1FIX": pred(f"{F}/p1fix_text_strict.jsonl"),
       "D": pred(f"{F}/m3_research_qent_fc.jsonl")}

print("== Ollama Q4_K_M, sequential, dev3 full (scoring v2)")
S = {}
for c, pr in list(O.items()) + [(c + "_rep", p) for c, p in REP.items()]:
    S[c] = summ(pr)[1]
    print(f"{c:10s}", S[c])
print("\n== AWQ (vLLM offline, frozen), same items (scoring v2)")
for c, pr in AWQ.items():
    print(f"{c:10s}", summ(pr)[1])

print("\n== plan §6 direction checks (fixed before the run)")
d, h1, h2 = compare("D", O["D"], "P1-fix", O["P1FIX"])
checks = [("1. D overall > P1-fix overall", S["D"]["overall"] > S["P1FIX"]["overall"]),
          ("2. D overall > ABSTAIN overall", S["D"]["overall"] > S["ABSTAIN"]["overall"]),
          ("3. D false abstain < P1-fix false abstain (H1)", S["D"]["false_abstain"] < S["P1FIX"]["false_abstain"]),
          ("4. D answerable > P1-fix answerable (H2)", S["D"]["answerable"] > S["P1FIX"]["answerable"])]
for t, ok in checks:
    print(f"   {t}: {'holds' if ok else 'REVERSED'}")
compare("D", O["D"], "ABSTAIN", O["ABSTAIN"])
compare("D", O["D"], "P1 frozen", O["P1"])
print("   repeat runs (same check on the 2nd sequential run):")
compare("D_rep", REP["D"], "P1-fix_rep", REP["P1FIX"])

print("\n== noise: 2nd sequential run vs 1st (same config)")
for c in ("P1FIX", "D"):
    a, b = O[c], REP[c]
    same = sum(a[k] == b[k] for k in by)
    sa = sum(is_abstain(a[k]) == is_abstain(b[k]) for k in by)
    ea, eb = summ(a)[0], summ(b)[0]
    print(f"{c}: same pred {same}/600 ({same / 6:.1f}%), same abstain decision {sa}/600, "
          f"overall {sum(ea.values()):.0f} vs {sum(eb.values()):.0f}, items whose correctness flipped {sum(ea[k] != eb[k] for k in by)}")

print("\n== Ollama vs AWQ, item level (same items)")
for c in ("P1", "P1FIX", "D"):
    a, b = O[c], AWQ[c]
    same = sum(a[k] == b[k] for k in by)
    sa = sum(is_abstain(a[k]) == is_abstain(b[k]) for k in by)
    ea, eb = summ(a)[0], summ(b)[0]
    print(f"{c}: same pred {same}/600 ({same / 6:.1f}%), same abstain decision {sa}/600, correctness flipped {sum(ea[k] != eb[k] for k in by)}")
    compare(f"{c}[Ollama]", a, f"{c}[AWQ]", b)

print("\n== where D first diverges, Ollama vs AWQ (traces)")
DT, DA = load(f"{R}/dev3full_{TAG}_D_trace.jsonl"), load(f"{F}/m3_research_qent_fc_trace.jsonl")
first = Counter()
for k in by:
    t, u = DT[k]["trace"], DA[k]["trace"]
    if DT[k]["pred"] == DA[k]["pred"] and t.get("plan") == u.get("plan"):
        first["same plan, same pred"] += 1
        continue
    if t.get("plan") != u.get("plan"):
        first["plan (1st call)"] += 1
        continue
    for s, v in zip(t.get("steps", []), u.get("steps", [])):
        if s.get("answer") != v.get("answer") or s.get("q") != v.get("q"):
            first[f"step {s['n']} extract"] += 1
            break
    else:
        first["later (early abstain / final check / answer)"] += 1
print(dict(first))
P1T, P1A = load(f"{R}/dev3full_{TAG}_P1FIX_trace.jsonl"), load(f"{F}/p1fix_text_strict_trace.jsonl")
q = lambda tr: (tr["searches"] if isinstance(tr, dict) else tr)[:1]  # noqa: E731
fq = sum([x.get("query") for x in q(P1T[k]["trace"])] == [x.get("query") for x in q(P1A[k]["trace"])] for k in by)
print(f"P1-fix same first action (1st LLM call), Ollama vs AWQ: {fq}/600")

print("\n== stability (side observation, plan §6): same pred under each perturbation, D vs P1-fix")
for nm, ra, rb in (("backend Ollama vs AWQ", O, AWQ), ("2nd sequential run", O, REP)):
    print(f"   {nm}: D {sum(ra['D'][k] == rb['D'][k] for k in by)}/600, P1-fix {sum(ra['P1FIX'][k] == rb['P1FIX'][k] for k in by)}/600")
