"""Evaluation set, local main result (docs/platform_decision_2026-11-30.md), analysed exactly as docs/eval_analysis_plan.md §7.
Scoring v2. Per order (o0, o41, o42): each condition vs D on the same item pairs (exact sign test, paired bootstrap 95%,
10,000 resamples). Then the mean and range over the three orders. Orders are not pooled into one test.
Direction judgment (§7): over the three-order mean, D > P1-fix in overall, answerable and pair-joint, and D false abstain
< P1-fix false abstain. Also: the 7 pool-leak-risk pairs excluded (§7), cost table (local; T4 for session 1's conditions).
Usage: python analyze_eval.py [colab_runs_dir]
  EVAL_RUNS=<dir> analyses another run folder (e.g. the Colab T4 runs) the same way; only conditions whose three run files
  exist there are analysed (2026-11-30, for the T4 supplementary output; the local output is unchanged)."""
import json
import os
import random
import re
import sys
from math import comb
from statistics import mean

sys.path.insert(0, "/root/vtool/eval")
from build_eval import load_pairs, missing_paras  # noqa: E402
from scoring import normalize  # noqa: E402
from scoring_v2 import is_abstain, score_item  # noqa: E402

R = os.environ.get("EVAL_RUNS", "/root/vtool/port/runs")
COLAB = sys.argv[1] if len(sys.argv) > 1 else None
ORDERS = ("o0", "o41", "o42")
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/eval/eval_set/items.jsonl", encoding="utf-8"))}
ids = sorted({k[0] for k in by})
A = [k for k in by if k[1]]
U = [k for k in by if not k[1]]
NAMES = {"D": "D", "DNOFC": "D - final chain check", "DNOQENT": "D - question-entity exclusion", "DNOEARLY": "D - early abstain",
         "A": "A (CoT reader)", "P1FIX": "P1-fix", "SOFTFIX": "soft P1-fix", "P1": "frozen P1", "P0": "P0", "ABSTAIN": "ABSTAIN"}
RUN = [c for c in NAMES if c != "DNOFC" and all(os.path.exists(f"{R}/eval_{o}_{c}.jsonl") for o in ORDERS)]
NAMES = {c: n for c, n in NAMES.items() if c in RUN or (c == "DNOFC" and "D" in RUN)}


def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(path):
    return {(r["id"], r["answerable"]): r for r in map(json.loads, open(path, encoding="utf-8"))}


# --- the 7 pool-leak-risk pairs: same rule as agent/check_pool_leaks.py (removed-hop answer appears in the pool only) ---
def has(text, ans):
    a = normalize(ans)
    return bool(a) and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", normalize(text)) is not None


pairs = load_pairs("/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl")[0]
pools = {p["pool_id"]: p for p in map(json.loads, open("/root/vtool/eval/eval_set/pools.jsonl", encoding="utf-8"))}
RISK = set()
for k, it in by.items():
    if it["answerable"]:
        continue
    r = pairs[it["id"]]
    miss_idx = {p["idx"] for p in missing_paras(r)}
    hops = [s for s in r[True]["question_decomposition"] if s.get("paragraph_support_idx") in miss_idx]
    if not hops:
        continue
    own = " ".join(p["title"] + " " + p["paragraph_text"] for p in r[False]["paragraphs"])
    pool = " ".join(p["title"] + " " + p["paragraph_text"] for p in pools[it["pool_id"]]["paragraphs"])
    ans = [s["answer"] for s in hops]
    if any(has(pool, a) for a in ans) and not any(has(own, a) for a in ans):
        RISK.add(it["id"])

# --- load runs ---
runs = {}
for o in ORDERS:
    runs[o] = {c: load(f"{R}/eval_{o}_{c}.jsonl") for c in RUN}
    tr = load(f"{R}/eval_{o}_D_trace.jsonl")
    runs[o]["DNOFC"] = {k: {**r, "pred": ((tr[k]["trace"] or {}).get("final_check") or {}).get("reader_pred", r["pred"])}
                        for k, r in runs[o]["D"].items()}
    for c, rr in runs[o].items():
        assert set(rr) == set(by), (o, c, len(rr))


def em_of(p):
    return {k: score_item(p[k]["pred"], by[k])["em"] for k in by}


def row(p, keep=None):
    ks = [k for k in by if keep is None or k[0] in keep]
    ii = sorted({k[0] for k in ks})
    e = em_of(p)
    a = [k for k in ks if k[1]]
    u = [k for k in ks if not k[1]]
    answered = [k for k in ks if not is_abstain(p[k]["pred"])]
    abst = [k for k in ks if is_abstain(p[k]["pred"])]
    ansf = sum(score_item(p[(i, True)]["pred"], by[(i, True)])["f1"] for i in ii
               if not is_abstain(p[(i, True)]["pred"]) and is_abstain(p[(i, False)]["pred"]))
    hop = {}
    for h in ("2", "3", "4"):
        hk = [k for k in a if k[0].startswith(h)]
        hop[h] = f"{sum(e[k] for k in hk):.0f}/{len(hk)}"
    return {"overall": sum(e[k] for k in ks), "answerable": sum(e[k] for k in a), "unanswerable": sum(e[k] for k in u),
            "false_abstain": sum(is_abstain(p[k]["pred"]) for k in a),
            "pair_joint": sum(e[(i, True)] == 1 and e[(i, False)] == 1 for i in ii), "AnSf": round(100 * ansf / len(ii), 1),
            "answered": len(answered), "acc_answered": sum(e[k] for k in answered),
            "abst_prec": sum(not k[1] for k in abst), "abstained": len(abst), "abst_recall": sum(is_abstain(p[k]["pred"]) for k in u),
            "hop_answerable": hop, "empty": sum(p[k]["pred"].strip() == "" for k in ks)}


def compare(a, b, seed):
    ea, eb = em_of(a), em_of(b)
    w = sum(ea[k] > eb[k] for k in by); l = sum(ea[k] < eb[k] for k in by)
    aw = sum(ea[k] > eb[k] for k in A); al = sum(ea[k] < eb[k] for k in A)
    uw = sum(ea[k] > eb[k] for k in U); ul = sum(ea[k] < eb[k] for k in U)
    fa = sum(is_abstain(b[k]["pred"]) and not is_abstain(a[k]["pred"]) for k in A)   # D answers where other abstains
    fb = sum(is_abstain(a[k]["pred"]) and not is_abstain(b[k]["pred"]) for k in A)
    rng = random.Random(seed)
    diffs = sorted(sum(ea[(i, t)] - eb[(i, t)] for i in (rng.choice(ids) for _ in ids) for t in (True, False)) for _ in range(10000))
    return {"d": sum(ea.values()) - sum(eb.values()), "lo": diffs[249], "hi": diffs[9749], "w": w, "l": l, "p": p_two(w, l),
            "ad": aw - al, "ap": p_two(aw, al), "ud": uw - ul, "up": p_two(uw, ul), "fa": fa, "fb": fb, "fp": p_two(fa, fb)}


out = []
P = out.append
P(f"== evaluation set (75 pairs = 150 items per order), {os.environ.get('EVAL_LABEL', 'local RTX 3060')}, Ollama Q4_K_M sequential, scoring v2")
P(f"pool-leak-risk pairs (removed-hop answer appears only through pooling): {len(RISK)}")
S = {o: {c: row(runs[o][c]) for c in NAMES} for o in ORDERS}
KEYS = ("overall", "answerable", "unanswerable", "false_abstain", "pair_joint", "AnSf")
for o in ORDERS:
    P(f"\n-- order {o}")
    for c in NAMES:
        P(f"{NAMES[c]:32s} {S[o][c]}")
P("\n== mean [min, max] over the three orders")
M = {}
for c in NAMES:
    M[c] = {k: mean(S[o][c][k] for o in ORDERS) for k in KEYS}
    P(f"{NAMES[c]:32s} " + " | ".join(f"{k} {M[c][k]:.1f} [{min(S[o][c][k] for o in ORDERS)}, {max(S[o][c][k] for o in ORDERS)}]" for k in KEYS))

P("\n== each condition vs D, per order (exact sign test; paired bootstrap 95%, 10,000)")
CMP = {}
for c in [x for x in NAMES if x != "D"]:
    for j, o in enumerate(ORDERS):
        r = compare(runs[o]["D"], runs[o][c], seed=j)
        CMP[(c, o)] = r
        P(f"D vs {NAMES[c]:30s} {o:4s} overall {r['d']:+4.0f} [{r['lo']:+.0f}, {r['hi']:+.0f}] (D better {r['w']}, worse {r['l']}, p={r['p']:.2g})"
          f" | answerable {r['ad']:+d} (p={r['ap']:.2g}) | unanswerable {r['ud']:+d} (p={r['up']:.2g})"
          f" | false abstain D fewer {r['fa']}, more {r['fb']} (p={r['fp']:.2g})")
    ds = [CMP[(c, o)]["d"] for o in ORDERS]
    P(f"   mean overall difference {mean(ds):+.1f} [range {min(ds):+.0f}, {max(ds):+.0f}]")

P("\n== direction judgment (plan §7, three-order mean)")
checks = [("D > P1-fix, overall", M["D"]["overall"] > M["P1FIX"]["overall"]),
          ("D > P1-fix, answerable (H2)", M["D"]["answerable"] > M["P1FIX"]["answerable"]),
          ("D > P1-fix, pair joint", M["D"]["pair_joint"] > M["P1FIX"]["pair_joint"]),
          ("D false abstain < P1-fix false abstain (H1)", M["D"]["false_abstain"] < M["P1FIX"]["false_abstain"])]
for t, ok in checks:
    per = []
    P(f"   {t}: {'holds' if ok else 'REVERSED'}")
P(f"   all four hold: {all(ok for _, ok in checks)}")
P("   supplementary (reported only): " + "; ".join(
    f"D > {lab} overall {M['D']['overall'] > M[c]['overall']}" for c, lab in (("ABSTAIN", "ABSTAIN"), ("P1", "frozen P1"), ("SOFTFIX", "soft P1-fix"))
    if c in M))
P("   per order, D vs P1-fix: " + "; ".join(
    f"{o}: overall {S[o]['D']['overall'] - S[o]['P1FIX']['overall']:+.0f}, answerable {S[o]['D']['answerable'] - S[o]['P1FIX']['answerable']:+.0f}, "
    f"pair joint {S[o]['D']['pair_joint'] - S[o]['P1FIX']['pair_joint']:+.0f}, false abstain {S[o]['D']['false_abstain'] - S[o]['P1FIX']['false_abstain']:+.0f}"
    for o in ORDERS))

P(f"\n== excluding the {len(RISK)} pool-leak-risk pairs ({75 - len(RISK)} pairs), mean over orders")
for c in [x for x in ("D", "P1FIX", "SOFTFIX", "ABSTAIN", "P1") if x in RUN]:
    v = [row(runs[o][c], keep=set(ids) - RISK) for o in ORDERS]
    P(f"{NAMES[c]:32s} overall {mean(x['overall'] for x in v):.1f} | answerable {mean(x['answerable'] for x in v):.1f} | "
      f"unanswerable {mean(x['unanswerable'] for x in v):.1f} | false abstain {mean(x['false_abstain'] for x in v):.1f} | "
      f"pair joint {mean(x['pair_joint'] for x in v):.1f}")

P(f"\n== cost per item, {os.environ.get('EVAL_LABEL', 'local RTX 3060')} (450 items: 3 orders)")
for c in RUN:
    rs = [r for o in ORDERS for r in runs[o][c].values()]
    sm = [json.load(open(f"{R}/eval_{o}_{c}_summary.json")) for o in ORDERS]
    P(f"{NAMES[c]:32s} calls {mean(r['calls'] for r in rs):.2f} | in_tok {mean(r['ptok'] for r in rs):.0f} | out_tok {mean(r['gtok'] for r in rs):.0f}"
      f" | s/item {mean(float(r.get('latency_s') or 0) for r in rs):.2f} | max ctx need {max(r['ctx_need_max'] for r in rs)}"
      f" | max input counted {max(s['context']['max_input_counted'] for s in sm)} | peak device VRAM {max(s.get('peak_vram_gb', 0) for s in sm):.2f}GB")
if COLAB:
    P("\n== cost per item, Colab T4 session 1 (450 items)")
    for c in ("ABSTAIN", "P0", "P1FIX", "D"):
        rs = [r for o in ORDERS for r in load(f"{COLAB}/eval_{o}_{c}.jsonl").values()]
        sm = [json.load(open(f"{COLAB}/eval_{o}_{c}_summary.json")) for o in ORDERS]
        P(f"{NAMES[c]:32s} calls {mean(r['calls'] for r in rs):.2f} | in_tok {mean(r['ptok'] for r in rs):.0f} | out_tok {mean(r['gtok'] for r in rs):.0f}"
          f" | s/item {mean(float(r.get('latency_s') or 0) for r in rs):.2f} | max ctx need {max(r['ctx_need_max'] for r in rs)}"
          f" | max input counted {max(s['context']['max_input_counted'] for s in sm)} | peak device VRAM {max(s.get('peak_vram_gb', 0) for s in sm):.2f}GB")
print("\n".join(out))
