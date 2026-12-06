"""Rule-variant simulation on existing dev3 records (no model call). Definitions written before computing:
docs/rule_variants_sim.md. M stays D; nothing here is adopted. Variants are chosen on the same dev3 as the diagnosis
(docs/headroom_analysis.md), so any gain shown here may be an overestimate.

  V2  skip a bridge whose step question is similar (token F1 >= 0.5) to the last step's question (rule at the last step + final check)
  V3  the bridge's own source paragraph counts when it is the step's top-1 search result (rule)
  V4  final check requires only the bridges written as #j in the last step's plan question (fallback: depends_on)
  V7  abstain when no plan step has depends_on
  V8  also accept core-name forms of a bridge (rule + final check)
  C1 = V2+V3+V8, C2 = V2+V3+V4+V7+V8
Rule variants change only the abstain decision after research; whether research happens follows D's rule, so DNOEARLY
(same research, no early abstain) is the continuation for D items that D early-abstained but a variant lets through.

Usage: python simulate_rule_variants.py"""
import json
import random
import re
import sys
from collections import Counter
from math import comb

sys.path.insert(0, "/root/vtool/agent")
sys.path.insert(0, "/root/vtool/eval")
from common import SearchTool, load_split, normalize  # noqa: E402
from m_proto import mentions  # noqa: E402
from scoring_v2 import is_abstain, score_item  # noqa: E402

ROOT = "/root/vtool"
R = f"{ROOT}/port/runs/dev3full_local_"
VARIANTS = {"BASE": set(), "V2": {"V2"}, "V3": {"V3"}, "V4": {"V4"}, "V7": {"V7"}, "V8": {"V8"},
            "C1": {"V2", "V3", "V8"}, "C2": {"V2", "V3", "V4", "V7", "V8"}}
SIM_T, LONG_WORDS = 0.5, 8
PLACE = r"(?:state|city|town|county|province|region|country|island|village|district)"
SUFFIX = re.compile(r"^(?:[IVX]+|Jr\.?|Sr\.?)$")


class SelfCheckError(RuntimeError):
    pass


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


items, pools = load_split(f"{ROOT}/dev3")
tool = SearchTool(pools)
BY = {(i["id"], i["answerable"]): i for i in items}
RUNS = {c: {(r["id"], r["answerable"]): r for r in jl(f"{R}{c}_trace.jsonl")} for c in ("D", "A", "DNOEARLY")}
for c, recs in RUNS.items():
    plain = {(r["id"], r["answerable"]): r["pred"] for r in jl(f"{R}{c}.jsonl")}
    if set(recs) != set(BY) or any(plain[k] != recs[k]["pred"] for k in BY):
        raise SelfCheckError(f"{c}: item set or run/trace pred mismatch")
AK = sorted(k for k in BY if k[1])
UK = sorted(k for k in BY if not k[1])
IDS = sorted({k[0] for k in BY})


def ptext(p):
    return p["title"] + " " + p["paragraph_text"]


# ---------------- variant pieces ----------------
def similar(q1, q2):
    a = normalize(re.sub(r"#\d+", " ", q1)).split()
    b = normalize(re.sub(r"#\d+", " ", q2)).split()
    common = sum((Counter(a) & Counter(b)).values())
    if not common:
        return False
    p, r = common / len(a), common / len(b)
    return 2 * p * r / (p + r) >= SIM_T


def core_forms(b):
    toks = b.split()
    if len(toks) > LONG_WORDS:
        return []
    out = []
    m = re.match(rf"^(?:the\s+)?(?:.*\s)?{PLACE}\s+of\s+(.+)$", b, re.I)
    if m:
        out.append(m.group(1))
    if len(toks) >= 3 and all(t[:1].isupper() for t in toks):
        last = " ".join(toks[-2:]) if SUFFIX.match(toks[-1]) else toks[-1]
        if last != " ".join(toks[1:]):
            out.append(toks[0] + " " + last)
        out.append(toks[0][0] + ". " + " ".join(toks[1:]))
    return out


def ment(text, b, V):
    return mentions(text, b, by_part=True) or ("V8" in V and any(mentions(text, f) for f in core_forms(b)))


def plan_of(tr):
    return tr.get("plan") or []


def bad_after_research(c, k, tr, n, V):
    """Rule at step n of trace tr: (baseline bad on top, baseline bad after research, variant bad after research)."""
    it = BY[k]
    P = pools[it["pool_id"]]["paragraphs"]
    rec = tr["steps"][n - 1]
    plan = plan_of(tr)
    ans = {s["n"]: s.get("answer") for s in tr["steps"] if s["n"] < n}
    src = {s["n"]: s.get("source") for s in tr["steps"] if s["n"] < n}
    top = [P[i] for i in rec["top"]]

    def bad(paras, V):
        out = []
        for j in rec["depends_on"]:
            b, s = ans.get(j), src.get(j)
            if not b or b == "NONE":
                out.append(j)
                continue
            if "V2" in V and n == len(plan) and similar(plan[j - 1]["q"], plan[-1]["q"]):
                continue
            if mentions(it["question"], b):                       # question-entity exclusion (D and A: on)
                continue
            own_ok = "V3" in V and s is not None and rec["top"] and rec["top"][0] == s
            if not any(ment(ptext(p), b, V) for p in paras if s is None or p["idx"] != s or own_ok):
                out.append(j)
        return out

    b0 = bad(top, set())
    paras = top
    if b0:
        seen = {p["idx"] for p in top}
        paras = list(top)
        for j in b0:
            if ans.get(j) not in (None, "NONE"):
                for p in tool.search(it["pool_id"], ans[j]):
                    if p["idx"] not in seen:
                        seen.add(p["idx"])
                        paras.append(p)
    return b0, bad(paras, set()), bad(paras, V)


def first_fire(c, k, tr, upto, V):
    """First step <= upto where the variant rule (after research) fires, else None."""
    for rec in tr["steps"][:upto]:
        if rec["depends_on"] and bad_after_research(c, k, tr, rec["n"], V)[2]:
            return rec["n"]
    return None


def final_pred(k, tr, reader_pred, retrieved, V):
    plan = plan_of(tr)
    if not plan:
        return reader_pred
    last = plan[-1]
    deps = list(last["depends_on"])
    if "V4" in V:
        refs = {int(m) for m in re.findall(r"#(\d+)", last["q"])}
        if refs:
            deps = [j for j in deps if j in refs]
    if "V2" in V:
        deps = [j for j in deps if not similar(plan[j - 1]["q"], last["q"])]
    ans = {s["n"]: s.get("answer") for s in tr["steps"]}
    br = [ans[j] for j in deps if ans.get(j) not in (None, "NONE")]
    if not br:
        return reader_pred
    P = pools[BY[k]["pool_id"]]["paragraphs"]
    ok = any(mentions(ptext(P[i]), reader_pred, by_part=True) and all(ment(ptext(P[i]), b, V) for b in br) for i in retrieved)
    return reader_pred if ok else "unanswerable"


def reader_pred_of(r):
    return (r["trace"].get("final_check") or {}).get("reader_pred", r["pred"])


def prefix_match(t1, t2, n):
    if t1.get("plan") != t2.get("plan") or len(t2["steps"]) < n:
        return False
    for a, b in zip(t1["steps"][:n - 1], t2["steps"][:n - 1]):
        if any(a.get(f) != b.get(f) for f in ("q", "top", "answer", "source")):
            return False
    a, b = t1["steps"][n - 1], t2["steps"][n - 1]
    return a["q"] == b["q"] and a["top"] == b["top"]


def simulate(c, V, fill_from_dnoearly):
    """-> {key: (pred, status)}; status: v7 | own | own_abstain | dnoearly | unrepro"""
    out = {}
    N = RUNS["DNOEARLY"]
    for k, r in RUNS[c].items():
        tr = r["trace"]
        if "V7" in V and not any(s["depends_on"] for s in plan_of(tr)):
            out[k] = ("unanswerable", "v7")
            continue
        n0 = tr.get("early_abstain_at")
        if n0 is None:
            f = first_fire(c, k, tr, len(tr["steps"]), V)
            out[k] = ("unanswerable", "own_abstain") if f else (final_pred(k, tr, reader_pred_of(r), r["retrieved"], V), "own")
            continue
        if first_fire(c, k, tr, n0, V):
            out[k] = ("unanswerable", "own_abstain")
            continue
        if fill_from_dnoearly and prefix_match(tr, N[k]["trace"], n0):
            nt = N[k]["trace"]
            f = first_fire("DNOEARLY", k, nt, len(nt["steps"]), V)
            out[k] = ("unanswerable", "dnoearly") if f else (final_pred(k, nt, reader_pred_of(N[k]), N[k]["retrieved"], V), "dnoearly")
        else:
            out[k] = (r["pred"], "unrepro")
    return out


# ---------------- self-checks ----------------
def self_checks():
    info = {}
    for c in ("D", "A"):
        base = simulate(c, set(), fill_from_dnoearly=False)
        bad = [k for k in BY if base[k][0] != RUNS[c][k]["pred"] or base[k][1] == "unrepro"]
        wrong_step = [k for k, r in RUNS[c].items() if "early_abstain_at" in r["trace"]
                      and first_fire(c, k, r["trace"], r["trace"]["early_abstain_at"], set()) != r["trace"]["early_abstain_at"]]
        if bad or wrong_step:
            raise SelfCheckError(f"{c}: baseline does not reproduce the record: {len(bad)} preds, {len(wrong_step)} steps, e.g. {(bad + wrong_step)[:3]}")
        info[c] = Counter(s for _, s in base.values())
    # 2. D early items that can be continued from DNOEARLY: baseline fires at the same step there
    N = RUNS["DNOEARLY"]
    cont = mism = 0
    for k, r in RUNS["D"].items():
        n0 = r["trace"].get("early_abstain_at")
        if n0 and prefix_match(r["trace"], N[k]["trace"], n0):
            cont += 1
            nt = N[k]["trace"]
            if first_fire("DNOEARLY", k, nt, len(nt["steps"]), set()) != n0 or not nt["steps"][n0 - 1].get("chain_broken"):
                mism += 1
    if mism:
        raise SelfCheckError(f"DNOEARLY continuation: baseline fires elsewhere on {mism}/{cont} items")
    # 3. reference: identical traces, same reader answer?
    same = agree = 0
    for k, r in RUNS["D"].items():
        if "early_abstain_at" in r["trace"]:
            continue
        a, b = r["trace"], N[k]["trace"]
        if a.get("plan") == b.get("plan") and len(a["steps"]) == len(b["steps"]) and all(
                x.get(f) == y.get(f) for x, y in zip(a["steps"], b["steps"]) for f in ("q", "top", "answer", "source")):
            same += 1
            agree += reader_pred_of(r) == reader_pred_of(N[k])
    return info, cont, (same, agree)


# ---------------- metrics and comparison (as analyze_dlite.py / analyze_ablations.py) ----------------
def p_two(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def em_of(preds):
    return {k: score_item(preds[k], BY[k])["em"] for k in BY}


def metrics(preds):
    e = em_of(preds)
    return {"overall": sum(e.values()), "answerable": sum(e[k] for k in AK), "unanswerable": sum(e[k] for k in UK),
            "false_abstain": sum(is_abstain(preds[k]) for k in AK)}


def compare(base, var, seed=0):
    eb, ev = em_of(base), em_of(var)
    w = sum(ev[k] > eb[k] for k in BY); l = sum(ev[k] < eb[k] for k in BY)
    rng = random.Random(seed)
    diffs = sorted(sum(ev[(i, t)] - eb[(i, t)] for i in (rng.choice(IDS) for _ in IDS) for t in (True, False)) for _ in range(10000))
    return {"d": sum(ev.values()) - sum(eb.values()), "lo": diffs[249], "hi": diffs[9749], "w": w, "l": l, "p": p_two(w, l),
            "a_gain": sum(ev[k] > eb[k] for k in AK), "a_loss": sum(ev[k] < eb[k] for k in AK),
            "u_gain": sum(ev[k] > eb[k] for k in UK), "u_loss": sum(ev[k] < eb[k] for k in UK)}


def main():
    info, cont, (same, agree) = self_checks()
    print("== self-checks (passed)")
    print(f"1. baseline reproduces the recorded predictions, 600/600: D {dict(info['D'])} | A {dict(info['A'])}")
    print(f"2. D early-abstained items continuable from DNOEARLY: {cont}; baseline fires at the same step there on all")
    print(f"3. (reference) D reader items with a trace identical to DNOEARLY: {same}; same reader answer {agree}")

    D_rec = {k: r["pred"] for k, r in RUNS["D"].items()}
    A_rec = {k: r["pred"] for k, r in RUNS["A"].items()}
    m = metrics(D_rec)
    print(f"\nrecorded D: overall {m['overall']:.0f} answerable {m['answerable']:.0f} unanswerable {m['unanswerable']:.0f} false abstain {m['false_abstain']}")
    m = metrics(A_rec)
    print(f"recorded A: overall {m['overall']:.0f} answerable {m['answerable']:.0f} unanswerable {m['unanswerable']:.0f} false abstain {m['false_abstain']}")
    rows = [("D", "D", True), ("A", "A (main: A early abstains not continued)", False), ("A", "A (reference: continued with DNOEARLY = D reader)", True)]
    for c, label, fill in rows:
        own = D_rec if c == "D" else A_rec
        print(f"\n== {label}")
        print("var  overall ans unans fa | vs D: diff [95%] (better/worse, p) | ans +gain/-loss  unans +gain/-loss | "
              + ("vs A rec: diff ans unans | " if c == "A" else "") + "unrepro (ans/unans) | via DNOEARLY | v7")
        for name, V in VARIANTS.items():
            sim = simulate(c, V, fill)
            preds = {k: v[0] for k, v in sim.items()}
            mm, cd = metrics(preds), compare(D_rec, preds)
            st = Counter(v[1] for v in sim.values())
            ur_a = sum(sim[k][1] == "unrepro" for k in AK); ur_u = sum(sim[k][1] == "unrepro" for k in UK)
            line = (f"{name:4s} {mm['overall']:4.0f} {mm['answerable']:3.0f} {mm['unanswerable']:4.0f} {mm['false_abstain']:3d} | "
                    f"{cd['d']:+4.0f} [{cd['lo']:+.0f}, {cd['hi']:+.0f}] ({cd['w']}/{cd['l']}, p={cd['p']:.2g}) | "
                    f"+{cd['a_gain']}/-{cd['a_loss']}  +{cd['u_gain']}/-{cd['u_loss']} | ")
            if c == "A":
                ca = compare(own, preds)
                line += f"{ca['d']:+.0f} ans +{ca['a_gain']}/-{ca['a_loss']} unans +{ca['u_gain']}/-{ca['u_loss']} | "
            line += f"{ur_a}/{ur_u} | {st['dnoearly']} | {st['v7']}"
            print(line)


if __name__ == "__main__":
    main()
