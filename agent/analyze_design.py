"""Score design-set runs with the frozen scorer and diagnose M's bridge rule.

For M runs (trace has steps):
  - answerable items abstained by the rule (early stop) = rule false abstentions; classify each by whether the
    bridge it doubted matches a gold sub-answer (bridge right -> the next hop's evidence was not retrieved;
    bridge wrong -> extraction / decomposition error)
  - unanswerable items caught by the rule, by which hop lost its evidence (first / middle / last)
  - answerable failures overall: retrieval failure (not every supporting paragraph shown) vs reading failure
  - mean calls / tokens for answerable and unanswerable items
"""

import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "/root/vtool/eval")
from scoring import normalize, score_item, score_run, token_f1  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "design_set"
RUNS = f"/root/vtool/agent/runs/{SPLIT}"
items = [json.loads(l) for l in open(f"/root/vtool/eval/{SPLIT}/items.jsonl", encoding="utf-8")]
key = lambda x: (x["id"], bool(x["answerable"]))  # noqa: E731
item_by = {key(i): i for i in items}

raw_un = {}
for l in open("/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if not r["answerable"]:
        raw_un[r["id"]] = r


def missing_hop(iid):
    dec = raw_un[iid]["question_decomposition"]
    miss = [h for h, d in enumerate(dec) if d["paragraph_support_idx"] is None]
    if not miss:
        return "none"
    h = miss[0]
    return "first" if h == 0 else ("last" if h == len(dec) - 1 else "middle")


def gold_subanswers(it):
    return [d["answer"] for d in it["question_decomposition"]]


def matches_any(pred, golds):
    return any(normalize(pred) == normalize(g) or token_f1(pred, g) >= 0.8 for g in golds)


conds = sorted(f[:-6] for f in os.listdir(RUNS) if f.endswith(".jsonl") and not f.endswith("_trace.jsonl"))
print(f"{'condition':18s} {'EM':>5s} {'ansEM':>6s} {'unansAcc':>8s} {'falseAbs':>8s} {'pairJ':>6s} {'evAll':>6s} {'calls':>6s} {'ptok':>6s}")
for c in conds:
    recs = [json.loads(l) for l in open(f"{RUNS}/{c}.jsonl", encoding="utf-8")]
    m = score_run(items, recs)
    print(f"{c:18s} {m['EM']:5.3f} {m['EM_answerable']:6.3f} {m['abstain_acc_unanswerable']:8.3f} {m['false_abstain_rate']:8.3f} "
          f"{m['pair_joint_acc']:6.3f} {m['evidence_all_hit']:6.3f} {m.get('mean_calls', float('nan')):6.2f} {m.get('mean_ptok', float('nan')):6.0f}")

for c in conds:
    if not c.startswith("m_"):
        continue
    tr = {key(r): r for r in map(json.loads, open(f"{RUNS}/{c}_trace.jsonl", encoding="utf-8"))}
    print(f"\n=== {c} ===")
    fa_rule, fa_cls, catch, catch_hop, n_hop = 0, Counter(), 0, Counter(), Counter()
    fail = Counter()
    plan_len = Counter()
    cost = defaultdict(list)
    for k, r in tr.items():
        it, t = item_by[k], r["trace"] or {}
        s = score_item(r["pred"], it)
        early = "early_abstain_at" in t
        cost[it["answerable"]].append((r["calls"], r["ptok"]))
        plan_len[(len(t.get("plan", [])), it["hop"])] += 1
        if it["answerable"]:
            if early:
                fa_rule += 1
                st = t["steps"][t["early_abstain_at"] - 1]
                doubted = [t["steps"][j - 1].get("reextract") or t["steps"][j - 1].get("answer", "") for j in st["depends_on"]]
                ok = all(matches_any(b, gold_subanswers(it)) for b in doubted if b)
                fa_cls["bridge right -> next evidence not found" if ok else "bridge wrong (extraction/plan)"] += 1
            if s["em"] < 1:
                allhit = set(it["supporting_idx"]) <= set(r["retrieved"])
                fail["abstained" if s["abstained"] else ("wrong, all evidence shown" if allhit else "wrong, evidence missing")] += 1
        else:
            h = missing_hop(it["id"])
            n_hop[h] += 1
            if early:
                catch += 1
                catch_hop[h] += 1
    nA = sum(1 for i in items if i["answerable"])
    nU = len(items) - nA
    print(f"rule false abstentions on answerable: {fa_rule}/{nA}  {dict(fa_cls)}")
    print(f"rule catches on unanswerable: {catch}/{nU}  by missing hop: " + ", ".join(f"{h} {catch_hop[h]}/{n_hop[h]}" for h in ('first', 'middle', 'last', 'none') if n_hop[h]))
    print(f"answerable failures: {dict(fail)}")
    for a in (True, False):
        v = cost[a]
        print(f"  {'answerable' if a else 'unanswerable':12s} calls {sum(x for x, _ in v) / len(v):.2f}  ptok {sum(y for _, y in v) / len(v):.0f}")
    print("  plan steps vs gold hops:", dict(sorted(plan_len.items())))
