"""Analysis for docs/A_cot_reader_preregistration.md (dev3 as development data)."""

import json
import sys
from collections import defaultdict

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, score_item, score_run  # noqa: E402

D = "/root/vtool/dev3"
R = "/root/vtool/agent/runs/dev3"
items = [json.loads(l) for l in open(f"{D}/items.jsonl", encoding="utf-8")]
by = {(i["id"], i["answerable"]): i for i in items}
cot = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{R}/cot_gatefree.jsonl", encoding="utf-8"))}
dtr = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{R}/m3_research_qent_fc_trace.jsonl", encoding="utf-8"))}
em = lambda p, k: score_item(p, by[k])["em"]  # noqa: E731

preds = {
    "D (M_final)": {k: dtr[k]["pred"] for k in by},
    "CoT, no gate": {k: cot[k]["pred"] for k in by},
    "A (rule + fc on CoT)": {k: cot[k]["pred"] if cot[k]["rule_pass"] and cot[k]["fc_pass"] else "unanswerable" for k in by},
    "G (CoT entity chain)": {k: cot[k]["pred"] if cot[k]["g_pass"] else "unanswerable" for k in by},
    "ABSTAIN": {k: "unanswerable" for k in by},
}


def pair_metrics(pr):
    joint = ansf = 0.0
    ids = {k[0] for k in by}
    for i in ids:
        a, u = (i, True), (i, False)
        joint += em(pr[a], a) == 1 and em(pr[u], u) == 1
        if not is_abstain(pr[a]) and is_abstain(pr[u]):
            ansf += score_item(pr[a], by[a])["f1"]
    return joint, 100 * ansf / len(ids)


S = {}
print(f"{'condition':24s} {'overall':>8s} {'answ.':>6s} {'unans.':>6s} {'pair joint':>10s} {'An+Sf':>6s}")
for name, pr in preds.items():
    s = score_run(items, [{**dtr[k], "pred": pr[k]} for k in by])
    j, a = pair_metrics(pr)
    S[name] = (round(s["EM"] * 600), round(s["EM_answerable"] * 300), round(s["abstain_acc_unanswerable"] * 300))
    print(f"{name:24s} {S[name][0]:8d} {S[name][1]:6d} {S[name][2]:6d} {j:10.0f} {a:6.1f}")

print("\nPRE-REGISTERED DECISION (qualify vs D: overall >= 334 and unanswerable >= 248; G over A only if +10 overall)")
qa = S["A (rule + fc on CoT)"][0] >= 334 and S["A (rule + fc on CoT)"][2] >= 248
qg = S["G (CoT entity chain)"][0] >= 334 and S["G (CoT entity chain)"][2] >= 248
print(f"  A qualifies: {qa}   G qualifies: {qg}")
if qa and qg:
    choice = "G" if S["G (CoT entity chain)"][0] >= S["A (rule + fc on CoT)"][0] + 10 else "A"
elif qa or qg:
    choice = "A" if qa else "G"
else:
    choice = "D"
print(f"  -> candidate for dev4: {choice}")

print("\nGATE COMPONENT LEDGER (CoT answers): killed = CoT-correct answerable turned into abstain; saved = answered unanswerable turned into abstain")
led = defaultdict(int)
for k, r in cot.items():
    if k[1] and em(r["pred"], k) == 1:
        if not r["rule_pass"]:
            led["rule kills"] += 1
        elif not r["fc_pass"]:
            led["fc kills (after rule)"] += 1
        if not r["g_pass"]:
            led["G kills"] += 1
    if not k[1] and not is_abstain(r["pred"]):
        if not r["rule_pass"]:
            led["rule saves"] += 1
        elif not r["fc_pass"]:
            led["fc saves (after rule)"] += 1
        if not r["g_pass"]:
            led["G saves"] += 1
for g in ("rule", "fc", "G"):
    ks = [x for x in led if x.startswith(g + " ")]
    print("  " + "   ".join(f"{x} {led[x]}" for x in sorted(ks)))

print("\nCoT ANSWERABLE EM BY EVIDENCE COMPLETENESS (all gold paragraphs retrieved by M)")
for flag in (True, False):
    ks = [k for k in by if k[1] and cot[k]["evidence_complete"] is flag]
    print(f"  complete={flag}: {sum(em(cot[k]['pred'], k) for k in ks):.0f}/{len(ks)} = {sum(em(cot[k]['pred'], k) for k in ks) / len(ks):.3f}")

g = [r["gtok"] for r in cot.values()]
p = [r["ptok"] for r in cot.values()]
print(f"\nCoT call: mean output tokens {sum(g) / len(g):.0f} (max {max(g)}), mean input tokens {sum(p) / len(p):.0f}, mean docs {sum(r['n_docs'] for r in cot.values()) / len(cot):.1f}")
print(f"D whole run per item (all calls): out tokens {sum(r['gtok'] for r in dtr.values()) / 600:.0f}, in tokens {sum(r['ptok'] for r in dtr.values()) / 600:.0f}, calls {sum(r['calls'] for r in dtr.values()) / 600:.2f}")
