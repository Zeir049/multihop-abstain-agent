"""Port checks for the newly ported conditions (vLLM AWQ server vs frozen offline runs). Report only.
  D        (refactored graph)  vs dev2_o0/m3_research_qent_fc          -> same pred expected (earlier port: 97/100)
  DNOQENT  pred before the final check vs dev2_o0/m3_research (no qent, no fc); and with fc vs fc applied offline
  DNOEARLY invariance: items where D's chain never stayed broken must have D's pred (same backend, same split)
  A        vs offline A on dev3 (cot_gatefree.jsonl: CoT pred if rule_pass and fc_pass, else abstain)
  P0       vs the week-1 pilot P0 answers"""
import json
import sys

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain  # noqa: E402

R, F = "/root/vtool/port/runs", "/root/vtool/agent/runs"
L = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731

d = L(f"{R}/o0_openai_D_chk_trace.jsonl")
ref = L(f"{F}/dev2_o0/m3_research_qent_fc.jsonl")
print(f"D (refactored) vs frozen m3_research_qent_fc: same pred {sum(d[k]['pred'] == ref[k]['pred'] for k in d)}/{len(d)}, "
      f"same calls {sum(d[k]['calls'] == ref[k]['calls'] for k in d)}/{len(d)}")

q = L(f"{R}/o0_openai_DNOQENT_trace.jsonl")
core = L(f"{F}/dev2_o0/m3_research.jsonl")
pre = {k: (r["trace"].get("final_check") or {}).get("reader_pred", r["pred"]) for k, r in q.items()}
print(f"D-qent before final check vs frozen m3_research (no qent, no fc): same pred {sum(pre[k] == core[k]['pred'] for k in q)}/{len(q)}, "
      f"same calls {sum(q[k]['calls'] == core[k]['calls'] for k in q)}/{len(q)}")
print(f"D-qent vs D (same backend): same pred {sum(q[k]['pred'] == d[k]['pred'] for k in q)}/{len(q)}, "
      f"items where qent mattered in D (rule fired in D-qent only): "
      f"{sum(any(s.get('rule_fired') for s in q[k]['trace']['steps']) and not any(s.get('rule_fired') for s in d[k]['trace']['steps']) for k in q)}")

e = L(f"{R}/o0_openai_DNOEARLY_trace.jsonl")
inv = [k for k in e if "early_abstain_at" not in (d[k]["trace"] or {})]
br = [k for k in e if k not in inv]
print(f"D-early invariance: D did not abstain early on {len(inv)} items, same pred there {sum(e[k]['pred'] == d[k]['pred'] for k in inv)}/{len(inv)}; "
      f"D abstained early on {len(br)}: D-early answered {sum(not is_abstain(e[k]['pred']) for k in br)}, "
      f"steps marked chain_broken in D-early {sum(any(s.get('chain_broken') for s in e[k]['trace']['steps']) for k in br)}/{len(br)}")

a = L(f"{R}/dev3_openai_A_p50_trace.jsonl")
cot = L(f"{F}/dev3/cot_gatefree.jsonl")
offA = {k: (c["pred"] if c["rule_pass"] and c["fc_pass"] else "unanswerable") for k, c in cot.items()}
dd = L(f"{F}/dev3/m3_research_qent_fc_trace.jsonl")
same_prefix = [k for k in a if ("early_abstain_at" in a[k]["trace"]) == ("early_abstain_at" in dd[k]["trace"])
               and sorted(a[k]["retrieved"]) == sorted(dd[k]["retrieved"])]
print(f"A vs offline A (dev3 first 50 pairs): same pred {sum(a[k]['pred'] == offA[k] for k in a)}/{len(a)}; "
      f"items whose D part matched the frozen D run (same early-abstain decision and retrieved set) {len(same_prefix)}, "
      f"same pred there {sum(a[k]['pred'] == offA[k] for k in same_prefix)}/{len(same_prefix)}; "
      f"same raw CoT answer there {sum((a[k]['trace'].get('cot') is not None) and (a[k]['trace'].get('final_check') or {}).get('reader_pred', a[k]['pred']) == cot[k]['pred'] for k in same_prefix if 'early_abstain_at' not in a[k]['trace'])}"
      f"/{sum('early_abstain_at' not in a[k]['trace'] for k in same_prefix)}")

p = L(f"{R}/pilot_p0_openai_P0_trace.jsonl")
pr = L("/root/vtool/port/checks/pilot_p0/ref_p0.jsonl")
print(f"P0 vs week-1 pilot P0: same pred {sum(p[k]['pred'] == pr[k]['pred'] for k in p)}/{len(p)}")
