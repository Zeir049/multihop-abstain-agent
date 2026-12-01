"""Show M's rule-caused false abstentions on answerable design items, with gold sub-answers and evidence."""

import json
import sys

COND = sys.argv[1] if len(sys.argv) > 1 else "m_none"
items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/eval/design_set/items.jsonl", encoding="utf-8"))}
raw = {r["id"]: r for r in map(json.loads, open("/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl", encoding="utf-8")) if r["answerable"]}
pools = {p["pool_id"]: p for p in map(json.loads, open("/root/vtool/eval/design_set/pools.jsonl", encoding="utf-8"))}

for r in map(json.loads, open(f"/root/vtool/agent/runs/design_set/{COND}_trace.jsonl", encoding="utf-8")):
    it = items[(r["id"], r["answerable"])]
    t = r["trace"]
    if not it["answerable"] or "early_abstain_at" not in t:
        continue
    pool = pools[it["pool_id"]]
    where = {(q["title"], q["paragraph_text"]): q["idx"] for q in pool["paragraphs"]}
    rp = raw[it["id"]]["paragraphs"]
    hop_sup = [where[(rp[d["paragraph_support_idx"]]["title"], rp[d["paragraph_support_idx"]]["paragraph_text"])] for d in it["question_decomposition"]]
    print(f"\nQ: {it['question']}")
    print("  gold:", [(d["question"], d["answer"], s) for d, s in zip(it["question_decomposition"], hop_sup)])
    for s in t["steps"]:
        print(f"  step {s['n']} q={s['q']!r} top={s['top']} ans={s.get('answer')!r} src={s.get('source')} fired={s['rule_fired']} broken={s['chain_broken']}")
