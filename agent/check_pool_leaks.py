"""Data check requested in review (2026-11-23): does pooling 5 questions into ~100 paragraphs re-introduce the answer
that MuSiQue removed from an unanswerable item?

For each unanswerable item: removed paragraph(s) = supporting paragraphs of the answerable twin that are absent from the
unanswerable version (eval/build_eval.missing_paras). Removed-hop answer = answer of the decomposition step whose
supporting paragraph was removed. We count items whose removed-hop answer string (normalized, whole-token match)
appears (a) in the item's OWN original paragraphs (MuSiQue baseline) and (b) anywhere in its pool.
Also: twins never share a pool (pools are built separately for answerable and unanswerable items).
"""

import json
import re
import sys

sys.path.insert(0, "/root/vtool/eval")
from build_eval import load_pairs, missing_paras  # noqa: E402
from scoring import normalize  # noqa: E402

RAW = {"dev": "/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl", "train": "/root/vtool/ext/musique/musique_full_v1.0_train.jsonl"}
SETS = [("eval_set", "/root/vtool/eval/eval_set", "dev"), ("design_set", "/root/vtool/eval/design_set", "dev"),
        ("dev2", "/root/vtool/dev2/o0", "train"), ("dev3", "/root/vtool/dev3", "train")]


def has(text, ans):
    a = normalize(ans)
    return bool(a) and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", normalize(text)) is not None


cache, leak_ids = {}, {}
for name, d, src in SETS:
    if src not in cache:
        cache[src] = load_pairs(RAW[src])[0]
    pairs = cache[src]
    items = [json.loads(l) for l in open(f"{d}/items.jsonl", encoding="utf-8")]
    pools = {p["pool_id"]: p for p in map(json.loads, open(f"{d}/pools.jsonl", encoding="utf-8"))}
    pool_of = {(i["id"], i["answerable"]): i["pool_id"] for i in items}
    twins_together = sum(pool_of[(i["id"], True)] == pool_of[(i["id"], False)] for i in items if i["answerable"])
    n = own = pool = pool_only = final_hop = 0
    examples = []
    for it in items:
        if it["answerable"]:
            continue
        r = pairs[it["id"]]
        miss = missing_paras(r)
        miss_idx = {p["idx"] for p in miss}
        hops = [s for s in r[True]["question_decomposition"] if s.get("paragraph_support_idx") in miss_idx]
        if not hops:
            continue
        n += 1
        ans = [s["answer"] for s in hops]
        own_txt = " ".join(p["title"] + " " + p["paragraph_text"] for p in r[False]["paragraphs"])
        pool_txt = " ".join(p["title"] + " " + p["paragraph_text"] for p in pools[it["pool_id"]]["paragraphs"])
        o, q = any(has(own_txt, a) for a in ans), any(has(pool_txt, a) for a in ans)
        own += o
        pool += q
        if q and not o:
            leak_ids.setdefault(name, set()).add(it["id"])
            pool_only += 1
            final_hop += hops[-1] is r[True]["question_decomposition"][-1]
            if len(examples) < 3:
                examples.append((it["question"][:80], ans))
    print(f"{name:10s} unanswerable checked {n:3d} | removed-hop answer present: own paragraphs {own:3d}, pool {pool:3d}, "
          f"pool-only (new from pooling) {pool_only:3d} (of which final-hop answers {final_hop}) | twins in same pool {twins_together}")
    for e in examples:
        print("     e.g.", e)

# --- does it change the dev3 conclusions? (dev3 runs: P1, D) ---
from scoring import score_item, score_run
items = [json.loads(l) for l in open("/root/vtool/dev3/items.jsonl", encoding="utf-8")]
L = leak_ids.get("dev3", set())
for cond in ("p1_text_strict", "m3_research_qent_fc"):
    recs = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/dev3/{cond}.jsonl", encoding="utf-8"))}
    u_leak = [score_item(recs[(i["id"], False)]["pred"], i)["em"] for i in items if not i["answerable"] and i["id"] in L]
    u_rest = [score_item(recs[(i["id"], False)]["pred"], i)["em"] for i in items if not i["answerable"] and i["id"] not in L]
    keep = [i for i in items if i["id"] not in L]
    s = score_run(keep, [recs[(i["id"], i["answerable"])] for i in keep])
    print(f"dev3 {cond:22s} unanswerable acc: leak-risk items {sum(u_leak):.0f}/{len(u_leak)}, others {sum(u_rest):.0f}/{len(u_rest)} | "
          f"excluding leak-risk PAIRS ({len(keep) // 2} pairs): answerable {s['EM_answerable'] * len(keep) / 2:.0f}, "
          f"unanswerable {s['abstain_acc_unanswerable'] * len(keep) / 2:.0f}, overall {s['EM'] * len(keep):.0f}/{len(keep)}")
