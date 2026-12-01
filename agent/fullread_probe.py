"""Probe (development data = dev3 answerable, now spent): is a single chain-of-thought read over many paragraphs
better than our multi-call pipeline? (Masking-in-MHQA, ACL 2025: Qwen2.5-7B CoT over <=20 MuSiQue paragraphs incl. gold,
accuracy 36.2.) Not a design change yet -- a measurement to decide direction.

1) Retrieval: share of answerable items with ALL gold paragraphs in BM25(question) top-k, and in M's retrieved set.
2) One CoT call, three contexts (paragraphs in idx order):
   ORACLE20  gold paragraphs + BM25(question) distractors up to 20      (upper reference, like the paper's setting)
   BM25_20   BM25(question) top-20
   M_SET     paragraphs M_final retrieved during its run (cap 20)
   Scored with the frozen scorer (EM/F1) plus "contains" (gold string inside the prediction).
"""

import json
import re
import sys

from vllm import SamplingParams

from common import SearchTool, make_llm, normalize
sys.path.insert(0, "/root/vtool/eval")
from scoring import score_item  # noqa: E402

D, RUN = "/root/vtool/dev3", "/root/vtool/agent/runs/dev3/m3_research_qent_fc_trace.jsonl"
COT = ("Answer the question using the documents. The question needs several steps: find each intermediate fact in the "
       "documents, one step at a time, then answer.\nThink step by step briefly. End with a final line exactly in the form:\n"
       "Answer: <short answer, a few words>")

items = [json.loads(l) for l in open(f"{D}/items.jsonl", encoding="utf-8") if json.loads(l)["answerable"]]
pools = {p["pool_id"]: p for p in map(json.loads, open(f"{D}/pools.jsonl", encoding="utf-8"))}
tool20 = SearchTool(pools, k=20)
mrun = {r["id"]: r for r in map(json.loads, open(RUN, encoding="utf-8")) if r["answerable"]}

ctx = {"ORACLE20": [], "BM25_20": [], "M_SET": []}
hit = {k: 0 for k in ("bm25@4", "bm25@10", "bm25@20", "M_set")}
for it in items:
    P = pools[it["pool_id"]]["paragraphs"]
    gold = set(it["supporting_idx"])
    ranked = [p["idx"] for p in tool20.search(it["pool_id"], it["question"])]
    for k in (4, 10, 20):
        hit[f"bm25@{k}"] += gold <= set(ranked[:k])
    mset = sorted(mrun[it["id"]]["retrieved"])[:20]
    hit["M_set"] += gold <= set(mrun[it["id"]]["retrieved"])
    oracle = list(gold) + [i for i in ranked if i not in gold][: 20 - len(gold)]
    ctx["ORACLE20"].append(sorted(oracle))
    ctx["BM25_20"].append(sorted(ranked))
    ctx["M_SET"].append(mset)
n = len(items)
print(f"answerable items: {n}; all-gold-retrieved: " + ", ".join(f"{k} {v / n:.2f}" for k, v in hit.items()))
print(f"mean |M_SET| = {sum(len(c) for c in ctx['M_SET']) / n:.1f}")

llm, tok, _ = make_llm()
sp = SamplingParams(temperature=0, max_tokens=600)
for name, cs in ctx.items():
    prompts = [tok.apply_chat_template([{"role": "system", "content": COT},
                                        {"role": "user", "content": f"Documents:\n{SearchTool.render([pools[it['pool_id']]['paragraphs'][i] for i in c])}\n\nQuestion: {it['question']}"}],
                                       tokenize=False, add_generation_prompt=True) for it, c in zip(items, cs)]
    outs = llm.generate(prompts, sp, use_tqdm=False)
    em = f1 = cont = 0
    for it, o in zip(items, outs):
        m = re.findall(r"Answer:\s*(.+)", o.outputs[0].text)
        pred = m[-1].strip() if m else o.outputs[0].text.strip().split("\n")[-1]
        s = score_item(pred, it)
        em, f1 = em + s["em"], f1 + s["f1"]
        cont += any(normalize(g) and normalize(g) in normalize(pred) for g in [it["answer"]] + it.get("answer_aliases", []))
    print(f"{name:9s} EM {em / n:.3f} ({em:.0f}/{n})  F1 {f1 / n:.3f}  contains {cont / n:.3f}")
print("reference on the same 300: M_final reader EM 61/300 (M_qent reader before final check 70/300), P1 31/300")
