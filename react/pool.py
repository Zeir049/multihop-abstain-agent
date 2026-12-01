"""Pooled document collections: does growing the collection make search necessary?

Each item's collection = paragraphs of K items (its own 20 + 20 from each of K-1 others), shuffled.
Twins are never pooled together: answerable items are grouped only with answerable items, and
unanswerable only with unanswerable. For unanswerable items we also check that the pool does not
re-introduce a paragraph titled like the twin's missing supporting paragraph (leak).
Conditions per K: P1 text ReAct (strict, soft) and the no-agent full-context baseline.
"""

import json
import os
import random
import sys
import time

from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import RULES, Searcher, pick_design_set, run_text_agents, score  # noqa: E402

D = os.path.expanduser("~/vtool/react/results")


def build_pools(items, k, seed=0):
    twin = {}
    for it in items:
        twin.setdefault(it["question"], {})[it["answerable"]] = it
    pooled = [None] * len(items)
    leaks = 0
    for flag in (True, False):
        idx = [i for i, it in enumerate(items) if it["answerable"] == flag]
        for g in range(0, len(idx), k):
            group = idx[g:g + k]
            for i in group:
                paras = [dict(p, is_supporting=p["is_supporting"]) for p in items[i]["paragraphs"]]
                for j in group:
                    if j != i:
                        paras += [dict(p, is_supporting=False) for p in items[j]["paragraphs"]]
                random.Random(seed + i).shuffle(paras)
                if not flag:
                    own = {p["title"] for p in items[i]["paragraphs"]}
                    missing = {p["title"] for p in twin[items[i]["question"]][True]["paragraphs"] if p["is_supporting"]} - own
                    leaks += any(p["title"] in missing for p in paras)
                pooled[i] = dict(items[i], paragraphs=paras)
    return pooled, leaks


def full_context(llm, tok, items, rule):
    system = "Answer the question using only the given documents. " + RULES[rule]
    prompts = [tok.apply_chat_template([{"role": "system", "content": system},
                                        {"role": "user", "content": "Documents:\n" + "\n\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in it["paragraphs"])
                                         + f"\n\nQuestion: {it['question']}"}], tokenize=False, add_generation_prompt=True) for it in items]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32, seed=0), use_tqdm=False)
    return [{"final": o.outputs[0].text.strip().split("\n")[0], "searches": [], "calls": 1,
             "ptok": len(o.prompt_token_ids), "gtok": len(o.outputs[0].token_ids)} for o in outs]


def main():
    base = pick_design_set(os.path.expanduser("~/vtool/ext/musique/musique_full_v1.0_dev.jsonl"), 30, 0)
    llm = LLM(model=os.path.expanduser("~/vtool/models/Qwen2.5-7B-Instruct-AWQ"), max_model_len=32768,
              gpu_memory_utilization=0.88, enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    gen = SamplingParams(temperature=0.0, max_tokens=400, seed=0)
    for k in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1,5,10").split(",")]:
        items, leaks = build_pools(base, k)
        print(f"\n### K={k}: {len(items[0]['paragraphs'])} paragraphs per collection, leaks into unanswerable pools: {leaks}", flush=True)
        searcher = Searcher(items)
        for cond in ["text_strict", "text_soft", "fullctx_strict"]:
            t0 = time.time()
            if cond.startswith("fullctx"):
                states = full_context(llm, tok, items, "strict")
            else:
                states = run_text_agents(llm, tok, items, searcher, False, gen, cond.split("_")[1])
            recs = []
            for it, s in zip(items, states):
                s.pop("pad", None)
                sup = [i for i, p in enumerate(it["paragraphs"]) if p["is_supporting"]]
                recs.append({"id": it["id"], "answerable": it["answerable"], "final": s["final"], "searches": s["searches"],
                             "calls": s["calls"], "ptok": s["ptok"], "gtok": s["gtok"], "supporting": sup, **score(s["final"], it)})
            with open(os.path.join(D, f"pool{k}_{cond}.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
            a = [r for r in recs if r["answerable"]]
            u = [r for r in recs if not r["answerable"]]
            full = sum(1 for r in a if r["searches"] and set(r["supporting"]) <= {i for s in r["searches"] for i in s["top"]})
            print(f"  {cond:15s} all {sum(r['correct'] for r in recs):2d}/60 | answerable {sum(r['correct'] for r in a):2d}/30 "
                  f"(abstained {sum(r['abstained'] for r in a):2d}) | unanswerable {sum(r['correct'] for r in u):2d}/30 | "
                  f"calls {sum(r['calls'] for r in recs) / 60:.1f} | in-tokens {sum(r['ptok'] for r in recs) / 60:,.0f} "
                  f"(max {max(r['ptok'] for r in recs):,}) | all-support retrieved {full}/30 | {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
