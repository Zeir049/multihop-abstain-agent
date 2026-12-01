"""Risk check: no agent at all, just put all 20 paragraphs in one prompt (long-context baseline)."""

import json
import os
import sys

from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import RULES, pick_design_set, score  # noqa: E402
from pilot_oracle import D  # noqa: E402

items = pick_design_set(os.path.expanduser("~/vtool/ext/musique/musique_full_v1.0_dev.jsonl"), 30, 0)
llm = LLM(model=os.path.expanduser("~/vtool/models/Qwen2.5-7B-Instruct-AWQ"), max_model_len=8192,
          gpu_memory_utilization=0.85, seed=0)
tok = llm.get_tokenizer()
sp = SamplingParams(temperature=0.0, max_tokens=32, seed=0)
for rule in ["strict", "soft", "noabs"]:
    system = "Answer the question using only the given documents. " + RULES[rule].replace("Always search before answering, and search for every piece of information the question needs. ", "").replace("your searches show that ", "")
    prompts = []
    for it in items:
        docs = "\n\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in it["paragraphs"])
        prompts.append(tok.apply_chat_template([{"role": "system", "content": system},
                                                {"role": "user", "content": f"Documents:\n{docs}\n\nQuestion: {it['question']}"}],
                                               tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, sp, use_tqdm=False)
    recs = []
    for it, o in zip(items, outs):
        pred = o.outputs[0].text.strip().split("\n")[0]
        recs.append({"id": it["id"], "answerable": it["answerable"], "final": pred, "ptok": len(o.prompt_token_ids), **score(pred, it)})
    with open(os.path.join(D, f"fullctx_{rule}.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    a = [r for r in recs if r["answerable"]]
    u = [r for r in recs if not r["answerable"]]
    print(f"fullctx_{rule}: all {sum(r['correct'] for r in recs)}/60 | answerable EM {sum(r['correct'] for r in a)}/30 "
          f"F1 {sum(r['f1'] for r in a) / 30:.3f} abstained {sum(r['abstained'] for r in a)} | unanswerable abstain {sum(r['correct'] for r in u)}/30 "
          f"| input tokens/item {sum(r['ptok'] for r in recs) / 60:.0f} (max {max(r['ptok'] for r in recs)})")
