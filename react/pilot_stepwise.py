"""Oracle: hop-by-hop reading with the gold decomposition.

Same evidence as reader_gold (gold supporting paragraphs; partial evidence for unanswerable twins),
but the reader answers one sub-question at a time, filling "#k" with its OWN earlier sub-answers.
Any "unanswerable" hop makes the final answer unanswerable. Compares against one-shot reading.
"""

import json
import os
import re
import sys

from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import ABSTAIN, normalize, pick_design_set, score  # noqa: E402
from pilot_oracle import D, reader_prompt  # noqa: E402


def main():
    items = pick_design_set(os.path.expanduser("~/vtool/ext/musique/musique_full_v1.0_dev.jsonl"), 30, 0)
    twin = {}
    for it in items:
        twin.setdefault(it["question"], {})[it["answerable"]] = it
    evid = []
    for it in items:
        titles = {p["title"] for p in twin[it["question"]][True]["paragraphs"] if p["is_supporting"]}
        evid.append([p for p in it["paragraphs"] if p["title"] in titles])
    subs = [twin[it["question"]][True]["question_decomposition"] for it in items]

    llm = LLM(model=os.path.expanduser("~/vtool/models/Qwen2.5-7B-Instruct-AWQ"), max_model_len=8192,
              gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=32, seed=0)

    hop_answers = [[] for _ in items]
    done = [False] * len(items)
    for h in range(max(len(s) for s in subs)):
        act = [i for i in range(len(items)) if not done[i] and h < len(subs[i])]
        if not act:
            break
        prompts = []
        for i in act:
            q = re.sub(r"#(\d+)", lambda m: hop_answers[i][int(m.group(1)) - 1], subs[i][h]["question"])
            prompts.append(reader_prompt(tok, q, evid[i]))
        for i, o in zip(act, llm.generate(prompts, sp, use_tqdm=False)):
            a = o.outputs[0].text.strip().split("\n")[0]
            hop_answers[i].append(a)
            if ABSTAIN in normalize(a).split():
                done[i] = True
    recs = []
    for it, ha in zip(items, hop_answers):
        final = ABSTAIN if any(ABSTAIN in normalize(a).split() for a in ha) else ha[-1]
        recs.append({"id": it["id"], "answerable": it["answerable"], "hops": ha, "final": final, **score(final, it)})
    with open(os.path.join(D, "oracle_stepwise.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    a = [r for r in recs if r["answerable"]]
    u = [r for r in recs if not r["answerable"]]
    print(f"stepwise_gold: answerable EM {sum(r['correct'] for r in a)}/{len(a)}, abstained {sum(r['abstained'] for r in a)}, "
          f"F1 {sum(r['f1'] for r in a) / len(a):.3f} | unanswerable abstain {sum(r['correct'] for r in u)}/{len(u)} | all {sum(r['correct'] for r in recs)}/{len(recs)}")
    for r in a[:5]:
        print("  ", r["hops"], "| gold:", [s["answer"] for s in twin[next(x["question"] for x in items if x['id'] == r['id'])][True]["question_decomposition"]])


if __name__ == "__main__":
    main()
