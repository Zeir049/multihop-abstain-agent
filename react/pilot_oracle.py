"""Headroom oracles for the redesigned M.

reader_gold   : reader gets the gold supporting paragraphs. For an unanswerable item it gets the
                paragraphs of its answerable twin's supporting set that are still present (partial
                evidence), so the right output is to abstain.
decomp_search : search once per gold sub-question (bridge slots "#k" filled with the gold sub-answers),
                BM25 top-2 each, then the same reader. Upper bound for "decompose + search every hop".
"""

import json
import os
import re
import sys

from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import ABSTAIN, RULES, Searcher, pick_design_set, score  # noqa: E402

READER = "Answer the question using only the given documents. " + RULES["strict"]
D = os.path.expanduser("~/vtool/react/results")


def reader_prompt(tok, question, paras):
    docs = "\n\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in paras)
    return tok.apply_chat_template([{"role": "system", "content": READER},
                                    {"role": "user", "content": f"Documents:\n{docs}\n\nQuestion: {question}"}],
                                   tokenize=False, add_generation_prompt=True)


def main():
    items = pick_design_set(os.path.expanduser("~/vtool/ext/musique/musique_full_v1.0_dev.jsonl"), 30, 0)
    twin = {}
    for it in items:
        twin.setdefault(it["question"], {})[it["answerable"]] = it
    searcher = Searcher(items)
    llm = LLM(model=os.path.expanduser("~/vtool/models/Qwen2.5-7B-Instruct-AWQ"), max_model_len=8192,
              gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=0.0, max_tokens=32, seed=0)

    conds = {}
    gold_sets = []
    for it in items:
        if it["answerable"]:
            gold_sets.append([p for p in it["paragraphs"] if p["is_supporting"]])
        else:
            titles = {p["title"] for p in twin[it["question"]][True]["paragraphs"] if p["is_supporting"]}
            gold_sets.append([p for p in it["paragraphs"] if p["title"] in titles])
    conds["reader_gold"] = gold_sets

    dec_sets, recall = [], []
    for idx, it in enumerate(items):
        subs = twin[it["question"]][True]["question_decomposition"]
        answers = [s["answer"] for s in subs]
        got = []
        for s in subs:
            q = re.sub(r"#(\d+)", lambda m: answers[int(m.group(1)) - 1], s["question"])
            _, top = searcher.search(idx, q)
            got += [i for i in top if i not in got]
        dec_sets.append([it["paragraphs"][i] for i in got])
        if it["answerable"]:
            sup = {i for i, p in enumerate(it["paragraphs"]) if p["is_supporting"]}
            recall.append(sup <= set(got))
    conds["decomp_search"] = dec_sets
    print(f"gold-decomposition search retrieves every supporting paragraph: {sum(recall)}/{len(recall)}")

    for name, sets in conds.items():
        outs = llm.generate([reader_prompt(tok, it["question"], ps) for it, ps in zip(items, sets)], sp, use_tqdm=False)
        recs = []
        for it, ps, o in zip(items, sets, outs):
            pred = o.outputs[0].text.strip().split("\n")[0]
            recs.append({"id": it["id"], "answerable": it["answerable"], "n_paras": len(ps), "final": pred, **score(pred, it)})
        with open(os.path.join(D, f"oracle_{name}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        a = [r for r in recs if r["answerable"]]
        u = [r for r in recs if not r["answerable"]]
        print(f"{name}: answerable EM {sum(r['correct'] for r in a)}/{len(a)}, abstained {sum(r['abstained'] for r in a)} | "
              f"unanswerable abstain {sum(r['correct'] for r in u)}/{len(u)} | all {sum(r['correct'] for r in recs)}/{len(recs)} | "
              f"paras/item {sum(r['n_paras'] for r in recs) / len(recs):.1f}")


if __name__ == "__main__":
    main()
