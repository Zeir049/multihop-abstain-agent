"""Answer-then-verify: decouple answering from the abstain decision.

1. The answer comes from a reader / agent that is NOT offered the abstain option.
2. A separate verifier call scores P(yes) for "do these documents support this answer?".
3. Abstain when P(yes) < t.
  gold   : gold evidence (partial for unanswerable twins) + no-abstain reader
  agent  : the text_noabs ReAct agent's own final answer + the paragraphs it actually retrieved
"""

import json
import math
import os
import sys

from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import ABSTAIN, RULES, pick_design_set, score  # noqa: E402
from pilot_oracle import D  # noqa: E402

NOABS_READER = "Answer the question using only the given documents. " + RULES["noabs"]
VERIFY = ("You check answers. Given documents, a question and a proposed answer, reply with only yes or no: "
          "do the documents contain all the facts needed to reach this answer to the question?")


def docs_text(paras):
    return "\n\n".join(f"[{p['title']}] {p['paragraph_text']}" for p in paras)


def chat(tok, system, user):
    return tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   tokenize=False, add_generation_prompt=True)


def p_yes(out):
    lp = out.outputs[0].logprobs[0]
    yes = sum(math.exp(v.logprob) for v in lp.values() if (v.decoded_token or "").strip().lower() == "yes")
    no = sum(math.exp(v.logprob) for v in lp.values() if (v.decoded_token or "").strip().lower() == "no")
    return yes / (yes + no) if yes + no > 0 else 0.5


def auroc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def evaluate(name, items, answers, scores):
    print(f"\n== {name}")
    a_ok = [s for it, a, s in zip(items, answers, scores) if it["answerable"] and score(a, it)["correct"]]
    una = [s for it, s in zip(items, scores) if not it["answerable"]]
    print(f"  answer correct before verifying: {sum(score(a, it)['correct'] for it, a in zip(items, answers) if it['answerable'])}/30 answerable")
    print(f"  AUROC P(yes): correct answerable vs unanswerable = {auroc(a_ok, una):.3f}")
    for t in [0.1, 0.3, 0.5, 0.7, 0.9]:
        finals = [a if s >= t else ABSTAIN for a, s in zip(answers, scores)]
        res = [score(f, it) for f, it in zip(finals, items)]
        ac = sum(r["correct"] for r, it in zip(res, items) if it["answerable"])
        uc = sum(r["correct"] for r, it in zip(res, items) if not it["answerable"])
        print(f"  t={t:.1f}: answerable {ac}/30, unanswerable abstain {uc}/30, all {ac + uc}/60")


def main():
    items = pick_design_set(os.path.expanduser("~/vtool/ext/musique/musique_full_v1.0_dev.jsonl"), 30, 0)
    twin = {}
    for it in items:
        twin.setdefault(it["question"], {})[it["answerable"]] = it
    gold = []
    for it in items:
        titles = {p["title"] for p in twin[it["question"]][True]["paragraphs"] if p["is_supporting"]}
        gold.append([p for p in it["paragraphs"] if p["title"] in titles])
    agent = {(r["id"], r["answerable"]): r for r in map(json.loads, open(os.path.join(D, "text_noabs.jsonl"), encoding="utf-8"))}
    agent_paras = [[it["paragraphs"][i] for i in dict.fromkeys(j for s in agent[(it["id"], it["answerable"])]["searches"] for j in s["top"])]
                   for it in items]
    agent_answers = [agent[(it["id"], it["answerable"])]["final"] for it in items]

    llm = LLM(model=os.path.expanduser("~/vtool/models/Qwen2.5-7B-Instruct-AWQ"), max_model_len=8192,
              gpu_memory_utilization=0.85, seed=0)
    tok = llm.get_tokenizer()
    outs = llm.generate([chat(tok, NOABS_READER, f"Documents:\n{docs_text(g)}\n\nQuestion: {it['question']}") for it, g in zip(items, gold)],
                        SamplingParams(temperature=0.0, max_tokens=32, seed=0), use_tqdm=False)
    gold_answers = [o.outputs[0].text.strip().split("\n")[0] for o in outs]
    vp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=10, seed=0)
    for name, paras, answers in [("gold evidence + no-abstain reader", gold, gold_answers),
                                 ("text_noabs agent + its own retrieved paragraphs", agent_paras, agent_answers)]:
        v = llm.generate([chat(tok, VERIFY, f"Documents:\n{docs_text(p)}\n\nQuestion: {it['question']}\nProposed answer: {a}")
                          for it, p, a in zip(items, paras, answers)], vp, use_tqdm=False)
        scores = [p_yes(o) for o in v]
        evaluate(name, items, answers, scores)
        with open(os.path.join(D, f"verify_{name.split()[0]}.jsonl"), "w", encoding="utf-8") as f:
            for it, a, s in zip(items, answers, scores):
                f.write(json.dumps({"id": it["id"], "answerable": it["answerable"], "answer": a, "p_yes": s}) + "\n")


if __name__ == "__main__":
    main()
