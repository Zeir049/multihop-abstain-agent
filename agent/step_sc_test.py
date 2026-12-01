"""Isolated test: does self-consistency (Wang et al., ICLR 2023) at the STEP level raise extraction accuracy?
Same harness as fewshot_extract_test.py (gold sub-questions, gold earlier answers, support paragraph + BM25 hits, 4 paragraphs,
frozen EXTRACT_SYS_V3, no demos). Greedy vs majority vote over N=5 samples (T=0.7) plus the greedy answer (6 votes);
answers are grouped when normalized-equal or token-F1 >= 0.8; ties go to the greedy answer's group.
Decision rule (before running): worth a full M run only if EM rises by >= 0.03 on all three sets.
"""

import sys

from vllm import SamplingParams

src = open("/root/vtool/agent/fewshot_extract_test.py", encoding="utf-8").read().split("llm, tok, _ = make_llm()")[0]
exec(src)  # cases(), judge(), imports
sys.path.insert(0, "/root/vtool/eval")
from scoring import token_f1  # noqa: E402


def same(a, b):
    a2, b2 = normalize(a), normalize(b)
    return bool(a2) and (a2 == b2 or token_f1(a, b) >= 0.8)


def vote(texts, greedy_text):
    groups = []
    for t in texts:
        a = str((extract_json(t) or {}).get("answer", "")).strip()
        for g in groups:
            if same(a, g[0][0]):
                g.append((a, t))
                break
        else:
            groups.append([(a, t)])
    ga = str((extract_json(greedy_text) or {}).get("answer", "")).strip()
    best = max(groups, key=lambda g: (len(g), any(same(ga, a) for a, _ in g)))
    for a, t in best:
        if same(ga, a):
            return greedy_text
    return best[0][1]


llm, tok, _ = make_llm()
g_sp = SamplingParams(temperature=0, max_tokens=200)
s_sp = SamplingParams(n=5, temperature=0.7, top_p=0.95, max_tokens=200, seed=0)
for d in ("/root/vtool/dev2/o0", "/root/vtool/eval/design_set", "/root/vtool/dev3"):
    cs, _ = cases(d)
    prompts = [tok.apply_chat_template([{"role": "system", "content": EXTRACT_SYS_V3},
                                        {"role": "user", "content": f"Paragraphs:\n{SearchTool.render(c['paras'])}\n\nMain question: {c['question']}\nSub-question: {c['sub_q']}"}],
                                       tokenize=False, add_generation_prompt=True) for c in cs]
    greedy = [o.outputs[0].text for o in llm.generate(prompts, g_sp, use_tqdm=False)]
    samples = [[x.text for x in o.outputs] for o in llm.generate(prompts, s_sp, use_tqdm=False)]
    g = [judge(c, t) for c, t in zip(cs, greedy)]
    v = [judge(c, vote(s + [t], t)) for c, s, t in zip(cs, samples, greedy)]
    n = len(cs)
    a, b = [x["em"] for x in g], [x["em"] for x in v]
    print(f"{d}: {n} steps | greedy EM {sum(a) / n:.3f} F1 {sum(x['f1'] for x in g) / n:.3f} | vote EM {sum(b) / n:.3f} F1 {sum(x['f1'] for x in v) / n:.3f}"
          f" | only greedy {sum(x > y for x, y in zip(a, b))}, only vote {sum(y > x for x, y in zip(a, b))}")
