"""Component test: abstain when the final answer is not self-consistent (semantic-entropy idea, Farquhar et al.,
Nature 2024), instead of the dataset-specific final chain check.

On existing frozen-M dev2 traces (and the design set), for every item M answered: re-ask the same final reader
(same kept documents, same prompt) N=5 times at temperature 0.7. Agreement = share of samples whose normalized
answer equals the most common one (exact match or token-F1 >= 0.8 counts as the same meaning).
Policy: keep M's greedy answer if agreement >= t, else "unanswerable". Cost: N extra reader calls per answered
item (short outputs; prompts share a prefix).
"""

import json
import sys
from collections import Counter
from math import comb

from vllm import SamplingParams

from common import SearchTool, make_llm, normalize
sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, score_item, score_run, token_f1  # noqa: E402

N, TEMP = 5, 0.7
COND = sys.argv[1] if len(sys.argv) > 1 else "m3_research"
SETS_ARG = sys.argv[2].split(",") if len(sys.argv) > 2 else None
READER = "Answer the question using the given documents. Answer with only the short final answer (a few words)."


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def same(a, b):
    a, b = normalize(a), normalize(b)
    return bool(a) and (a == b or token_f1(a, b) >= 0.8)


def agreement(samples):
    clusters = []
    for s in samples:
        for c in clusters:
            if same(s, c[0]):
                c.append(s)
                break
        else:
            clusters.append([s])
    return max(len(c) for c in clusters) / len(samples)


llm, tok, _ = make_llm()
sp = SamplingParams(n=N, temperature=TEMP, top_p=0.95, max_tokens=32, seed=0)
SETS = [(f"/root/vtool/dev2/{o}", f"dev2_{o}") for o in ("o0", "o1", "o2")] + [("/root/vtool/eval/design_set", "design_set"), ("/root/vtool/dev3", "dev3")]
rows_all = []
for d, rn in [s for s in SETS if SETS_ARG is None or s[1] in SETS_ARG]:
    print(f"== {COND}")
    items = [json.loads(l) for l in open(f"{d}/items.jsonl", encoding="utf-8")]
    by = {(i["id"], i["answerable"]): i for i in items}
    pools = {p["pool_id"]: {q["idx"]: q for q in p["paragraphs"]} for p in map(json.loads, open(f"{d}/pools.jsonl", encoding="utf-8"))}
    tr = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/{rn}/{COND}_trace.jsonl", encoding="utf-8"))}
    p1 = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/{rn}/p1_text_strict.jsonl", encoding="utf-8"))}
    keys = [k for k, r in tr.items() if "early_abstain_at" not in (r["trace"] or {}) and not is_abstain(r["pred"])]
    prompts = []
    for k in keys:
        docs = [pools[by[k]["pool_id"]][i] for i in (tr[k]["trace"].get("reader_docs") or [])]
        prompts.append(tok.apply_chat_template([{"role": "system", "content": READER},
                                                {"role": "user", "content": f"Documents:\n{SearchTool.render(docs)}\n\nQuestion: {by[k]['question']}"}],
                                               tokenize=False, add_generation_prompt=True))
    outs = llm.generate(prompts, sp, use_tqdm=False)
    agree = {k: agreement([c.text.strip().split("\n")[0] for c in o.outputs]) for k, o in zip(keys, outs)}
    n = len(items) // 2
    print(f"\n{rn}: answered by M = {len(keys)}; mean agreement answerable-correct "
          f"{sum(agree[k] for k in keys if k[1] and score_item(tr[k]['pred'], by[k])['em'] == 1) / max(1, sum(1 for k in keys if k[1] and score_item(tr[k]['pred'], by[k])['em'] == 1)):.2f}, "
          f"answerable-wrong {sum(agree[k] for k in keys if k[1] and score_item(tr[k]['pred'], by[k])['em'] < 1) / max(1, sum(1 for k in keys if k[1] and score_item(tr[k]['pred'], by[k])['em'] < 1)):.2f}, "
          f"unanswerable {sum(agree[k] for k in keys if not k[1]) / max(1, sum(1 for k in keys if not k[1])):.2f}")
    for t in (0.0, 0.6, 0.8, 1.0):
        pr = {k: (r["pred"] if (k not in agree or agree[k] >= t) else "unanswerable") for k, r in tr.items()}
        m = score_run(items, [{**tr[k], "pred": pr[k], "calls": tr[k]["calls"] + (N if k in agree else 0)} for k in tr])
        a = [score_item(p1[k]["pred"], by[k])["em"] for k in by]
        b = [score_item(pr[k], by[k])["em"] for k in by]
        oa, ob = sum(x > y for x, y in zip(a, b)), sum(y > x for x, y in zip(a, b))
        label = "M (no check)" if t == 0 else f"agree>={t:.1f}"
        print(f"  {label:13s} answerable {m['EM_answerable'] * n:4.0f}/{n}  unanswerable {m['abstain_acc_unanswerable'] * n:4.0f}/{n}  "
              f"all {m['EM'] * 2 * n:4.0f}/{2 * n}  calls {m['mean_calls']:.2f} | vs P1 all: only P1 {oa} only this {ob} p={p_exact(oa, ob):.3f}")
