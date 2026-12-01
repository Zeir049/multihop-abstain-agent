"""Isolated component test: does adding few-shot demos to the step extractor (EXTRACT_SYS_V3) raise step-answer accuracy?

Search and planning are removed from the picture:
  * each gold sub-question of an ANSWERABLE item, with #k filled by the GOLD earlier answers
  * paragraphs = the item's supporting paragraph(s) that contain the gold step answer + BM25 top hits for the
    sub-question from the item's pool, 4 paragraphs total, in idx order (what M's extractor normally sees)
  * steps whose gold answer string is not found in any supporting paragraph are skipped (paraphrased answers)
Conditions: demos k = 0 (frozen M), 3, 6. Demos are built from dev2/fewshot_pool.jsonl (train, disjoint from dev2 and dev):
gold support paragraph + 3 distractors from the same train item, answer = gold step answer, quote = the sentence
of the support paragraph that contains it. Demos are given as user/assistant turns in the same format.
Same single call, temperature 0, same validation as M (quote is a sentence of the cited paragraph, answer a span of it).
"""

import json
import random
import re
import sys

from vllm import SamplingParams

from common import SearchTool, extract_json, make_llm, normalize
from m_proto import EXTRACT_SYS_V3
sys.path.insert(0, "/root/vtool/eval")
from scoring import token_f1  # noqa: E402

NPARA = 4


def mentions(text, ent):
    t, e = normalize(text), normalize(ent)
    return len(e) >= 1 and e in t


def fill(q, answers):
    for k in sorted(answers, reverse=True):
        q = q.replace(f"#{k}", answers[k])
    return q


def sentence_with(text, ans):
    for s in re.split(r"(?<=[.!?])\s+", text):
        if mentions(s, ans):
            return s.strip()
    return None


def build_demos(k):
    pool = [json.loads(l) for l in open("/root/vtool/dev2/fewshot_pool.jsonl", encoding="utf-8")]
    rng, demos = random.Random(7), []
    for it in pool:
        dec, answers = it["question_decomposition"], {}
        for n, st in enumerate(dec, start=1):
            answers[n] = st["answer"]
        for n, st in enumerate(dec, start=1):
            sup = it["paragraphs"][st["paragraph_support_idx"]]
            quote = sentence_with(sup["paragraph_text"], st["answer"])
            if not quote or len(demos) >= k:
                continue
            others = [p for p in it["paragraphs"] if not p["is_supporting"]]
            paras = [sup] + rng.sample(others, min(3, len(others)))
            ids = rng.sample(range(5, 60), len(paras))
            shown = sorted(({"idx": i, "title": p["title"], "paragraph_text": p["paragraph_text"]} for i, p in zip(ids, paras)), key=lambda p: p["idx"])
            sub_q = fill(st["question"], {j: answers[j] for j in range(1, n)})
            user = f"Paragraphs:\n{SearchTool.render(shown)}\n\nMain question: {it['question']}\nSub-question: {sub_q}"
            asst = json.dumps({"para_idx": ids[0], "quote": quote, "answer": st["answer"]}, ensure_ascii=False)
            demos += [{"role": "user", "content": user}, {"role": "assistant", "content": asst}]
            break  # at most one step per train item, for variety
        if len(demos) >= 2 * k:
            break
    return demos


def cases(d):
    items = [json.loads(l) for l in open(f"{d}/items.jsonl", encoding="utf-8")]
    pools = {p["pool_id"]: p for p in map(json.loads, open(f"{d}/pools.jsonl", encoding="utf-8"))}
    tool = SearchTool(pools)
    out, skipped = [], 0
    for it in items:
        if not it["answerable"]:
            continue
        P = {p["idx"]: p for p in pools[it["pool_id"]]["paragraphs"]}
        sup = [P[i] for i in it["supporting_idx"]]
        answers = {}
        for n, st in enumerate(it["question_decomposition"], start=1):
            answers[n] = st["answer"]
        for n, st in enumerate(it["question_decomposition"], start=1):
            gold = [p for p in sup if mentions(p["title"] + " " + p["paragraph_text"], st["answer"])]
            if not gold:
                skipped += 1
                continue
            sub_q = fill(st["question"], {j: answers[j] for j in range(1, n)})
            paras = gold[:2]
            for p in tool.search(it["pool_id"], sub_q):
                if len(paras) >= NPARA:
                    break
                if p["idx"] not in {q["idx"] for q in paras}:
                    paras.append(p)
            out.append({"key": (it["id"], n), "hop": it["hop"], "pos": n, "last": n == len(it["question_decomposition"]),
                        "question": it["question"], "sub_q": sub_q, "gold": st["answer"], "paras": sorted(paras, key=lambda p: p["idx"])})
    return out, skipped


def judge(c, text):
    obj = extract_json(text) or {}
    ans = str(obj.get("answer", "")).strip()
    ids = {p["idx"]: p for p in c["paras"]}
    try:
        p = ids.get(int(obj.get("para_idx", -1)))
    except (TypeError, ValueError):
        p = None
    q = normalize(str(obj.get("quote", "")))
    ok = p is not None and bool(q) and q in normalize(p["paragraph_text"]) and normalize(ans) in q
    g = normalize(c["gold"])
    return {"em": float(normalize(ans) == g), "f1": token_f1(ans, c["gold"]), "contain": float(bool(g) and (g in normalize(ans) or (bool(normalize(ans)) and normalize(ans) in g))),
            "fmt": float(ok), "none": float(not ans or ans.upper() == "NONE"), "ans": ans}


llm, tok, _ = make_llm()
sp = SamplingParams(temperature=0, max_tokens=200)
for d in ("/root/vtool/dev2/o0", "/root/vtool/eval/design_set"):
    cs, skipped = cases(d)
    res = {}
    for k in (0, 3, 6):
        demos = build_demos(k) if k else []
        prompts = [tok.apply_chat_template([{"role": "system", "content": EXTRACT_SYS_V3}] + demos +
                                           [{"role": "user", "content": f"Paragraphs:\n{SearchTool.render(c['paras'])}\n\nMain question: {c['question']}\nSub-question: {c['sub_q']}"}],
                                           tokenize=False, add_generation_prompt=True) for c in cs]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        res[k] = [judge(c, o.outputs[0].text) for c, o in zip(cs, outs)]
    print(f"\n{d}: {len(cs)} gold steps ({skipped} skipped: answer not found verbatim in a supporting paragraph)")
    for k, r in res.items():
        n = len(r)
        line = " ".join(f"{m} {sum(x[m] for x in r) / n:.3f}" for m in ("em", "f1", "contain", "fmt"))
        sub = " | ".join(f"{lab} EM {sum(x['em'] for x, c in zip(r, cs) if f(c)) / max(1, sum(1 for c in cs if f(c))):.3f}"
                         for lab, f in [("bridge", lambda c: not c["last"]), ("final", lambda c: c["last"])])
        print(f"  demos={k}: {line} | {sub}")
    for k in (3, 6):
        a = [x["em"] for x in res[0]]
        b = [x["em"] for x in res[k]]
        print(f"  demos={k} vs 0 (EM, per step): only 0 {sum(x > y for x, y in zip(a, b))}, only {k} {sum(y > x for x, y in zip(a, b))}")
    if d.endswith("o0"):
        for c, x0, x3 in list(zip(cs, res[0], res[3]))[:0]:
            pass
    wrong = [(c["sub_q"], c["gold"], x["ans"]) for c, x in zip(cs, res[0]) if x["f1"] < 0.5][:12]
    print("  sample errors (demos=0): " + " || ".join(f"{q} -> gold {g} / got {a}" for q, g, a in wrong))
