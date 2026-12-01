"""Gate-free CoT reader run on dev3 (all 600 items), per docs/A_cot_reader_preregistration.md.
The COT prompt and the fc function are loaded verbatim from fullread_probe.py and power_dev3.py.
Output: runs/dev3/cot_gatefree.jsonl (one record per item with the CoT text, answer, gate signals, tokens)."""

import json
import re
import sys
import time

from vllm import SamplingParams

from common import SearchTool, make_llm, normalize
sys.path.insert(0, "/root/vtool/eval")
from scoring import evidence, is_abstain  # noqa: E402

_s = open("/root/vtool/agent/fullread_probe.py", encoding="utf-8").read()
exec(_s[_s.index("COT = ("):_s.index("items = [")])                       # COT (fixed prompt)
_p = open("/root/vtool/agent/power_dev3.py", encoding="utf-8").read()
exec(_p[_p.index("def mentions"):_p.index("def p_two")])                    # mentions(), fc() (fixed check)

D, RUN, OUT = "/root/vtool/dev3", "/root/vtool/agent/runs/dev3/m3_research_qent_fc_trace.jsonl", "/root/vtool/agent/runs/dev3/cot_gatefree.jsonl"


def cot_chain_ok(cot, pred, paras):
    """Gate G (fixed before running): titles of retrieved paragraphs cited in the CoT, in order of first mention,
    must be pairwise connected by some retrieved paragraph, and the answer must co-occur with the last one."""
    if is_abstain(pred):
        return False
    texts = [p["title"] + " " + p["paragraph_text"] for p in paras]
    c, pos = normalize(cot), []
    for p in paras:
        t = normalize(p["title"])
        if len(t) >= 3 and mentions(cot, p["title"]):
            i = c.find(t)
            pos.append((i if i >= 0 else len(c), p["title"]))
    seen, E = set(), []
    for _, t in sorted(pos):
        if t not in seen:
            seen.add(t)
            E.append(t)
    if not E:
        return False
    for a, b in zip(E, E[1:]):
        if not any(mentions(x, a) and mentions(x, b) for x in texts):
            return False
    return any(mentions(x, pred) and mentions(x, E[-1]) for x in texts)


items = [json.loads(l) for l in open(f"{D}/items.jsonl", encoding="utf-8")]
by = {(i["id"], i["answerable"]): i for i in items}
pools = {p["pool_id"]: p for p in map(json.loads, open(f"{D}/pools.jsonl", encoding="utf-8"))}
tr = {(r["id"], r["answerable"]): r for r in map(json.loads, open(RUN, encoding="utf-8"))}
keys = [(i["id"], i["answerable"]) for i in items]

llm, tok, _ = make_llm()
sp = SamplingParams(temperature=0, max_tokens=600)
ctx, prompts = {}, []
for k in keys:
    P = pools[by[k]["pool_id"]]["paragraphs"]
    ctx[k] = [P[i] for i in sorted(tr[k]["retrieved"])[:20]]
    prompts.append(tok.apply_chat_template([{"role": "system", "content": COT},
                                            {"role": "user", "content": f"Documents:\n{SearchTool.render(ctx[k])}\n\nQuestion: {by[k]['question']}"}],
                                           tokenize=False, add_generation_prompt=True))
t0 = time.time()
outs = llm.generate(prompts, sp, use_tqdm=False)
elapsed = time.time() - t0
with open(OUT, "w", encoding="utf-8") as f:
    for k, o in zip(keys, outs):
        text = o.outputs[0].text
        m = re.findall(r"Answer:\s*(.+)", text)
        pred = m[-1].strip() if m else text.strip().split("\n")[-1]
        t = tr[k]["trace"] or {}
        allp = [pools[by[k]["pool_id"]]["paragraphs"][i] for i in tr[k]["retrieved"]]
        rec = {"id": k[0], "answerable": k[1], "pred": pred, "cot": text, "n_docs": len(ctx[k]),
               "rule_pass": "early_abstain_at" not in t,
               "fc_pass": (not is_abstain(pred)) and not is_abstain(fc(pred, t, allp)),
               "g_pass": cot_chain_ok(text, pred, allp),
               "evidence_complete": (evidence(tr[k], by[k])[0] == 1) if k[1] else None,
               "gtok": len(o.outputs[0].token_ids), "ptok": len(o.prompt_token_ids)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"done: {len(keys)} items in {elapsed:.0f}s (batched, {elapsed / len(keys):.2f}s/item amortized)")
