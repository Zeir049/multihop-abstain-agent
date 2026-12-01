"""Why did the CoT reader score 112/300 in fullread_probe.py (M_SET) but 111/300 in cot_gatefree.py?
Same prompt, same contexts (sorted retrieved[:20]), greedy, offline vLLM. Only difference: batch composition
(300 answerable items vs all 600 items). Re-run the probe's M_SET batch and compare item by item."""

import json
import re
import sys

from vllm import SamplingParams

from common import SearchTool, make_llm
sys.path.insert(0, "/root/vtool/eval")
from scoring import score_item  # noqa: E402

_s = open("/root/vtool/agent/fullread_probe.py", encoding="utf-8").read()
exec(_s[_s.index("COT = ("):_s.index("items = [")])
D = "/root/vtool/dev3"
items = [json.loads(l) for l in open(f"{D}/items.jsonl", encoding="utf-8") if json.loads(l)["answerable"]]
pools = {p["pool_id"]: p for p in map(json.loads, open(f"{D}/pools.jsonl", encoding="utf-8"))}
mrun = {r["id"]: r for r in map(json.loads, open("/root/vtool/agent/runs/dev3/m3_research_qent_fc_trace.jsonl", encoding="utf-8")) if r["answerable"]}
gf = {r["id"]: r for r in map(json.loads, open("/root/vtool/agent/runs/dev3/cot_gatefree.jsonl", encoding="utf-8")) if r["answerable"]}
llm, tok, _ = make_llm()
prompts = [tok.apply_chat_template([{"role": "system", "content": COT},
                                    {"role": "user", "content": f"Documents:\n{SearchTool.render([pools[it['pool_id']]['paragraphs'][i] for i in sorted(mrun[it['id']]['retrieved'])[:20]])}\n\nQuestion: {it['question']}"}],
                                   tokenize=False, add_generation_prompt=True) for it in items]
outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=600), use_tqdm=False)
same_text = same_pred = em_a = em_b = 0
for it, o in zip(items, outs):
    t = o.outputs[0].text
    m = re.findall(r"Answer:\s*(.+)", t)
    p = m[-1].strip() if m else t.strip().split("\n")[-1]
    same_text += t == gf[it["id"]]["cot"]
    same_pred += p == gf[it["id"]]["pred"]
    em_a += score_item(p, it)["em"]
    em_b += score_item(gf[it["id"]]["pred"], it)["em"]
print(f"answerable-only batch EM {em_a:.0f}/300 | 600-item batch EM {em_b:.0f}/300 | identical CoT text {same_text}/300, identical answers {same_pred}/300")
