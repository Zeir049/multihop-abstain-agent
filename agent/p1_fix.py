"""P1-fix: frozen P1 (agent/p1.py, unchanged) + one fix fixed in docs/eval_analysis_plan.md §2 (2026-11-27).

Frozen defect: right after an Observation the model may write "Observation:" at once -> stop string -> empty
generation -> the parser returned "" as the answer. Fix (only when a search-step generation is empty):
  append "Thought:" to the transcript and generate once more (ReAct's original prompt ends every step with "Thought i:");
  still empty -> "unanswerable". Empty forced final answer (after 6 searches) -> "unanswerable", no retry.
Everything else (system prompt, rule text, stop strings, max tokens, parsing, search limit) is the frozen P1.
The re-generation counts as a call but not as a search. Every trigger is logged in the trace.

  python p1_fix.py <split> [strict|soft]   -> runs/<split>/p1fix_text_<rule>.jsonl
"""

import re
import sys

from common import SearchTool, load_split, make_llm, run_batched, run_name, write_run
from p1 import MAX_SEARCHES, system

STOP = ["Observation:", "\nObservation"]


def classify(text):
    if not text.strip():
        return "empty_again"
    fa = re.search(r"Final Answer:\s*(.*)", text, re.S)
    act = re.search(r"Action:\s*search\[(.*?)\]", text, re.S)
    if act and not (fa and fa.start() < act.start()):
        return "action"
    return "final_answer"


def agent(item, tool, tok, rule):
    head = tok.apply_chat_template([{"role": "system", "content": system(rule)},
                                    {"role": "user", "content": "Question: " + item["question"]}],
                                   tokenize=False, add_generation_prompt=True)
    pad, retrieved, trace, fixes = "Thought:", set(), [], []
    for step in range(MAX_SEARCHES + 1):
        if step == MAX_SEARCHES:
            pad += "\nThought: I must answer now.\nFinal Answer:"
        text = yield (head + pad, 400, STOP)
        if step == MAX_SEARCHES:
            pred = text.strip().split("\n")[0]
            if not pred.strip():
                fixes.append({"step": step, "where": "forced_final", "result": "empty->unanswerable"})
                pred = "unanswerable"
            return {"pred": pred, "retrieved": retrieved, "trace": {"searches": trace, "fix": fixes}}
        if not text.strip():                                  # the fix: only on an empty search-step generation
            pad += "Thought:"
            text = yield (head + pad, 400, STOP)
            res = classify(text)
            fixes.append({"step": step, "where": "search_step", "result": res})
            if res == "empty_again":
                return {"pred": "unanswerable", "retrieved": retrieved, "trace": {"searches": trace, "fix": fixes}}
        fa = re.search(r"Final Answer:\s*(.*)", text, re.S)
        act = re.search(r"Action:\s*search\[(.*?)\]", text, re.S)
        if act and not (fa and fa.start() < act.start()):
            q = act.group(1).strip()
            paras = tool.search(item["pool_id"], q)
            retrieved |= {p["idx"] for p in paras}
            trace.append({"query": q, "top": [p["idx"] for p in paras]})
            pad += text[: act.end()] + "\nObservation: " + tool.render(paras) + "\n"
        else:
            pred = fa.group(1).strip().split("\n")[0] if fa else text.strip().split("\n")[-1]
            return {"pred": pred, "retrieved": retrieved, "trace": {"searches": trace, "fix": fixes}}


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "design_set"
    rule = sys.argv[2] if len(sys.argv) > 2 else "strict"
    items, pools = load_split(split)
    tool = SearchTool(pools)
    llm, tok, factory = make_llm()
    gens = {(it["id"], it["answerable"]): agent(it, tool, tok, rule) for it in items}
    out = run_batched(llm, tok, gens, factory)
    path = f"/root/vtool/agent/runs/{run_name(split)}/p1fix_text_{rule}.jsonl"
    write_run(path, items, out)
    print("wrote", path)


if __name__ == "__main__":
    main()
