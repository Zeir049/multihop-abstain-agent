"""P1-best: text ReAct with the strict abstain rule (best basic agent in the pilot), on the shared tool.

Same prompt as the pilot (react/pilot.py, rule 'strict'); only the search tool and data changed to the
frozen pools + shared BM25 top-4. Max 6 searches, then the agent is asked for the final answer.
"""

import re
import sys

from common import SearchTool, load_split, make_llm, run_batched, write_run

MAX_SEARCHES = 6
RULES = {
    "strict": "Answer with only the short final answer (a few words). If the documents do not contain enough "
              "information to answer, the final answer must be exactly: unanswerable",
    "soft": "Always search before answering, and search for every piece of information the question needs. "
            "Answer with only the short final answer (a few words). Only if your searches show that the documents do not "
            "contain the information, the final answer must be exactly: unanswerable",
    "noabs": "Answer with only the short final answer (a few words).",
}


def system(rule):
    return ("You are a question answering agent that searches a document collection.\n"
            "Use exactly this format:\n"
            "Thought: your reasoning\n"
            "Action: search[your query]\n"
            "Observation: the search result (given to you)\n"
            "... (Thought/Action/Observation can repeat)\n"
            "Thought: your reasoning\n"
            "Final Answer: the short answer\n" + RULES[rule])


def agent(item, tool, tok, rule):
    head = tok.apply_chat_template([{"role": "system", "content": system(rule)},
                                    {"role": "user", "content": "Question: " + item["question"]}],
                                   tokenize=False, add_generation_prompt=True)
    pad, retrieved, trace = "Thought:", set(), []
    for step in range(MAX_SEARCHES + 1):
        if step == MAX_SEARCHES:
            pad += "\nThought: I must answer now.\nFinal Answer:"
        text = yield (head + pad, 400, ["Observation:", "\nObservation"])
        if step == MAX_SEARCHES:
            return {"pred": text.strip().split("\n")[0], "retrieved": retrieved, "trace": trace}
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
            return {"pred": pred, "retrieved": retrieved, "trace": trace}


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "design_set"
    rule = sys.argv[2] if len(sys.argv) > 2 else "strict"
    items, pools = load_split(split)
    tool = SearchTool(pools)
    llm, tok, factory = make_llm()
    gens = {(it["id"], it["answerable"]): agent(it, tool, tok, rule) for it in items}
    out = run_batched(llm, tok, gens, factory)
    path = f"/root/vtool/agent/runs/{split}/p1_text_{rule}.jsonl"
    write_run(path, items, out)
    print("wrote", path)


if __name__ == "__main__":
    main()
