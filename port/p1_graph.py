"""P1 (text ReAct, strict rule) as an explicit LangGraph StateGraph.

Same prompt, stop strings, parsing and 6-search limit as the frozen research code (agent/p1.py, rule 'strict');
only the control flow is expressed as graph nodes. The prompt is a raw chat-templated text that grows with every
Thought/Action/Observation, so the backend is called through `complete` (raw continuation), as in the research runs.

  think -> [Action: search[...] before any Final Answer?] -> search -> think ...
        \-> answer -> END          (after 6 searches the agent is forced: "Thought: I must answer now.\nFinal Answer:")
"""

import operator
import re
import sys
from typing import Annotated, TypedDict

from langgraph.graph import END, StateGraph

sys.path.insert(0, "/root/vtool/agent")
from p1 import MAX_SEARCHES, system  # noqa: E402
from signature import sha  # noqa: E402

STOP = ["Observation:", "\nObservation"]


def _bigger(a, b):
    return max(a, b)


class S(TypedDict, total=False):
    item: dict
    head: str
    pad: str
    step: int
    text: str
    retrieved: list
    trace: list
    fix: list
    pred: str
    calls: Annotated[int, operator.add]
    ptok: Annotated[int, operator.add]
    gtok: Annotated[int, operator.add]
    ctx_need_max: Annotated[int, _bigger]


def build(llm, tool, counter, rule="strict", fix=False):
    """counter: TokenCounter -- its tokenizer also renders the chat template for the raw prompt (as p1.py does with the vLLM tokenizer).
    fix=True -> P1-fix (agent/p1_fix.py, docs/eval_analysis_plan.md §2): an empty search-step generation is re-generated
    once with "Thought:" appended; still empty -> "unanswerable"; empty forced final answer -> "unanswerable"."""

    def head_for(item):
        return counter.tok.apply_chat_template([{"role": "system", "content": system(rule)},
                                                {"role": "user", "content": "Question: " + item["question"]}],
                                               tokenize=False, add_generation_prompt=True)

    def parse(text):
        fa = re.search(r"Final Answer:\s*(.*)", text, re.S)
        act = re.search(r"Action:\s*search\[(.*?)\]", text, re.S)
        return fa, act

    def init(s):
        return {"head": head_for(s["item"]), "pad": "Thought:", "step": 0, "retrieved": [], "trace": [], "fix": []}

    def classify(text):
        if not text.strip():
            return "empty_again"
        fa, act = parse(text)
        return "action" if act and not (fa and fa.start() < act.start()) else "final_answer"

    def think(s):
        pad = s["pad"]
        if s["step"] == MAX_SEARCHES:
            pad += "\nThought: I must answer now.\nFinal Answer:"
        prompt = s["head"] + pad
        need = counter.raw(prompt) + 400
        text, p, g = llm.complete(prompt, 400, STOP)
        upd = {"calls": 1, "ptok": p, "gtok": g, "ctx_need_max": need}
        if fix and s["step"] < MAX_SEARCHES and not text.strip():
            pad += "Thought:"
            prompt = s["head"] + pad
            text, p2, g2 = llm.complete(prompt, 400, STOP)
            upd = {"calls": 2, "ptok": p + p2, "gtok": g + g2, "ctx_need_max": max(need, counter.raw(prompt) + 400),
                   "fix": s["fix"] + [{"step": s["step"], "where": "search_step", "result": classify(text)}]}
        return {"pad": pad, "text": text, **upd}

    def route(s):
        if s["step"] == MAX_SEARCHES:
            return "answer"
        if fix and not s["text"].strip():
            return "answer"
        fa, act = parse(s["text"])
        return "search" if act and not (fa and fa.start() < act.start()) else "answer"

    def search(s):
        text = s["text"]
        _, act = parse(text)
        q = act.group(1).strip()
        paras = tool.search(s["item"]["pool_id"], q)
        return {"pad": s["pad"] + text[: act.end()] + "\nObservation: " + tool.render(paras) + "\n",
                "step": s["step"] + 1,
                "retrieved": sorted(set(s["retrieved"]) | {p["idx"] for p in paras}),
                "trace": s["trace"] + [{"query": q, "top": [p["idx"] for p in paras]}]}

    def answer(s):
        text = s["text"]
        if s["step"] == MAX_SEARCHES:
            pred = text.strip().split("\n")[0]
            if fix and not pred.strip():
                return {"pred": "unanswerable", "fix": s["fix"] + [{"step": s["step"], "where": "forced_final", "result": "empty->unanswerable"}]}
            return {"pred": pred}
        if fix and not text.strip():                      # re-generation was empty again
            return {"pred": "unanswerable"}
        fa, _ = parse(text)
        return {"pred": fa.group(1).strip().split("\n")[0] if fa else text.strip().split("\n")[-1]}

    g = StateGraph(S)
    for name, fn in [("init", init), ("think", think), ("search", search), ("answer", answer)]:
        g.add_node(name, fn)
    g.set_entry_point("init")
    g.add_edge("init", "think")
    g.add_conditional_edges("think", route, ["search", "answer"])
    g.add_edge("search", "think")
    g.add_edge("answer", END)
    graph = g.compile()
    graph.signature = {"graph": "p1_graph", "rule": rule, "fix": fix, "prompt_sha": {"system": sha(system(rule))},
                       "stop": STOP, "max_searches": MAX_SEARCHES}
    return graph


def run_item(graph, item):
    out = graph.invoke({"item": item, "calls": 0, "ptok": 0, "gtok": 0, "ctx_need_max": 0}, {"recursion_limit": 60})
    return {"id": item["id"], "answerable": item["answerable"], "pred": out["pred"], "retrieved": out["retrieved"],
            "calls": out["calls"], "ptok": out["ptok"], "gtok": out["gtok"], "ctx_need_max": out["ctx_need_max"],
            "trace": out["trace"], "fix": out.get("fix", [])}
