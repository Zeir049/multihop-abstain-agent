"""P0 (question only, no retrieval) as a one-node LangGraph StateGraph.
Prompt and settings are those of the week-1 pilot (react/pilot.py, cond p0): system P0_SYSTEM, user = question,
max 32 output tokens, answer = first line of the output."""

import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, StateGraph

from signature import sha

_src = open("/root/vtool/react/pilot.py", encoding="utf-8").read()
_ns = {}
exec(re.search(r"^ABSTAIN = .*$", _src, re.M).group(0), _ns)
exec(re.search(r"^P0_SYSTEM = .*$", _src, re.M).group(0), _ns)
P0_SYSTEM = _ns["P0_SYSTEM"]


class S(TypedDict, total=False):
    item: dict
    pred: str
    calls: Annotated[int, operator.add]
    ptok: Annotated[int, operator.add]
    gtok: Annotated[int, operator.add]
    ctx_need_max: int


def build(llm, tool=None, counter=None):
    def answer(s):
        msgs = [{"role": "system", "content": P0_SYSTEM}, {"role": "user", "content": s["item"]["question"]}]
        need = (counter.chat(msgs) if counter else 0) + 32
        text, p, g = llm.chat(msgs, 32)
        return {"pred": text.strip().split("\n")[0], "calls": 1, "ptok": p, "gtok": g,
                "ctx_need_max": need if counter else p + 32}

    g = StateGraph(S)
    g.add_node("answer", answer)
    g.set_entry_point("answer")
    g.add_edge("answer", END)
    graph = g.compile()
    graph.signature = {"graph": "p0_graph", "prompt_sha": {"system": sha(P0_SYSTEM)}}
    return graph


def run_item(graph, item):
    out = graph.invoke({"item": item, "calls": 0, "ptok": 0, "gtok": 0})
    return {"id": item["id"], "answerable": item["answerable"], "pred": out["pred"], "retrieved": [],
            "calls": out["calls"], "ptok": out["ptok"], "gtok": out["gtok"], "ctx_need_max": out["ctx_need_max"], "trace": None}
