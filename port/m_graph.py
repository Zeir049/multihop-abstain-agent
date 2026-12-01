"""D (= M_final, `m3_research_qent_fc`) as an explicit LangGraph StateGraph.

Same prompts, parsing and code checks as the frozen research code (agent/m_proto.py, hash in docs/dev3_preregistration.md);
only the control flow is expressed as graph nodes:

  plan -> search_step -> [bridge rule ok?] -> extract -> (next step | reader) -> final_check -> END
                       \-> research -> [still broken?] -> abstain -> END
"""

import operator
import re
import sys
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph

sys.path.insert(0, "/root/vtool/agent")
from common import extract_json, normalize  # noqa: E402
from m_proto import EXTRACT_SYS_V3, PLAN_SYS, READER_SYS, fill, mentions, parse_plan, union  # noqa: E402
from signature import sha  # noqa: E402


def _bigger(a, b):
    return max(a, b)


class S(TypedDict, total=False):
    item: dict
    steps: list
    n: int                     # 1-based index of the step being run
    answers: dict
    sources: dict
    kept: list
    retrieved: list
    trace: dict
    paras: list
    sub_q: str
    bad: list
    pred: str
    calls: Annotated[int, operator.add]
    ptok: Annotated[int, operator.add]
    gtok: Annotated[int, operator.add]
    ctx_need_max: Annotated[int, _bigger]  # max over calls of (input tokens counted before sending + max output tokens)


_s = open("/root/vtool/agent/fullread_probe.py", encoding="utf-8").read()
exec(_s[_s.index("COT = ("):_s.index("items = [")])      # COT: the fixed CoT reader prompt of plan A (docs/A_cot_reader_preregistration.md)


def build(llm, tool, counter=None, qent=True, early=True, reader="kept"):
    assert reader in ("kept", "cot"), reader
    """Defaults = D. Ablations (plan §3), each one switch away from D:
      qent=False   D - question-entity exclusion (m_proto without --qent, with the final check kept)
      early=False  D - early abstain: the broken chain is only recorded (m_proto --no-early-abstain)
      reader="cot" A: the reader reads every retrieved paragraph (idx order, max 20) with the CoT prompt, 600 tokens,
                   answer = last 'Answer:' line (else last line); early abstain and the final check stay (cot_gatefree.py)"""
    def call(messages, max_tokens):
        need = (counter.chat(messages) if counter else 0) + max_tokens
        text, p, g = llm.chat(messages, max_tokens)
        if not counter:
            need = p + max_tokens
        return text, {"calls": 1, "ptok": p, "gtok": g, "ctx_need_max": need}

    def broken(s, deps, paras, skips=None):
        """skips (optional list): bridges let through by the question-entity exclusion (trace only, for signature.py)."""
        bad = []
        for j in deps:
            b, src = s["answers"].get(j), s["sources"].get(j)
            if not b or b == "NONE":
                bad.append(j)
            elif qent and mentions(s["item"]["question"], b):  # qent: a question entity is not new evidence
                if skips is not None:
                    skips.append(j)
                continue
            elif not any(mentions(p["title"] + " " + p["paragraph_text"], b, by_part=True) for p in paras
                         if src is None or p["idx"] != src["idx"]):
                bad.append(j)
        return bad

    def query_for(s, st):
        q = fill(st["q"], s["answers"])
        q += "".join(" " + s["answers"][d] for d in st["depends_on"]
                     if s["answers"].get(d) not in (None, "NONE") and normalize(s["answers"][d]) not in normalize(q))
        return q

    # ---- nodes -------------------------------------------------------------------------------------------
    def plan(s):
        text, c = call([{"role": "system", "content": PLAN_SYS}, {"role": "user", "content": "Question: " + s["item"]["question"]}], 300)
        steps = parse_plan(text, s["item"]["question"])
        return {"steps": steps, "n": 1, "answers": {}, "sources": {}, "kept": [], "retrieved": [],
                "trace": {"steps": [], "v2": True, "v3": True, "plan": steps}, **c}

    def search_step(s):
        st = s["steps"][s["n"] - 1]
        sub_q = query_for(s, st)
        paras = tool.search(s["item"]["pool_id"], sub_q)
        skips = []
        bad = broken(s, st["depends_on"], paras, skips) if st["depends_on"] else []
        rec = {"n": s["n"], "q": sub_q, "top": [p["idx"] for p in paras], "depends_on": st["depends_on"],
               "rule_fired": bool(bad), "switched_to_candidate": None, "qent_skip": skips}
        trace = {**s["trace"], "steps": s["trace"]["steps"] + [rec]}
        return {"sub_q": sub_q, "paras": paras, "bad": bad, "trace": trace,
                "retrieved": sorted(set(s["retrieved"]) | {p["idx"] for p in paras})}

    def research(s):
        st = s["steps"][s["n"] - 1]
        extra = [p for j in s["bad"] if s["answers"].get(j) not in (None, "NONE") for p in tool.search(s["item"]["pool_id"], s["answers"][j])]
        paras = union(s["paras"], extra)
        skips = []
        bad = broken(s, st["depends_on"], paras, skips)
        steps_tr = [dict(r) for r in s["trace"]["steps"]]
        steps_tr[-1]["after_research"] = bool(bad)
        steps_tr[-1]["qent_skip"] = sorted(set(steps_tr[-1].get("qent_skip") or []) | set(skips))
        return {"paras": paras, "bad": bad, "trace": {**s["trace"], "steps": steps_tr},
                "retrieved": sorted(set(s["retrieved"]) | {p["idx"] for p in paras})}

    def abstain(s):
        steps_tr = [dict(r) for r in s["trace"]["steps"]]
        steps_tr[-1]["chain_broken"] = True
        return {"pred": "unanswerable", "trace": {**s["trace"], "steps": steps_tr, "early_abstain_at": s["n"]}}

    def extract(s):
        paras, ids, cost = s["paras"], {p["idx"]: p for p in s["paras"]}, {"calls": 0, "ptok": 0, "gtok": 0, "ctx_need_max": 0}
        ans, src, fmt = "NONE", None, False
        req = [{"role": "system", "content": EXTRACT_SYS_V3},
               {"role": "user", "content": f"Paragraphs:\n{tool.render(paras)}\n\nMain question: {s['item']['question']}\nSub-question: {s['sub_q']}"}]
        for attempt in range(2):
            text, c = call(req, 200)
            cost = {k: (max(cost[k], c[k]) if k == "ctx_need_max" else cost[k] + c[k]) for k in cost}
            obj = extract_json(text) or {}
            ans = str(obj.get("answer", "")).strip()
            if not ans or ans.upper() == "NONE":
                ans, src, fmt = "NONE", None, True
                break
            try:
                p = ids.get(int(obj.get("para_idx", -1)))
            except (TypeError, ValueError):
                p = None
            quote = normalize(str(obj.get("quote", "")))
            fmt = p is not None and bool(quote) and quote in normalize(p["paragraph_text"]) and normalize(ans) in quote
            if fmt or (p is not None and attempt == 1):
                src = p
                break
            src = None
        n = s["n"]
        steps_tr = [dict(r) for r in s["trace"]["steps"]]
        # chain_broken is True only when early=False (D never reaches extract with a broken chain)
        steps_tr[-1].update({"chain_broken": bool(s.get("bad")), "answer": ans, "source": src["idx"] if src else None, "format_ok": fmt})
        kept = s["kept"] + ([src] if src is not None and src["idx"] not in {p["idx"] for p in s["kept"]} else [])
        return {"answers": {**s["answers"], n: ans}, "sources": {**s["sources"], n: src}, "kept": kept,
                "trace": {**s["trace"], "steps": steps_tr}, "n": n + 1, **cost}

    def kept_reader(s):          # D's reader (named so it does not shadow the `reader` argument)
        docs = s["kept"] or tool.search(s["item"]["pool_id"], s["item"]["question"])
        text, c = call([{"role": "system", "content": READER_SYS},
                        {"role": "user", "content": f"Documents:\n{tool.render(docs)}\n\nQuestion: {s['item']['question']}"}], 32)
        return {"pred": text.strip().split("\n")[0], "trace": {**s["trace"], "reader_docs": [p["idx"] for p in docs], "reader": "kept"}, **c}

    def cot_reader(s):
        P = tool.pools[s["item"]["pool_id"]]["paragraphs"]
        docs = [P[i] for i in sorted(s["retrieved"])[:20]]
        text, c = call([{"role": "system", "content": COT},
                        {"role": "user", "content": f"Documents:\n{tool.render(docs)}\n\nQuestion: {s['item']['question']}"}], 600)
        m = re.findall(r"Answer:\s*(.+)", text)
        pred = m[-1].strip() if m else text.strip().split("\n")[-1]
        return {"pred": pred, "trace": {**s["trace"], "reader_docs": [p["idx"] for p in docs], "cot": text, "reader": "cot"}, **c}

    def final_check(s):
        last = s["steps"][-1]["depends_on"] if s["steps"] else []
        bridges = [s["answers"][j] for j in last if s["answers"].get(j) not in (None, "NONE")]
        if not bridges:
            return {}
        P = tool.pools[s["item"]["pool_id"]]["paragraphs"]
        texts = [P[i]["title"] + " " + P[i]["paragraph_text"] for i in s["retrieved"]]
        ok = any(mentions(t, s["pred"], by_part=True) and all(mentions(t, b, by_part=True) for b in bridges) for t in texts)
        upd = {"trace": {**s["trace"], "final_check": {"bridges": bridges, "passed": ok, "reader_pred": s["pred"]}}}
        if not ok:
            upd["pred"] = "unanswerable"
        return upd

    # ---- graph -------------------------------------------------------------------------------------------
    g = StateGraph(S)
    reader_fn = cot_reader if reader == "cot" else kept_reader
    for name, fn in [("plan", plan), ("search_step", search_step), ("research", research), ("abstain", abstain),
                     ("extract", extract), ("reader", reader_fn), ("final_check", final_check)]:
        g.add_node(name, fn)
    g.set_entry_point("plan")
    g.add_edge("plan", "search_step")
    g.add_conditional_edges("search_step", lambda s: "research" if s["bad"] else "extract", ["research", "extract"])
    g.add_conditional_edges("research", lambda s: "abstain" if (s["bad"] and early) else "extract", ["abstain", "extract"])
    g.add_conditional_edges("extract", lambda s: "search_step" if s["n"] <= len(s["steps"]) else "reader", ["search_step", "reader"])
    g.add_edge("reader", "final_check")
    g.add_edge("final_check", END)
    g.add_edge("abstain", END)
    graph = g.compile()
    # what this graph was actually built with (checked against signature.EXPECTED by run_port.py)
    graph.signature = {"graph": "m_graph", "qent": qent, "early": early, "reader_node": reader_fn.__name__,
                       "prompt_sha": {"plan": sha(PLAN_SYS), "extract": sha(EXTRACT_SYS_V3),
                                      "reader": sha(COT if reader == "cot" else READER_SYS)}}
    return graph


def run_item(graph, item):
    out = graph.invoke({"item": item, "calls": 0, "ptok": 0, "gtok": 0, "ctx_need_max": 0}, {"recursion_limit": 60})
    return {"id": item["id"], "answerable": item["answerable"], "pred": out["pred"], "retrieved": out["retrieved"],
            "calls": out["calls"], "ptok": out["ptok"], "gtok": out["gtok"], "ctx_need_max": out["ctx_need_max"], "trace": out["trace"]}
