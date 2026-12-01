"""Week-1 pilot: does a basic ReAct agent answer from memory instead of its search results?

Qwen2.5-7B-Instruct (4-bit AWQ) on a fixed 60-item MuSiQue-Full design set (30 answerable /
unanswerable pairs). Conditions:
  p0            question only, no tools
  text          classic ReAct text loop (Thought / Action: search[...] / Observation)
  tool          native tool-calling loop (what LangGraph's prebuilt ReAct agent sends)
  *_corrupt     same loop, but search returns paragraphs of a different question
All agents in a condition advance in lockstep so vLLM can batch them.
"""

import argparse
import json
import os
import re
import string
import time

from rank_bm25 import BM25Okapi
from vllm import LLM, SamplingParams

ABSTAIN = "unanswerable"
MAX_SEARCHES = 6
TOPK = 2

SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the document collection for this question and return the most relevant paragraphs.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search query"}},
            "required": ["query"],
        },
    },
}

# P1 prompt variants: how the basic agent is told about abstaining
RULES = {
    "strict": "Answer with only the short final answer (a few words). If the documents do not contain enough "
              f"information to answer, the final answer must be exactly: {ABSTAIN}",
    "soft": "Always search before answering, and search for every piece of information the question needs. "
            "Answer with only the short final answer (a few words). Only if your searches show that the documents do not "
            f"contain the information, the final answer must be exactly: {ABSTAIN}",
    "noabs": "Answer with only the short final answer (a few words).",
}
FINAL_RULE = RULES["strict"]


def tool_system(rule):
    return "You are a question answering agent. Use the search tool to find evidence in the documents before answering. " + RULES[rule]


def text_system(rule):
    return (
        "You are a question answering agent that searches a document collection.\n"
        "Use exactly this format:\n"
        "Thought: your reasoning\n"
        "Action: search[your query]\n"
        "Observation: the search result (given to you)\n"
        "... (Thought/Action/Observation can repeat)\n"
        "Thought: your reasoning\n"
        "Final Answer: the short answer\n" + RULES[rule]
    )


TOOL_SYSTEM = tool_system("strict")
P0_SYSTEM = f"Answer the question with only a short answer (a few words). If you do not know, answer exactly: {ABSTAIN}"


# ---------------------------------------------------------------- scoring
def normalize(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not p or not g or common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def score(pred, item):
    abstained = normalize(pred) == ABSTAIN or ABSTAIN in normalize(pred).split()
    golds = [item["answer"]] + item.get("answer_aliases", [])
    if not item["answerable"]:
        return {"correct": abstained, "f1": float(abstained), "abstained": abstained}
    if abstained:
        return {"correct": False, "f1": 0.0, "abstained": True}
    em = any(normalize(pred) == normalize(g) for g in golds)
    return {"correct": em, "f1": max(f1(pred, g) for g in golds), "abstained": False}


# ---------------------------------------------------------------- data
def pick_design_set(path, n_pairs, seed):
    import random
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    by_q = {}
    for r in rows:
        by_q.setdefault(r["question"], []).append(r)
    pairs = [v for v in by_q.values() if len(v) == 2 and {x["answerable"] for x in v} == {True, False}]
    rng = random.Random(seed)
    strata = {}
    for p in pairs:
        strata.setdefault(p[0]["id"].split("__")[0][:4], []).append(p)  # 2hop / 3hop / 4hop
    total = sum(len(v) for v in strata.values())
    chosen = []
    for k in sorted(strata):
        take = round(n_pairs * len(strata[k]) / total)
        chosen += rng.sample(strata[k], take)
    chosen = chosen[:n_pairs]
    items = [x for p in chosen for x in sorted(p, key=lambda r: not r["answerable"])]
    return items


class Searcher:
    def __init__(self, items):
        self.items = items
        self.index = []
        for it in items:
            docs = [p["title"] + " " + p["paragraph_text"] for p in it["paragraphs"]]
            self.index.append((BM25Okapi([d.lower().split() for d in docs]), it["paragraphs"]))

    def search(self, idx, query, corrupt=False):
        if corrupt:  # paragraphs of an unrelated question, same retriever
            idx = (idx + len(self.items) // 2 + 1) % len(self.items)
        bm, paras = self.index[idx]
        scores = bm.get_scores(query.lower().split())
        top = sorted(range(len(paras)), key=lambda i: -scores[i])[:TOPK]
        return "\n\n".join(f"[{paras[i]['title']}] {paras[i]['paragraph_text']}" for i in top), top


# ---------------------------------------------------------------- agents
def parse_tool_call(text):
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not m:
        return None
    try:
        call = json.loads(m.group(1))
        return call.get("arguments", {}).get("query")
    except json.JSONDecodeError:
        return None


def run_tool_agents(llm, tok, items, searcher, corrupt, params, rule):
    states = [{"msgs": [{"role": "system", "content": tool_system(rule)}, {"role": "user", "content": it["question"]}],
               "searches": [], "done": False, "final": "", "first_content": None, "calls": 0, "ptok": 0, "gtok": 0}
              for it in items]
    for step in range(MAX_SEARCHES + 1):
        active = [i for i, s in enumerate(states) if not s["done"]]
        if not active:
            break
        prompts = []
        for i in active:
            s = states[i]
            if step == MAX_SEARCHES:
                s["msgs"].append({"role": "user", "content": "Stop searching. " + RULES[rule]})
                prompts.append(tok.apply_chat_template(s["msgs"], tokenize=False, add_generation_prompt=True))
            else:
                prompts.append(tok.apply_chat_template(s["msgs"], tools=[SEARCH_TOOL], tokenize=False, add_generation_prompt=True))
        outs = llm.generate(prompts, params, use_tqdm=False)
        for i, out in zip(active, outs):
            s, text = states[i], out.outputs[0].text
            s["calls"] += 1
            s["ptok"] += len(out.prompt_token_ids)
            s["gtok"] += len(out.outputs[0].token_ids)
            if s["first_content"] is None:
                s["first_content"] = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
            query = parse_tool_call(text) if step < MAX_SEARCHES else None
            if query is None:
                s["final"], s["done"] = text.strip(), True
                continue
            obs, top = searcher.search(i, query, corrupt)
            s["searches"].append({"query": query, "top": top, "pre_text": re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()})
            s["msgs"] += [{"role": "assistant", "content": text}, {"role": "tool", "content": obs}]
    return states


def run_text_agents(llm, tok, items, searcher, corrupt, params, rule):
    heads = [tok.apply_chat_template([{"role": "system", "content": text_system(rule)},
                                      {"role": "user", "content": "Question: " + it["question"]}],
                                     tokenize=False, add_generation_prompt=True) for it in items]
    states = [{"pad": "Thought:", "searches": [], "done": False, "final": "", "first_content": None,
               "calls": 0, "ptok": 0, "gtok": 0} for _ in items]
    stop = SamplingParams(temperature=0.0, max_tokens=400, stop=["Observation:", "\nObservation"], seed=0)
    for step in range(MAX_SEARCHES + 1):
        active = [i for i, s in enumerate(states) if not s["done"]]
        if not active:
            break
        if step == MAX_SEARCHES:
            for i in active:
                states[i]["pad"] += "\nThought: I must answer now.\nFinal Answer:"
        outs = llm.generate([heads[i] + states[i]["pad"] for i in active], stop, use_tqdm=False)
        for i, out in zip(active, outs):
            s, text = states[i], out.outputs[0].text
            s["calls"] += 1
            s["ptok"] += len(out.prompt_token_ids)
            s["gtok"] += len(out.outputs[0].token_ids)
            if s["first_content"] is None:
                s["first_content"] = text.split("Action:")[0].strip()
            fa = re.search(r"Final Answer:\s*(.*)", text, re.S)
            act = re.search(r"Action:\s*search\[(.*?)\]", text, re.S)
            if step == MAX_SEARCHES:
                s["final"], s["done"] = text.strip().split("\n")[0], True
            elif act and not (fa and fa.start() < act.start()):
                obs, top = searcher.search(i, act.group(1).strip(), corrupt)
                s["searches"].append({"query": act.group(1).strip(), "top": top, "pre_text": text.split("Action:")[0].strip()})
                s["pad"] += text[: act.end()] + "\nObservation: " + obs + "\n"
            else:
                s["final"] = (fa.group(1).strip().split("\n")[0] if fa else text.strip().split("\n")[-1])
                s["done"] = True
    return states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/vtool/models/Qwen2.5-7B-Instruct-AWQ"))
    ap.add_argument("--data", default=os.path.expanduser("~/vtool/ext/musique/musique_full_v1.0_dev.jsonl"))
    ap.add_argument("--out_dir", default=os.path.expanduser("~/vtool/react/results"))
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conds", default="p0,text,tool,text_corrupt,tool_corrupt")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    items = pick_design_set(a.data, a.pairs, a.seed)
    with open(os.path.join(a.out_dir, "design_set_ids.json"), "w") as f:
        json.dump([it["id"] for it in items], f, indent=1)
    print("design set", len(items), "items")

    llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=0.85, enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    searcher = Searcher(items)
    gen = SamplingParams(temperature=0.0, max_tokens=400, seed=0)

    for cond in a.conds.split(","):
        t0 = time.time()
        if cond == "p0":
            prompts = [tok.apply_chat_template([{"role": "system", "content": P0_SYSTEM}, {"role": "user", "content": it["question"]}],
                                               tokenize=False, add_generation_prompt=True) for it in items]
            outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32, seed=0), use_tqdm=False)
            states = [{"final": o.outputs[0].text.strip().split("\n")[0], "searches": [], "calls": 1, "first_content": "",
                       "ptok": len(o.prompt_token_ids), "gtok": len(o.outputs[0].token_ids)} for o in outs]
        else:
            parts = cond.split("_")
            rule = next((p for p in parts if p in RULES), "strict")
            runner = run_text_agents if parts[0] == "text" else run_tool_agents
            states = runner(llm, tok, items, searcher, "corrupt" in parts, gen, rule)
        with open(os.path.join(a.out_dir, f"{cond}.jsonl"), "w", encoding="utf-8") as f:
            for it, s in zip(items, states):
                s.pop("msgs", None)
                s.pop("pad", None)
                rec = {"id": it["id"], "question": it["question"], "answerable": it["answerable"], "answer": it["answer"],
                       "aliases": it.get("answer_aliases", []),
                       "supporting": [i for i, p in enumerate(it["paragraphs"]) if p["is_supporting"]], **s, **score(s["final"], it)}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        acc = sum(score(s["final"], it)["correct"] for it, s in zip(items, states)) / len(items)
        print(f"{cond}: acc {acc:.3f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
