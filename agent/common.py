"""Shared pieces for P1 and M on the frozen MuSiQue sets (/root/vtool/eval).

- Data: items.jsonl + pools.jsonl. The agent only ever sees pool paragraphs through `search`.
- Shared search tool (decided on the design set, docs/week1_eval_set_and_search_tool.md):
  BM25 over `title + paragraph_text`, lowercase \\w+ tokens, top-4, ties broken by idx.
- Agents are written as generators that `yield` LLM requests; `run_batched` advances all items in
  lockstep so vLLM can batch the calls. Each request is (messages, max_tokens, stop) and the generator
  receives the generated text back. Calls and prompt/generated tokens are counted per item.
"""

import json
import os
import re
import sys
import time

from rank_bm25 import BM25Okapi

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, normalize, score_run  # noqa: E402,F401

EVAL_DIR = "/root/vtool/eval"
TOPK = 4
ABSTAIN = "unanswerable"


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def split_dir(split):
    """'design_set' / 'eval_set' live in the frozen eval folder; anything with a '/' is a directory path."""
    return split if "/" in split else f"{EVAL_DIR}/{split}"


def run_name(split):
    return split.replace("/root/vtool/", "").strip("/").replace("/", "_") if "/" in split else split


def load_split(split):
    d = split_dir(split)
    items = load_jsonl(f"{d}/items.jsonl")
    pools = {p["pool_id"]: p for p in load_jsonl(f"{d}/pools.jsonl")}
    return items, pools


def toks(text):
    return re.findall(r"\w+", text.lower())


class SearchTool:
    """The one search tool every agent condition uses."""

    def __init__(self, pools, k=TOPK):
        self.k = k
        self.pools = pools
        self.index = {pid: BM25Okapi([toks(q["title"] + " " + q["paragraph_text"]) for q in p["paragraphs"]])
                      for pid, p in pools.items()}

    def search(self, pool_id, query):
        s = self.index[pool_id].get_scores(toks(query))
        top = sorted(range(len(s)), key=lambda i: (-s[i], i))[: self.k]
        paras = self.pools[pool_id]["paragraphs"]
        return [paras[i] for i in top]

    @staticmethod
    def render(paras):
        return "\n\n".join(f"[{p['idx']}] {p['title']}: {p['paragraph_text']}" for p in paras)


def extract_json(text):
    """First {...} object in text (models sometimes wrap JSON in prose or code fences)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    blob = m.group(0)
    for end in range(len(blob), 0, -1):  # trim trailing junk after the object
        if blob[end - 1] == "}":
            try:
                return json.loads(blob[:end])
            except json.JSONDecodeError:
                continue
    return None


def run_batched(llm, tok, gens, sampling_factory, log_every=0):
    """Drive generator agents in lockstep. gens: dict key -> generator. Returns key -> (result, stats)."""
    stats = {k: {"calls": 0, "ptok": 0, "gtok": 0} for k in gens}
    pending, results = {}, {}
    for k, g in gens.items():
        try:
            pending[k] = next(g)
        except StopIteration as e:
            results[k] = e.value
    rnd = 0
    while pending:
        keys = list(pending)
        prompts, params = [], []
        for k in keys:
            msgs, max_tokens, stop = pending[k]
            prompts.append(msgs if isinstance(msgs, str) else tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            params.append(sampling_factory(max_tokens, stop))
        outs = llm.generate(prompts, params, use_tqdm=False)
        for k, o in zip(keys, outs):
            st = stats[k]
            st["calls"] += 1
            st["ptok"] += len(o.prompt_token_ids)
            st["gtok"] += len(o.outputs[0].token_ids)
            try:
                pending[k] = gens[k].send(o.outputs[0].text)
            except StopIteration as e:
                results[k] = e.value
                del pending[k]
        rnd += 1
        if log_every and rnd % log_every == 0:
            print(f"  round {rnd}: {len(pending)} items still running", flush=True)
    return {k: (results[k], stats[k]) for k in gens}


def make_llm(model="/root/vtool/models/Qwen2.5-7B-Instruct-AWQ", max_model_len=8192):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=0.85, enable_prefix_caching=True, seed=0)

    def factory(max_tokens, stop):
        return SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=stop or None, seed=0)

    return llm, llm.get_tokenizer(), factory


def write_run(path, items, outputs, extra_fields=("calls", "ptok", "gtok")):
    """Write the scoring-format run file plus a trace file next to it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f, open(path.replace(".jsonl", "_trace.jsonl"), "w", encoding="utf-8") as ft:
        for it in items:
            res, st = outputs[(it["id"], it["answerable"])]
            rec = {"id": it["id"], "answerable": it["answerable"], "pred": res["pred"], "retrieved": sorted(res["retrieved"])}
            rec.update({k: st[k] for k in extra_fields})
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ft.write(json.dumps({**rec, "trace": res.get("trace")}, ensure_ascii=False) + "\n")


def timed(fn):
    t0 = time.time()
    out = fn()
    return out, time.time() - t0
