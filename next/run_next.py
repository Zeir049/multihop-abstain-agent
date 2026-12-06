"""COPY of port/run_port.py (frozen) for the extract-shortening experiment (next/docs/extract_short_plan.md).
Only conditions E0/E1/E2 (all = A with an extract switch). Graph: next/m_graph_x.py. Original docstring:
Run a LangGraph-ported condition (D, P1 strict, ABSTAIN) over a split and write scoring-format run + trace files.

  python run_port.py <split_dir> --cond D|P1|ABSTAIN --backend ollama|openai [--model NAME] [--pairs N] [--limit N]
                     [--workers 4] [--out PATH] [--compare FROZEN_RUN.jsonl]

--pairs N keeps the first N pair ids in sorted id order (both twins of each id); fixed before any result is seen.
Every LLM call is logged with the input tokens counted BEFORE sending (HF tokenizer) next to what the backend reported
(prompt_eval_count for Ollama), so truncation can be checked: input + max output <= num_ctx.
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/vtool/agent")
sys.path.insert(0, "/root/vtool/next")
sys.path.insert(0, "/root/vtool/port")
sys.path.insert(0, "/root/vtool/eval")
from backend import OllamaBackend, OpenAIBackend, TokenCounter  # noqa: E402
from common import SearchTool, load_split  # noqa: E402
from scoring_v2 import is_abstain, score_item, score_run  # noqa: E402  -- scoring v2 (plan §4); wraps the frozen scoring.py

XCOND = {"E0": ("v3", 200), "E1": ("short", 96), "E2": ("noquote", 48), "E2b": ("noquote6", 48)}  # E2b added after the run (plan 9.2)
XSHA = {"E0": "c4561e9c8ba0ba16", "E1": "1e958423f430d1ac", "E2": "638848e72f132263", "E2b": "6a65d5337687ba73"}  # pinned in docs/extract_short_plan.md
LOCAL_TOK = "/root/vtool/models/Qwen2.5-7B-Instruct-AWQ"  # same tokenizer files as Qwen/Qwen2.5-7B-Instruct


class LoggedLLM:
    """Wraps a backend; records (counted input tokens, backend-reported input tokens, max_tokens, generated) per call."""

    def __init__(self, llm, counter):
        self.llm, self.counter, self.log, self.lock = llm, counter, [], threading.Lock()

    def _rec(self, kind, counted, out, max_tokens):
        with self.lock:
            self.log.append({"kind": kind, "counted": counted, "reported": out[1], "gen": out[2], "max_tokens": max_tokens})
        return out

    def chat(self, messages, max_tokens, stop=None):
        return self._rec("chat", self.counter.chat(messages), self.llm.chat(messages, max_tokens, stop), max_tokens)

    def complete(self, prompt, max_tokens, stop=None):
        return self._rec("raw", self.counter.raw(prompt), self.llm.complete(prompt, max_tokens, stop), max_tokens)


class VramPoller:
    """Peak GPU memory used (nvidia-smi, whole device) while the run is going."""

    def __init__(self, every=1.0):
        self.peak, self.every, self.stop = 0, every, threading.Event()

    def _loop(self):
        while not self.stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                self.peak = max(self.peak, max(int(x) for x in out.split()))
            except Exception:  # noqa: BLE001 -- no GPU tool: leave peak at 0
                pass
            self.stop.wait(self.every)

    def __enter__(self):
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()


def full_metrics(items, recs):
    """Scoring-module metrics + pair joint, An+Sf (MuSiQue Full), answered rate, precision when answered, abstain P/R."""
    m = score_run(items, recs)
    by = {(i["id"], i["answerable"]): i for i in items}
    pr = {(r["id"], r["answerable"]): r["pred"] for r in recs}
    em = lambda k: score_item(pr[k], by[k])["em"]  # noqa: E731
    ids = sorted({i["id"] for i in items})
    ansf = 0.0
    for i in ids:
        a, u = (i, True), (i, False)
        if not is_abstain(pr[a]) and is_abstain(pr[u]):     # sufficiency right on both twins -> answer F1 counts
            ansf += score_item(pr[a], by[a])["f1"]
    answered = [k for k in by if not is_abstain(pr[k])]
    abst = [k for k in by if is_abstain(pr[k])]
    unans = [k for k in by if not by[k]["answerable"]]
    m.update({
        "n_items": len(items),
        "correct_total": sum(em(k) for k in by),
        "correct_answerable": sum(em(k) for k in by if by[k]["answerable"]),
        "correct_unanswerable": sum(em(k) for k in unans),
        "false_abstain": sum(is_abstain(pr[k]) for k in by if by[k]["answerable"]),
        "pair_joint": sum(em((i, True)) == 1 and em((i, False)) == 1 for i in ids),
        "AnSf": 100 * ansf / len(ids),
        "answered_rate": len(answered) / len(by),
        "acc_when_answered": (sum(em(k) for k in answered) / len(answered)) if answered else float("nan"),
        "abstain_precision": (sum(not by[k]["answerable"] for k in abst) / len(abst)) if abst else float("nan"),
        "abstain_recall": sum(is_abstain(pr[k]) for k in unans) / len(unans),
    })
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split")
    ap.add_argument("--cond", default="D", choices=["E0", "E1", "E2", "E2b"],
                    help="P1 = frozen P1 strict; P1FIX = P1-fix strict; SOFTFIX = P1-fix with the soft rule (plan §2); "
                         "P0 = question only; DNOQENT / DNOEARLY = D minus question-entity exclusion / early abstain; "
                         "A = D with the CoT reader (plan §3). D - final check is computed from the D trace.")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing run file instead of resuming it")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--pairs", type=int, default=0, help="first N pair ids in sorted order")
    ap.add_argument("--limit", type=int, default=0, help="first N items in file order (port check)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--tokenizer", default=LOCAL_TOK if os.path.isdir(LOCAL_TOK) else "Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--num_ctx", type=int, default=8192)
    a = ap.parse_args()

    items, pools = load_split(a.split)
    if a.pairs:
        keep = set(sorted({i["id"] for i in items})[: a.pairs])
        items = [i for i in items if i["id"] in keep]
    if a.limit:
        items = items[: a.limit]

    counter = TokenCounter(a.tokenizer)
    tool = SearchTool(pools)
    llm = None
    if a.cond != "ABSTAIN":
        base = (OllamaBackend(a.model or "qwen2.5:7b-instruct-q4_K_M", num_ctx=a.num_ctx) if a.backend == "ollama"
                else OpenAIBackend(a.model or "/root/vtool/models/Qwen2.5-7B-Instruct-AWQ", a.base_url or "http://localhost:8000/v1"))
        llm = LoggedLLM(base, counter)
    from m_graph_x import EXTRACT_PROMPTS, build, run_item
    mode, xmax = XCOND[a.cond]
    graph = build(llm, tool, counter, qent=True, early=True, reader="cot", extract_mode=mode, extract_max=xmax)

    from signature import check_item, check_signature, events, sha
    sig = graph.signature
    check_signature("A", sig)                         # base = A (frozen signature.py)
    assert (sig["extract_mode"], sig["extract_max"]) == XCOND[a.cond], sig
    assert sig["prompt_sha"]["extract"] == sha(EXTRACT_PROMPTS[mode]) == XSHA[a.cond], sig   # pinned in the plan
    sig_id = sha(json.dumps(sig, sort_keys=True))
    print(f"condition {a.cond}: signature {sig_id} {json.dumps(sig, sort_keys=True)}", flush=True)

    name = os.path.basename(a.split.rstrip("/"))
    out = a.out or f"/root/vtool/next/runs/{name}_{a.backend}_{a.cond}{'_p%d' % a.pairs if a.pairs else ''}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    trace_path, calls_path = out.replace(".jsonl", "_trace.jsonl"), out.replace(".jsonl", "_calls.jsonl")
    if a.fresh:
        for p in (out, trace_path, calls_path):
            if os.path.exists(p):
                os.remove(p)
    # resume: items already in the run file are kept and skipped (run file = one line per finished item)
    done = {}
    if os.path.exists(out):
        done = {(r["id"], r["answerable"]): r for r in map(json.loads, open(out, encoding="utf-8")) if r.get("pred") is not None}
    todo = [it for it in items if (it["id"], it["answerable"]) not in done]
    if done:
        print(f"resuming {out}: {len(done)} items already done, {len(todo)} to run", flush=True)
    lock = threading.Lock()

    def one(it):
        s = time.time()
        if a.cond == "ABSTAIN":
            r = {"id": it["id"], "answerable": it["answerable"], "pred": "unanswerable", "retrieved": [], "calls": 0,
                 "ptok": 0, "gtok": 0, "ctx_need_max": 0, "trace": None}
        else:
            r = run_item(graph, it)
        check_item("A", r)                          # raises before the item is written if the variant misbehaves
        r["latency_s"] = time.time() - s
        r["peak_vram_gb"] = vram.peak / 1024
        base = {k: r[k] for k in ("id", "answerable", "pred", "retrieved", "calls", "ptok", "gtok", "ctx_need_max", "latency_s", "peak_vram_gb")}
        with lock:                                     # append + flush per item so a broken session can resume
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(base, ensure_ascii=False) + "\n")
            with open(trace_path, "a", encoding="utf-8") as ft:
                ft.write(json.dumps({**base, "trace": r["trace"], "fix": r.get("fix"), "sig": sig_id}, ensure_ascii=False) + "\n")
        return base

    t0 = time.time()
    with VramPoller() as vram, ThreadPoolExecutor(a.workers) as ex:
        new = list(ex.map(one, todo))
    wall = time.time() - t0
    if llm:
        with open(calls_path, "a", encoding="utf-8") as f:
            for c in llm.log:
                f.write(json.dumps(c) + "\n")

    got = {**done, **{(r["id"], r["answerable"]): r for r in new}}
    recs = [got[(it["id"], it["answerable"])] for it in items]
    m = full_metrics(items, recs)
    calls = [json.loads(l) for l in open(calls_path)] if (llm and os.path.exists(calls_path)) else []
    fixes = [json.loads(l).get("fix") or [] for l in open(trace_path, encoding="utf-8")] if a.cond in ("P1FIX", "SOFTFIX") else []
    summ = {
        "cond": a.cond, "backend": a.backend, "model": (llm.llm.model if llm else None), "split": a.split,
        "n_items": len(items), "workers": a.workers, "wall_s": wall, "peak_vram_gb": vram.peak / 1024,
        "metrics": m,
        "cost": {"mean_calls": m["mean_calls"], "mean_ptok": m["mean_ptok"], "mean_gtok": m["mean_gtok"],
                 "mean_latency_s": m["mean_latency_s"], "wall_s_per_item": wall / max(1, len(todo))},
        "context": {"num_ctx": a.num_ctx, "max_input_counted": max((c["counted"] for c in calls), default=0),
                    "max_input_plus_max_output": max((r["ctx_need_max"] for r in recs), default=0),
                    "items_over_limit": sum(r["ctx_need_max"] > a.num_ctx for r in recs), "n_calls": len(calls),
                    "calls_reported_ne_counted": sum(c["reported"] != c["counted"] for c in calls),
                    "calls_reported_lt_counted": sum(c["reported"] < c["counted"] for c in calls),
                    "max_abs_diff_reported_vs_counted": max((abs(c["reported"] - c["counted"]) for c in calls), default=0)},
    }
    if a.compare:
        ref = {(r["id"], r["answerable"]): r for r in map(json.loads, open(a.compare, encoding="utf-8"))}
        summ["compare"] = {"ref": a.compare,
                           "identical_pred": sum(r["pred"] == ref[(r["id"], r["answerable"])]["pred"] for r in recs),
                           "identical_calls": sum(r["calls"] == ref[(r["id"], r["answerable"])]["calls"] for r in recs),
                           "n": len(recs)}
    if a.cond in ("P1FIX", "SOFTFIX"):
        flat = [x for fx in fixes for x in fx]
        summ["fix"] = {"items_triggered": sum(bool(fx) for fx in fixes), "triggers": len(flat),
                       "results": {k: sum(x["result"] == k for x in flat) for k in sorted({x["result"] for x in flat})}}
    summ["signature"], summ["signature_id"] = sig, sig_id
    tr_all = [json.loads(l) for l in open(trace_path, encoding="utf-8")]
    want = {(it["id"], it["answerable"]) for it in items}
    tr_all = [x for x in tr_all if (x["id"], x["answerable"]) in want]
    summ["signature_ids_in_trace"] = sorted({x.get("sig", "none (before 2026-11-29)") for x in tr_all})
    summ["events"] = events("A", tr_all)
    summ["resumed_from"] = len(done)
    # peak VRAM over the whole run, including items finished in earlier (resumed) sessions
    summ["peak_vram_gb"] = max([summ["peak_vram_gb"]] + [float(r.get("peak_vram_gb") or 0) for r in recs])
    summ["cost"]["sum_latency_s"] = sum(float(r.get("latency_s") or 0) for r in recs)   # = run time when sequential
    with open(out.replace(".jsonl", "_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    show = ["correct_total", "correct_answerable", "correct_unanswerable", "false_abstain", "pair_joint", "AnSf",
            "answered_rate", "acc_when_answered", "abstain_precision", "abstain_recall"]
    print(json.dumps({"cond": a.cond, "n_items": len(items), **{k: round(m[k], 3) for k in show}, "fix": summ.get("fix"),
                      "cost": {k: round(v, 2) for k, v in summ["cost"].items()}, "context": summ["context"],
                      "peak_vram_gb": round(summ["peak_vram_gb"], 2), **({"compare": summ["compare"]} if a.compare else {}),
                      "signature_id": sig_id, "signature_ids_in_trace": summ["signature_ids_in_trace"], "events": summ["events"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
