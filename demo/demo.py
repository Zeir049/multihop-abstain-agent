"""Presentation demo: run one dev3 pair (answerable + unanswerable twin) through the evaluated graph and print what it did.

  python demo/demo.py --pair <pair id> --cond P1FIX|D [--backend ollama --model qwen2.5-7b-pinned]
  python demo/demo.py --warmup                        # one short model call (loads the model into memory)

The graphs are imported unchanged from port/m_graph.py and port/p1_graph.py and built exactly as port/run_port.py
builds --cond D and --cond P1FIX (same backend, token counter, search tool, switches and signature check). The demo only
watches the graph run (LangGraph stream of node updates) and prints it; the prediction is the graph's own output.
Paths: VTOOL_ROOT (default /root/vtool). Note: port/run_port.py and the graph modules put /root/vtool/... on sys.path
themselves, so the frozen code must still be at /root/vtool (true locally and on Colab).
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")     # only the tokenizer is used; hide the "no PyTorch" notice
ROOT = os.environ.get("VTOOL_ROOT", "/root/vtool")
for sub in ("agent", "port", "eval"):
    sys.path.insert(0, f"{ROOT}/{sub}")

WIDTH = int(os.environ.get("DEMO_WIDTH", "100"))


# ---- printing helpers (display only) ---------------------------------------------------------------------
ESC = re.compile(r"(\033\[[0-9;]*m)")


def cw(c):
    if unicodedata.combining(c):
        return 0
    return 2 if unicodedata.east_asian_width(c) in "WF" else 1


def cut(s, width=WIDTH):
    """One line, at most `width` terminal columns (Hangul counts 2; colour codes count 0)."""
    s = str(s)
    lead = s[: len(s) - len(s.lstrip(" "))]
    s = lead + " ".join(s.split())
    if sum(map(cw, ESC.sub("", s))) <= width:
        return s
    out, n = [], 0
    for part in ESC.split(s):
        if ESC.fullmatch(part):
            out.append(part)
            continue
        for c in part:
            if n + cw(c) > width - 1:
                return "".join(out) + "…" + RST
            out.append(c)
            n += cw(c)
    return "".join(out)


B, DIM, G, R, Y, C, RST = "\033[1m", "\033[2m", "\033[32m", "\033[31m", "\033[33m", "\033[36m", "\033[0m"
if os.environ.get("NO_COLOR"):
    B = DIM = G = R = Y = C = RST = ""


def say(s="", color="", width=WIDTH):
    print(f"{color}{cut(s, width)}{RST if color else ''}", flush=True)


# ---- the evaluated condition, built as run_port.py builds it ----------------------------------------------
def build_condition(cond, backend, model, base_url, num_ctx, items_needed):
    from backend import OllamaBackend, OpenAIBackend, TokenCounter
    from common import SearchTool, load_split
    from run_port import LOCAL_TOK, LoggedLLM
    from signature import check_signature, sha

    items, pools = load_split(f"{ROOT}/dev3")
    tok_path = LOCAL_TOK if os.path.isdir(LOCAL_TOK) else "Qwen/Qwen2.5-7B-Instruct"
    counter = TokenCounter(tok_path)
    # BM25 is built per pool, so indexing only the pair's pools gives the same search results as indexing all of them
    need = {i["pool_id"] for i in items_needed}
    tool = SearchTool({k: v for k, v in pools.items() if k in need})
    base = (OllamaBackend(model or "qwen2.5:7b-instruct-q4_K_M", num_ctx=num_ctx) if backend == "ollama"
            else OpenAIBackend(model or "/root/vtool/models/Qwen2.5-7B-Instruct-AWQ", base_url or "http://localhost:8000/v1"))
    llm = Watch(LoggedLLM(base, counter))
    if cond == "D":
        from m_graph import build
        graph = build(llm, tool, counter, qent=True, early=True, reader="kept")
    else:
        from p1_graph import build
        graph = build(llm, tool, counter, "strict", fix=True)
    check_signature(cond, graph.signature)
    sig_id = sha(json.dumps(graph.signature, sort_keys=True))
    return graph, llm, tool, sig_id


class Watch:
    """Pass-through wrapper: keeps the last raw model output so the extractor's quote can be shown (display only)."""

    def __init__(self, inner):
        self.inner, self.last = inner, ""

    def chat(self, messages, max_tokens, stop=None):
        out = self.inner.chat(messages, max_tokens, stop)
        self.last = out[0]
        return out

    def complete(self, prompt, max_tokens, stop=None):
        out = self.inner.complete(prompt, max_tokens, stop)
        self.last = out[0]
        return out


def stream(graph, item):
    """Same input and config as m_graph.run_item / p1_graph.run_item; yields (node, update), then ('__end__', final state)."""
    final = None
    for mode, chunk in graph.stream({"item": item, "calls": 0, "ptok": 0, "gtok": 0, "ctx_need_max": 0},
                                    {"recursion_limit": 60}, stream_mode=["updates", "values"]):
        if mode == "updates":
            for node, upd in chunk.items():
                yield node, upd or {}
        else:
            final = chunk
    yield "__end__", final


def record(out, item, cond):
    r = {"id": item["id"], "answerable": item["answerable"], "pred": out["pred"], "retrieved": out["retrieved"],
         "calls": out["calls"], "ptok": out["ptok"], "gtok": out["gtok"], "ctx_need_max": out["ctx_need_max"],
         "trace": out["trace"]}
    if cond == "P1FIX":
        r["fix"] = out.get("fix", [])
    return r


# ---- per-condition narration ------------------------------------------------------------------------------
def show_D(graph, llm, tool, item):
    from common import extract_json
    titles = {}
    out = None
    plan = []
    for node, u in stream(graph, item):
        if node == "plan":
            plan = u["steps"]
            say(f"계획 ({len(plan)}단계)", B)
            for k, st in enumerate(plan, 1):
                dep = f"   (← {', '.join('#' + str(d) for d in st['depends_on'])} 의 답을 씀)" if st["depends_on"] else ""
                say(f"  {k}) {st['q']}{dep}")
        elif node == "search_step":
            rec = u["trace"]["steps"][-1]
            for p in u["paras"]:
                titles[p["idx"]] = p
            say(f"{rec['n']}단계 검색어: {rec['q']}", C)
            say("   문단: " + " | ".join(f"[{p['idx']}] {p['title']}" for p in u["paras"]))
            if u["bad"]:
                say(f"   사슬 검사: 앞 단계 답 {u['bad']} 이(가) 새 문단에 안 보임 → 다리 답으로 재검색", Y)
            elif rec["depends_on"]:
                say("   사슬 검사: 통과 (앞 단계 답이 새 문단에 나옴)", G)
        elif node == "research":
            st = u["trace"]["steps"][-1]
            for p in u["paras"]:
                titles[p["idx"]] = p
            say("   재검색 후: " + ("여전히 끊김" if u["bad"] else "통과"), R if u["bad"] else G)
        elif node == "extract":
            st = u["trace"]["steps"][-1]
            if st["answer"] == "NONE":
                say("   추출: NONE (문단에서 답을 찾지 못함)", Y)
            else:
                obj = extract_json(llm.last) or {}
                say(f"   추출: {B}{st['answer']}{RST}   인용 [{st['source']}]{'' if st['format_ok'] else ' (인용 형식 불일치)'}")
                q = obj.get("quote") or (titles[st["source"]]["paragraph_text"] if st["source"] in titles else "")
                if q:
                    say(f"   {DIM}\"{q}\"{RST}", width=WIDTH)
        elif node == "abstain":
            say(f"사슬 검사: {u['trace']['early_abstain_at']}단계에서 끊김 → 기권", R)
        elif node == "reader":
            docs = u["trace"]["reader_docs"]
            say(f"읽기(인용 문단 {docs}만 읽음) → {u['pred']}")
        elif node == "final_check":
            fc = (u.get("trace") or {}).get("final_check")
            if fc:
                if fc["passed"]:
                    say(f"최종 검사: 통과 (답과 다리 답 {fc['bridges']} 이 한 문단에 함께 나옴)", G)
                else:
                    say(f"최종 검사: 실패 (답 '{fc['reader_pred']}' 과 다리 답 {fc['bridges']} 이 함께 나오는 문단 없음)", R)
        elif node == "__end__":
            out = u
    t = out["trace"]
    if t.get("early_abstain_at") is not None:
        reason = f"{t['early_abstain_at']}단계 사슬이 끊김 (앞 단계 답을 이어 주는 문단을 못 찾음)"
    elif t.get("final_check") and not t["final_check"]["passed"]:
        reason = "최종 검사 실패 (답이 앞 단계 답과 이어지지 않음)"
    else:
        reason = "읽기 단계가 답할 수 없다고 판단"
    return out, reason


def show_P1(graph, llm, tool, item):
    import re
    out, n = None, 0
    pools = tool.pools[item["pool_id"]]["paragraphs"]
    for node, u in stream(graph, item):
        if node == "think":
            text = u.get("text", "")
            if "fix" in u:                                 # think() re-generated this turn (P1-fix rule)
                say(f"  (P1-fix: 빈 출력 → 'Thought:' 붙여 한 번 더 생성 → {u['fix'][-1]['result']})", Y)
            if not text.strip():
                say("Thought: (빈 출력)", Y)
                continue
            fa = re.search(r"Final Answer:\s*(.*)", text, re.S)
            act = re.search(r"Action:\s*search\[(.*?)\]", text, re.S)
            th = re.split(r"\n?(Action:|Final Answer:)", text)[0].replace("Thought:", "").strip()
            if th:
                say(f"Thought: {th}", DIM)
            if act and not (fa and fa.start() < act.start()):
                n += 1
                say(f"Action {n}: search[{act.group(1).strip()}]", C)
            elif fa:
                say(f"Final Answer: {fa.group(1).strip().splitlines()[0] if fa.group(1).strip() else ''}", B)
        elif node == "search":
            top = u["trace"][-1]["top"]
            say("  Observation: " + " | ".join(f"[{i}] {pools[i]['title']}" for i in top))
        elif node == "__end__":
            out = u
    if len(out["trace"]) == 6:
        say("(검색 6회 한도 → 답을 내도록 강제)", Y)
    return out, "모델이 문서에 답이 없다고 판단 (Final Answer: unanswerable)"


def run_pair(args):
    from scoring_v2 import is_abstain, score_item
    from signature import check_item

    items = [i for i in map(json.loads, open(f"{ROOT}/dev3/items.jsonl", encoding="utf-8")) if i["id"] == args.pair]
    assert len(items) == 2, f"pair {args.pair}: {len(items)} items in dev3"
    items.sort(key=lambda i: not i["answerable"])          # answerable twin first
    graph, llm, tool, sig_id = build_condition(args.cond, args.backend, args.model, args.base_url, args.num_ctx, items)
    exp = json.load(open(f"{ROOT}/demo/expected_signatures.json", encoding="utf-8")).get(args.cond)
    name = {"D": "D (계획·단계별 검색·사슬 검사·기권)", "P1FIX": "P1-fix (텍스트 ReAct, strict 규칙)"}[args.cond]
    say("=" * WIDTH, DIM)
    say(f"조건 {name}", B)
    say(f"서명 id {sig_id}  " + (f"= 평가 실행의 서명 {exp} (같은 조건)" if sig_id == exp else f"≠ 평가 서명 {exp}  !!"),
        G if sig_id == exp else R)
    say(f"모델 {args.backend}:{llm.inner.llm.model} · 쌍 {args.pair}", DIM)
    total = []
    for k, it in enumerate(items, 1):
        say("-" * WIDTH, DIM)
        kind = "답 가능판 (근거 문단 있음)" if it["answerable"] else "답 불가판 (근거 문단을 뺀 문단 묶음)"
        say(f"[{k}/2] {kind}", B)
        say(f"질문: {it['question']}")
        say(f"정답: {it['answer'] if it['answerable'] else 'unanswerable (기권해야 정답)'}")
        n0, t0 = len(llm.inner.log), time.time()
        out, reason = (show_D if args.cond == "D" else show_P1)(graph, llm, tool, it)
        dt = time.time() - t0
        r = record(out, it, args.cond)
        check_item(args.cond, r)                           # same per-item assertion as the evaluation runs
        ok = score_item(r["pred"], it)["em"] == 1
        if is_abstain(r["pred"]):
            say(f"최종: 기권 (unanswerable) — {reason}", B)
        else:
            say(f"최종 답: {r['pred']}", B)
        assert r["calls"] == len(llm.inner.log) - n0       # the graph's own count = calls the backend actually got
        say(f"{'정답' if ok else '오답'} · 모델 호출 {r['calls']}회 · {dt:.1f}초", G if ok else R)
        total.append((ok, r["calls"], dt, r["pred"]))
    say("=" * WIDTH, DIM)
    say(f"쌍 결과: {'두 문항 모두 정답' if all(t[0] for t in total) else '틀린 문항 있음'} · "
        f"호출 {sum(t[1] for t in total)}회 · {sum(t[2] for t in total):.1f}초", B)
    if args.json:
        with open(args.json, "a", encoding="utf-8") as f:
            f.write(json.dumps({"pair": args.pair, "cond": args.cond, "sig": sig_id,
                                "preds": [t[3] for t in total], "ok": [t[0] for t in total],
                                "calls": [t[1] for t in total], "secs": [round(t[2], 2) for t in total]},
                               ensure_ascii=False) + "\n")


def warmup(args):
    from backend import OllamaBackend
    t0 = time.time()
    text, _, _ = OllamaBackend(args.model, num_ctx=args.num_ctx).chat([{"role": "user", "content": "Say OK."}], 4)
    print(f"warm-up: model {args.model} answered {text.strip()!r} in {time.time() - t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair")
    ap.add_argument("--cond", choices=["P1FIX", "D"])
    ap.add_argument("--backend", default="ollama", choices=["ollama", "openai"])
    ap.add_argument("--model", default="qwen2.5-7b-pinned")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--num_ctx", type=int, default=8192)
    ap.add_argument("--json", default=None, help="append a one-line result record here (repeat checks)")
    ap.add_argument("--warmup", action="store_true")
    a = ap.parse_args()
    if a.warmup:
        return warmup(a)
    if not (a.pair and a.cond):
        ap.error("--pair and --cond are required")
    run_pair(a)


if __name__ == "__main__":
    main()
