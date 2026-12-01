"""Component test on dev2 (existing frozen-M traces): re-run ONLY the final reader with more evidence.

Search, plan, extraction and the early rule are taken from the frozen-M run unchanged; only the last call
differs. Items the rule already abstained on stay "unanswerable".
  kept       frozen M (reader sees one source paragraph per step)                         -- no new calls
  all        reader sees every paragraph retrieved during the run (step order, deduped, max 16)
  all_chain  as `all`, plus the step chain (sub-question -> extracted answer) as hints, and the answer must be
             a short span copied from one paragraph (JSON {para_idx, quote, answer}, checked in code)
Then each policy is also scored with the FINAL CHAIN CHECK (+fc): abstain unless some retrieved paragraph
mentions both the final answer and every bridge the last step depended on.
"""

import json
import re
import sys
from math import comb

from common import SearchTool, extract_json, make_llm, normalize, run_batched
sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, score_item, score_run  # noqa: E402

MAXDOCS = 16
READER = "Answer the question using the given documents. Answer with only the short final answer (a few words)."
READER_CHAIN = (
    "Answer the question using the given documents. Intermediate findings from earlier search steps are given as hints; "
    "they may contain mistakes, so check them against the documents.\n"
    "Answer with a short span copied exactly from one document.\n"
    "Return only JSON: {\"para_idx\": <id>, \"quote\": \"<sentence containing the answer>\", \"answer\": \"<short span>\"}"
)


def mentions(text, ent):
    t, e = normalize(text), normalize(ent)
    if len(e) >= 2 and e in t:
        return True
    return any(len(p) >= 3 and p in t for p in (normalize(x) for x in re.split(r"[,;()]", ent)))


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def agent_reader(item, docs, chain, mode):
    if mode == "all":
        out = yield ([{"role": "system", "content": READER},
                      {"role": "user", "content": f"Documents:\n{SearchTool.render(docs)}\n\nQuestion: {item['question']}"}], 32, None)
        return {"pred": out.strip().split("\n")[0]}
    hints = "\n".join(f"- {q} -> {a}" for q, a in chain) or "- (none)"
    out = yield ([{"role": "system", "content": READER_CHAIN},
                  {"role": "user", "content": f"Documents:\n{SearchTool.render(docs)}\n\nIntermediate findings:\n{hints}\n\nQuestion: {item['question']}"}], 200, None)
    obj = extract_json(out) or {}
    ans = str(obj.get("answer", "")).strip()
    return {"pred": ans or out.strip().split("\n")[0]}


def final_check(pred, trace, retrieved_paras):
    steps = trace.get("steps", [])
    deps = steps[-1].get("depends_on", []) if steps else []
    bridges = [steps[j - 1].get("answer") for j in deps if 0 < j <= len(steps)]
    bridges = [b for b in bridges if b and b != "NONE"]
    if is_abstain(pred) or not bridges:
        return pred
    ok = any(mentions(p["title"] + " " + p["paragraph_text"], pred) and all(mentions(p["title"] + " " + p["paragraph_text"], b) for b in bridges)
             for p in retrieved_paras)
    return pred if ok else "unanswerable"


llm, tok, factory = make_llm()
summary = {}
for o in ("o0", "o1", "o2"):
    items = [json.loads(l) for l in open(f"/root/vtool/dev2/{o}/items.jsonl", encoding="utf-8")]
    by = {(i["id"], i["answerable"]): i for i in items}
    pools = {p["pool_id"]: {q["idx"]: q for q in p["paragraphs"]} for p in map(json.loads, open(f"/root/vtool/dev2/{o}/pools.jsonl", encoding="utf-8"))}
    traces = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"/root/vtool/agent/runs/dev2_{o}/m3_research_trace.jsonl", encoding="utf-8"))}
    docs_of, chain_of = {}, {}
    for k, r in traces.items():
        t, P = r["trace"] or {}, pools[by[k]["pool_id"]]
        order = [i for st in t.get("steps", []) for i in st.get("top", [])] + sorted(r["retrieved"])
        seen, docs = set(), []
        for i in order:
            if i not in seen and i in P:
                seen.add(i)
                docs.append(P[i])
        docs_of[k] = docs[:MAXDOCS]
        chain_of[k] = [(st["q"], st["answer"]) for st in t.get("steps", []) if st.get("answer") and st["answer"] != "NONE"]
    preds = {"kept": {k: r["pred"] for k, r in traces.items()}}
    for mode in ("all", "all_chain"):
        todo = {k: agent_reader(by[k], docs_of[k], chain_of[k], mode) for k, r in traces.items() if "early_abstain_at" not in (r["trace"] or {})}
        out = run_batched(llm, tok, todo, factory)
        preds[mode] = {k: (out[k][0]["pred"] if k in out else "unanswerable") for k in traces}
    for mode in list(preds):
        preds[mode + "+fc"] = {k: final_check(p, traces[k]["trace"] or {}, [pools[by[k]["pool_id"]][i] for i in traces[k]["retrieved"] if i in pools[by[k]["pool_id"]]])
                               for k, p in preds[mode].items()}
    for mode, pr in preds.items():
        recs = [{**traces[k], "pred": pr[k]} for k in traces]
        m = score_run(items, recs)
        base = preds["kept"]
        ans_keys = [k for k in traces if k[1]]
        only_new = sum(score_item(pr[k], by[k])["em"] > score_item(base[k], by[k])["em"] for k in traces)
        only_old = sum(score_item(base[k], by[k])["em"] > score_item(pr[k], by[k])["em"] for k in traces)
        summary.setdefault(mode, []).append((m["EM_answerable"] * 50, m["abstain_acc_unanswerable"] * 50, m["EM"] * 100, only_new, only_old))
        print(f"{o} {mode:13s} answerable {m['EM_answerable'] * 50:4.0f}/50  unanswerable {m['abstain_acc_unanswerable'] * 50:4.0f}/50  "
              f"all {m['EM'] * 100:4.0f}/100  F1_ans {m['F1_answerable']:.3f}  vs kept: +{only_new} -{only_old} p={p_exact(only_new, only_old):.3f}", flush=True)

print("\nmean over orders (answerable / unanswerable / all):")
for mode, rows in summary.items():
    print(f"  {mode:13s} " + " / ".join(f"{sum(x[i] for x in rows) / len(rows):.1f}" for i in range(3)))
