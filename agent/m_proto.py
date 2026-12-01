"""M prototype: plan -> per-step search + extraction -> bridge rule (+ re-check) -> early abstain -> reader.

Design: /root/vtool/docs/design_decisions.md (2026-11-15 decisions + 2026-11-16 reconciliation).
  ① plan      one LLM call: 1-4 steps, each a natural-language sub-question; later steps refer to earlier
               answers as #k and list them in depends_on (branching structures allowed)
  search      the shared tool (BM25 word, top-4), query = sub-question with #k filled
  extract     one LLM call per step: JSON {para_idx, quote, answer}; code checks para_idx/quote (format),
               one re-extraction if the format check fails; "NONE" is only recorded
  ③ rule      for a step that depends on #j: the bridge b_j must appear in some retrieved paragraph of this
               step other than b_j's own source paragraph; otherwise the chain is broken
  re-check    --recheck none | research | reextract | both
               research : one more tool call with b_j alone as the query, union the results, re-check
               reextract: re-read step j with two tool calls (its sub-question, and sub-question + original
                          question), re-extract b_j, refill and re-search step k, re-check
               both     : research first, then reextract if still broken
               (all re-checks use the same top-4 tool; they only add calls, which are counted)
  early stop  if the chain is still broken: answer "unanswerable" at once (--no-early-abstain keeps going)
  ④ reader    question + the source paragraphs kept in the ledger, no abstain option
               (--reader last = use the last step's answer instead, the "final-hop merge" variant)
Run: python m_proto.py design_set --recheck research [--tag name]
"""

import argparse
import re

from common import SearchTool, extract_json, load_split, make_llm, normalize, run_batched, write_run

PLAN_SYS = (
    "Break the question into the minimal sequence of simple factual sub-questions needed to answer it (1 to 4).\n"
    "Each sub-question must be a natural-language question that a search engine can answer from one paragraph.\n"
    "Refer to the answer of an earlier sub-question k as #k, and list the numbers it uses in depends_on.\n"
    "The last sub-question must give the final answer.\n"
    "Return only JSON: {\"steps\": [{\"q\": \"...\", \"depends_on\": []}, ...]}\n\n"
    "Example question: In which city was the director of the film Night River born?\n"
    "{\"steps\": [{\"q\": \"Who directed the film Night River?\", \"depends_on\": []}, "
    "{\"q\": \"In which city was #1 born?\", \"depends_on\": [1]}]}\n\n"
    "Example question: Who is older, the author of Sea Lanterns or the author of Glass Orchard?\n"
    "{\"steps\": [{\"q\": \"Who wrote Sea Lanterns?\", \"depends_on\": []}, "
    "{\"q\": \"Who wrote Glass Orchard?\", \"depends_on\": []}, "
    "{\"q\": \"Who is older, #1 or #2?\", \"depends_on\": [1, 2]}]}"
)
EXTRACT_SYS = (
    "Answer the question using only the paragraphs. Each paragraph starts with its id in brackets.\n"
    "Return only JSON: {\"para_idx\": <id of the paragraph that contains the answer>, "
    "\"quote\": \"<the sentence from that paragraph that states the answer, copied exactly>\", "
    "\"answer\": \"<short answer, a few words>\"}\n"
    "If no paragraph answers the question, return {\"para_idx\": -1, \"quote\": \"\", \"answer\": \"NONE\"}."
)
EXTRACT_SYS_FORCED = (  # v2: no NONE option -- abstention is decided only by the bridge rule (design decision)
    "Answer the question using only the paragraphs. Each paragraph starts with its id in brackets.\n"
    "Always give your best answer from the paragraphs.\n"
    "Return only JSON: {\"para_idx\": <id of the paragraph that contains the answer>, "
    "\"quote\": \"<the sentence from that paragraph that states the answer, copied exactly>\", "
    "\"answer\": \"<short answer: just the name, date or number>\"}"
)
EXTRACT_SYS_V3 = (  # v3: the main question is shown for context, quote first, answer must be a span of the quote
    "You answer one sub-question of a larger question, using only the paragraphs. Each paragraph starts with its id in brackets.\n"
    "Use the main question only to understand what kind of answer the sub-question needs (for example a river, not a region).\n"
    "First copy, exactly, the sentence that answers the sub-question. Then take the answer as a short span copied from that sentence.\n"
    "Always give your best answer from the paragraphs.\n"
    "Return only JSON: {\"para_idx\": <id>, \"quote\": \"<copied sentence>\", \"answer\": \"<span copied from the quote>\"}"
)
EXTRACT_SYS_V4 = (  # v4: up to two candidate answers for steps whose answer later steps depend on (bridges)
    "You answer one sub-question of a larger question, using only the paragraphs. Each paragraph starts with its id in brackets.\n"
    "Use the main question only to understand what kind of answer the sub-question needs (for example a river, not a region).\n"
    "Give up to two DIFFERENT candidate answers, best first. For each, copy exactly the sentence that answers the "
    "sub-question, and take the answer as a short span copied from that sentence.\n"
    "Return only JSON: {\"candidates\": [{\"para_idx\": <id>, \"quote\": \"<copied sentence>\", \"answer\": \"<span>\"}, ...]}"
)
COARSEN_SYS = (  # coarse: bridge granularity repair, used only when the bridge rule fires
    "An earlier answer in a multi-step search is too long or too specific to be used in the next sub-question.\n"
    "Give the single name that the next sub-question needs in place of #k (for example the country, city, person, "
    "organization or work the main question is about), copied exactly from the paragraph.\n"
    "Return only JSON: {\"answer\": \"<name>\"}"
)
READER_SYS = "Answer the question using the given documents. Answer with only the short final answer (a few words)."
READER_SYS_STRICT = (READER_SYS + " If the documents do not contain enough information to answer, "  # M−③: self-judged abstention
                     "the final answer must be exactly: unanswerable")


def fill(q, answers):
    for k in sorted(answers, reverse=True):
        q = q.replace(f"#{k}", answers[k])
    return q


def mentions(text, entity, by_part=False):
    """Does text mention the entity? v2 (by_part) also accepts any comma/semicolon/parenthesis part of
    the entity with >= 3 characters, e.g. 'Majuro, Marshall Islands' -> 'Majuro'."""
    t = normalize(text)
    e = normalize(entity)
    if len(e) >= 2 and e in t:
        return True
    if by_part:
        return any(len(p) >= 3 and p in t for p in (normalize(x) for x in re.split(r"[,;()]", entity)))
    return False


def union(*lists):
    out, seen = [], set()
    for lst in lists:
        for p in lst:
            if p["idx"] not in seen:
                out.append(p)
                seen.add(p["idx"])
    return out


def parse_plan(text, question):
    obj = extract_json(text) or {}
    steps = []
    for i, s in enumerate(obj.get("steps") or [], start=1):
        if not isinstance(s, dict):
            continue
        q = str(s.get("q", "")).strip()
        dep = {int(d) for d in (s.get("depends_on") or []) if str(d).isdigit() and 1 <= int(d) < i}
        dep |= {int(m) for m in re.findall(r"#(\d+)", q) if 1 <= int(m) < i}
        if q:
            steps.append({"q": q, "depends_on": sorted(dep)})
    return steps[:4] if steps else [{"q": question, "depends_on": []}]


def agent(item, tool, cfg):
    v4 = getattr(cfg, "v4", False)  # v4 = v3 + two bridge candidates, chosen by the bridge rule
    v3 = getattr(cfg, "v3", False) or v4
    v2 = getattr(cfg, "v2", False) or v3  # v3 = v2 + context-aware, quote-first, span-constrained extraction
    pid, trace, retrieved = item["pool_id"], {"steps": [], "v2": v2, "v3": v3}, set()
    plan_text = yield ([{"role": "system", "content": PLAN_SYS}, {"role": "user", "content": "Question: " + item["question"]}], 300, None)
    steps = parse_plan(plan_text, item["question"])
    trace["plan"] = steps
    answers, sources, kept = {}, {}, []

    def extract(sub_q, paras):
        """One extraction call (+1 retry if the format check fails). Returns (answer, source paragraph, format_ok)."""
        ids = {p["idx"]: p for p in paras}
        ans = "NONE"
        for attempt in range(2):
            if v3:
                req = [{"role": "system", "content": EXTRACT_SYS_V3},
                       {"role": "user", "content": f"Paragraphs:\n{tool.render(paras)}\n\nMain question: {item['question']}\nSub-question: {sub_q}"}]
            else:
                req = [{"role": "system", "content": EXTRACT_SYS_FORCED if v2 else EXTRACT_SYS},
                       {"role": "user", "content": f"Paragraphs:\n{tool.render(paras)}\n\nQuestion: {sub_q}"}]
            out = yield (req, 200, None)
            obj = extract_json(out) or {}
            ans = str(obj.get("answer", "")).strip()
            if not ans or ans.upper() == "NONE":
                return "NONE", None, True
            try:
                p = ids.get(int(obj.get("para_idx", -1)))
            except (TypeError, ValueError):
                p = None
            quote = normalize(str(obj.get("quote", "")))
            quote_ok = p is not None and bool(quote) and quote in normalize(p["paragraph_text"])
            if v3:  # the answer must also be a span of the quote
                quote_ok = quote_ok and normalize(ans) in quote
            if quote_ok or (p is not None and attempt == 1):
                return ans, p, quote_ok
        return ans, None, False

    def extract_cands(sub_q, paras):
        """v4: one call returning up to two validated candidates [(answer, paragraph)], best first (+1 retry)."""
        ids = {p["idx"]: p for p in paras}
        for _ in range(2):
            out = yield ([{"role": "system", "content": EXTRACT_SYS_V4},
                          {"role": "user", "content": f"Paragraphs:\n{tool.render(paras)}\n\nMain question: {item['question']}\nSub-question: {sub_q}"}], 300, None)
            obj = extract_json(out) or {}
            good = []
            for c in (obj.get("candidates") or [])[:2]:
                if not isinstance(c, dict):
                    continue
                a, q = str(c.get("answer", "")).strip(), normalize(str(c.get("quote", "")))
                try:
                    p = ids.get(int(c.get("para_idx", -1)))
                except (TypeError, ValueError):
                    p = None
                if a and a.upper() != "NONE" and p is not None and q and q in normalize(p["paragraph_text"]) \
                        and normalize(a) in q and normalize(a) not in {normalize(x) for x, _ in good}:
                    good.append((a, p))
            if good:
                return good
        return [("NONE", None)]

    def broken(deps, paras):
        """Bridge rule: each bridge this step uses must appear in a retrieved paragraph other than its own source."""
        bad = []
        for j in deps:
            b, src = answers.get(j), sources.get(j)
            if not b or b == "NONE":
                bad.append(j)
            elif getattr(cfg, "qent", False) and mentions(item["question"], b):
                continue  # qent: a bridge already named in the question is not new evidence, so the rule does not apply
            elif not any(mentions(p["title"] + " " + p["paragraph_text"], b, by_part=v2) for p in paras if src is None or p["idx"] != src["idx"]):
                bad.append(j)
        return bad

    def query_for(st):
        """Sub-question with #k filled. v2: if the plan dropped the placeholder, append the bridge to the query."""
        q = fill(st["q"], answers)
        if v2:
            q += "".join(" " + answers[d] for d in st["depends_on"]
                         if answers.get(d) not in (None, "NONE") and normalize(answers[d]) not in normalize(q))
        return q

    cands = {}
    for n, st in enumerate(steps, start=1):
        sub_q = query_for(st)
        paras = tool.search(pid, sub_q)
        bad = broken(st["depends_on"], paras) if st["depends_on"] else []
        rule_fired_first = bool(bad)
        switched = None
        if v4 and bad:  # try the other bridge candidates (code-only searches, no LLM calls); keep the first that continues the chain
            alts = [(j, i) for j in st["depends_on"] for i in range(1, len(cands.get(j, [])))][:3]
            for j, i in alts:
                keep = (answers[j], sources[j])
                answers[j], sources[j] = cands[j][i]
                q2 = query_for(st)
                p2 = tool.search(pid, q2)
                if not broken(st["depends_on"], p2):
                    sub_q, paras, bad, switched = q2, p2, [], (j, i)
                    break
                answers[j], sources[j] = keep
            trace.setdefault("candidate_checks", 0)
            trace["candidate_checks"] += len(alts)
        if getattr(cfg, "coarse", False) and bad:
            # coarse: a bridge that fails the rule is often an over-specific span ("27 Green Street in ... London ...").
            # Re-extract once from its own source paragraph as the single name the next sub-question needs
            # (granularity, Yona et al. ACL 2024). Accepted only if copied from that paragraph and shorter; then re-search.
            changed = False
            for j in bad:
                b, src = answers.get(j), sources.get(j)
                if not b or b == "NONE" or src is None:
                    continue
                prev = trace["steps"][j - 1]
                out = yield ([{"role": "system", "content": COARSEN_SYS},
                              {"role": "user", "content": f"Paragraph:\n{tool.render([src])}\n\nMain question: {item['question']}\n"
                                                          f"Earlier sub-question: {prev['q']}\nEarlier answer: {b}\nNext sub-question: {st['q']}"}], 60, None)
                new = str((extract_json(out) or {}).get("answer", "")).strip()
                ok = bool(normalize(new)) and normalize(new) in normalize(src["title"] + " " + src["paragraph_text"]) \
                    and len(normalize(new)) < len(normalize(b))
                prev["coarse"] = {"from": b, "to": new, "accepted": ok}
                if ok:
                    answers[j], prev["answer"], changed = new, new, True
            if changed:
                sub_q = query_for(st)
                paras = tool.search(pid, sub_q)
                bad = broken(st["depends_on"], paras)
        retrieved |= {p["idx"] for p in paras}
        rec = {"n": n, "q": sub_q, "top": [p["idx"] for p in paras], "depends_on": st["depends_on"]}
        rec["rule_fired"] = rule_fired_first
        rec["switched_to_candidate"] = switched
        if switched:
            trace["steps"][switched[0] - 1]["answer"] = answers[switched[0]]
            kept[:] = [k for k in kept if k["idx"] != cands[switched[0]][0][1]["idx"]] if cands[switched[0]][0][1] else kept
            if sources[switched[0]] is not None and sources[switched[0]]["idx"] not in {k["idx"] for k in kept}:
                kept.append(sources[switched[0]])
        if bad and cfg.recheck in ("research", "both"):
            extra = [p for j in bad if answers.get(j) not in (None, "NONE") for p in tool.search(pid, answers[j])]
            paras = union(paras, extra)
            retrieved |= {p["idx"] for p in paras}
            bad = broken(st["depends_on"], paras)
            rec["after_research"] = bool(bad)
        if bad and cfg.recheck in ("reextract", "both"):
            for j in bad:
                prev = trace["steps"][j - 1]
                wide = union(tool.search(pid, prev["q"]), tool.search(pid, prev["q"] + " " + item["question"]))
                retrieved |= {p["idx"] for p in wide}
                a2, p2, _ = yield from extract(prev["q"], wide)
                prev["reextract"] = a2
                if a2 != "NONE" and p2 is not None:
                    answers[j], sources[j] = a2, p2
            sub_q = query_for(st)
            paras = tool.search(pid, sub_q)
            retrieved |= {p["idx"] for p in paras}
            rec["q_after_reextract"] = sub_q
            bad = broken(st["depends_on"], paras)
            rec["after_reextract"] = bool(bad)
        rec["chain_broken"] = bool(bad)
        trace["steps"].append(rec)
        if bad and cfg.early_abstain:
            trace["early_abstain_at"] = n
            return {"pred": "unanswerable", "retrieved": retrieved, "trace": trace}
        is_bridge = any(n in s["depends_on"] for s in steps[n:])
        if v4 and is_bridge:
            cl = yield from extract_cands(sub_q, paras)
            ans, src = cl[0]
            cands[n] = cl
            rec.update({"answer": ans, "source": src["idx"] if src else None, "candidates": [a for a, _ in cl]})
        else:
            ans, src, fmt_ok = yield from extract(sub_q, paras)
            cands[n] = [(ans, src)]
            rec.update({"answer": ans, "source": src["idx"] if src else None, "format_ok": fmt_ok})
        answers[n], sources[n] = ans, src
        if src is not None and src["idx"] not in {p["idx"] for p in kept}:
            kept.append(src)

    if cfg.reader == "last":
        pred = answers[len(steps)]
        return {"pred": pred if pred != "NONE" else "unanswerable", "retrieved": retrieved, "trace": trace}
    docs = kept or tool.search(pid, item["question"])
    out = yield ([{"role": "system", "content": READER_SYS_STRICT if cfg.reader == "strict" else READER_SYS},
                  {"role": "user", "content": f"Documents:\n{tool.render(docs)}\n\nQuestion: {item['question']}"}], 32, None)
    trace["reader_docs"] = [p["idx"] for p in docs]
    pred = out.strip().split("\n")[0]
    if getattr(cfg, "fc", False):
        # final chain check: the final answer must be connected to the evidence chain like every earlier hop --
        # some retrieved paragraph must mention both the answer and every bridge the last step depended on. No LLM call.
        last = steps[-1]["depends_on"] if steps else []
        bridges = [answers[j] for j in last if answers.get(j) not in (None, "NONE")]
        if bridges:
            P = tool.pools[pid]["paragraphs"]
            texts = [P[i]["title"] + " " + P[i]["paragraph_text"] for i in sorted(retrieved)]
            ok = any(mentions(t, pred, by_part=True) and all(mentions(t, b, by_part=True) for b in bridges) for t in texts)
            trace["final_check"] = {"bridges": bridges, "passed": ok, "reader_pred": pred}
            if not ok:
                pred = "unanswerable"
    return {"pred": pred, "retrieved": retrieved, "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", nargs="?", default="design_set")
    ap.add_argument("--recheck", default="none", choices=["none", "research", "reextract", "both"])
    ap.add_argument("--no-early-abstain", dest="early_abstain", action="store_false")
    ap.add_argument("--reader", default="kept", choices=["kept", "last"])
    ap.add_argument("--tag", default="")
    cfg = ap.parse_args()
    items, pools = load_split(cfg.split)
    tool = SearchTool(pools)
    llm, tok, factory = make_llm()
    gens = {(it["id"], it["answerable"]): agent(it, tool, cfg) for it in items}
    out = run_batched(llm, tok, gens, factory)
    name = cfg.tag or f"m_{cfg.recheck}{'' if cfg.early_abstain else '_noearly'}{'' if cfg.reader == 'kept' else '_last'}"
    path = f"/root/vtool/agent/runs/{cfg.split}/{name}.jsonl"
    write_run(path, items, out)
    print("wrote", path)


if __name__ == "__main__":
    main()
