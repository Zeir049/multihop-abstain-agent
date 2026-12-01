"""Were the inputs the same? (review 2026-11-29, before the eval set). Report only; changes nothing.
A. Logs: align each run's per-call log to its items (sequential runs, calls written in item order) and compare the input
   token counts of the calls up to the first divergence, for the items whose pred differs.
B. Plan input: rebuild the first-call input with the frozen code and count it; it must equal every run's logged count.
C. Replay (with --replay): the first call (plan) of the plan-diverging items, frozen code, 5 times each; does the output
   move, and do the existing and the confirmation plans both appear?
D. Agreement of the three D runs."""
import json
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/port")
sys.path.insert(0, "/root/vtool/agent")
from m_proto import PLAN_SYS, parse_plan  # noqa: E402  (same import m_graph.plan uses)

R = "/root/vtool/port/runs/dev3full_local_"
RUNS = {"D": "D", "rep": "D_rep", "confirm": "Dconfirm"}
items = [json.loads(l) for l in open("/root/vtool/dev3/items.jsonl", encoding="utf-8")]
by = {(i["id"], i["answerable"]): i for i in items}


def load(t):
    rs = [json.loads(l) for l in open(f"{R}{t}.jsonl", encoding="utf-8")]
    tr = {(r["id"], r["answerable"]): r for r in map(json.loads, open(f"{R}{t}_trace.jsonl", encoding="utf-8"))}
    calls = [json.loads(l) for l in open(f"{R}{t}_calls.jsonl", encoding="utf-8")]
    per, ok = {}, sum(r["calls"] for r in rs) == len(calls)
    if not ok:  # an interrupted session never wrote its calls: align from the end (the last session's items)
        tail, n = [], 0
        for r in reversed(rs):
            if n + r["calls"] > len(calls):
                break
            tail.append(r); n += r["calls"]
        rs_al, start = list(reversed(tail)), len(calls) - n
    else:
        rs_al, start = rs, 0
    i = start
    for r in rs_al:
        per[(r["id"], r["answerable"])] = calls[i:i + r["calls"]]; i += r["calls"]
    return {(r["id"], r["answerable"]): r for r in rs}, tr, per, (ok, len(per), len(calls), sum(r["calls"] for r in rs))


runs = {k: load(v) for k, v in RUNS.items()}
for k, (_, _, _, al) in runs.items():
    print(f"{k:8s} call log aligned: complete={al[0]} items aligned {al[1]}/600, call lines {al[2]}, calls in run file {al[3]}")

print("\n== D. agreement of the three D runs (same pred /600)")
for a, b in (("D", "rep"), ("D", "confirm"), ("rep", "confirm")):
    pa, pb = runs[a][0], runs[b][0]
    print(f"{a} vs {b}: {sum(pa[k]['pred'] == pb[k]['pred'] for k in by)}/600")

print("\n== B. plan input rebuilt with the frozen code vs logged first-call counts")
from backend import TokenCounter  # noqa: E402
tc = TokenCounter()
plan_msgs = lambda it: [{"role": "system", "content": PLAN_SYS}, {"role": "user", "content": "Question: " + it["question"]}]  # noqa: E731
rebuilt = {k: tc.chat(plan_msgs(it)) for k, it in by.items()}
for k, (_, _, per, _) in runs.items():
    keys = [x for x in per if per[x]]
    print(f"{k:8s} first-call count == rebuilt plan input: {sum(per[x][0]['counted'] == rebuilt[x] for x in keys)}/{len(keys)}"
          f" | first call max_tokens 300: {sum(per[x][0]['max_tokens'] == 300 for x in keys)}/{len(keys)}")

print("\n== A. items whose pred differs: input counts up to the first divergence")
old, otr, oper, _ = runs["D"]
new, ntr, nper, _ = runs["confirm"]
diff = [k for k in by if old[k]["pred"] != new[k]["pred"]]
plan_div = []
res = Counter()
for k in diff:
    a, b = (otr[k].get("trace") or {}), (ntr[k].get("trace") or {})
    where = "plan" if a.get("plan") != b.get("plan") else "later"
    if where == "plan":
        plan_div.append(k)
    ca, cb = oper.get(k), nper.get(k)
    if not ca or not cb:
        res[f"{where}: not in an aligned call log"] += 1; continue
    # first call whose output length differs = first divergent output; inputs up to and including it must match
    j = next((i for i, (x, y) in enumerate(zip(ca, cb)) if x["gen"] != y["gen"] or x["counted"] != y["counted"]), min(len(ca), len(cb)))
    same_in = all(x["counted"] == y["counted"] for x, y in zip(ca[:j + 1], cb[:j + 1]))
    res[f"{where}: inputs equal up to the divergent call (call {j})" if same_in else f"{where}: INPUT COUNT DIFFERS at call {j}"] += 1
    if not same_in:
        print("  input differs:", k, [(x["counted"], y["counted"]) for x, y in zip(ca[:j + 1], cb[:j + 1])])
for r, n in sorted(res.items()):
    print(f"  {r}: {n}")
print(f"  plan-diverging items {len(plan_div)}; their plan input (rebuilt) is the same string for both runs by construction")

if "--replay" in sys.argv:
    from backend import OllamaBackend  # noqa: E402
    llm = OllamaBackend(model="qwen2.5-7b-pinned")
    print("\n== C. replay of the plan call, frozen code, 5 times each")
    out = []
    tally = Counter()
    for k in plan_div:
        it = by[k]
        plans = [parse_plan(llm.chat(plan_msgs(it), 300)[0], it["question"]) for _ in range(5)]
        po, pn = (otr[k]["trace"] or {}).get("plan"), (ntr[k]["trace"] or {}).get("plan")
        distinct = len({json.dumps(p) for p in plans})
        has_o, has_n = sum(p == po for p in plans), sum(p == pn for p in plans)
        tally["output moved within 5 replays"] += distinct > 1
        tally["existing plan reproduced"] += has_o > 0
        tally["confirmation plan reproduced"] += has_n > 0
        tally["both reproduced"] += has_o > 0 and has_n > 0
        tally["neither reproduced"] += has_o == 0 and has_n == 0
        out.append({"id": k[0], "answerable": k[1], "distinct": distinct, "existing": has_o, "confirmation": has_n})
        print(f"  {k[0]} {k[1]}: distinct {distinct}/5, existing plan x{has_o}, confirmation plan x{has_n}")
    print("  summary over", len(plan_div), "items:", dict(tally))
    json.dump(out, open("/root/vtool/port/runs/input_check_replay.json", "w"), indent=1)
