"""List items where a port run differs from a frozen run (pred or call count), with the first diverging step."""
import json
import sys

sys.path.insert(0, "/root/vtool/eval")
sys.path.insert(0, "/root/vtool/port")
from run_port import full_metrics  # noqa: E402
from scoring import load_jsonl  # noqa: E402

def d_node(tp, tf):
    """First D node where two traces part: plan -> step n (query / rule / extracted answer) -> reader -> final_check."""
    if tp.get("plan") != tf.get("plan"):
        return f"plan (port {[s['q'] for s in tp.get('plan') or []]} | frozen {[s['q'] for s in tf.get('plan') or []]})"
    for a, b in zip(tp["steps"], tf["steps"]):
        for key in ("q", "rule_fired", "after_research", "answer"):
            if a.get(key) != b.get(key):
                return f"step {a['n']} {key} (port {a.get(key)!r} | frozen {b.get(key)!r})"
    if len(tp["steps"]) != len(tf["steps"]):
        return "number of steps"
    if tp.get("final_check", {}).get("reader_pred") != tf.get("final_check", {}).get("reader_pred") or \
            tp.get("reader_docs") != tf.get("reader_docs"):
        return "reader"
    return "reader or final_check (same steps and reader docs)"


split, port, frozen = sys.argv[1:4]
items = load_jsonl(f"{split}/items.jsonl")
P = {(r["id"], r["answerable"]): r for r in load_jsonl(port.replace(".jsonl", "_trace.jsonl"))}
F = {(r["id"], r["answerable"]): r for r in load_jsonl(frozen.replace(".jsonl", "_trace.jsonl"))}
items = [i for i in items if (i["id"], i["answerable"]) in P]
for name, R in (("port", P), ("frozen", F)):
    m = full_metrics(items, [R[(i["id"], i["answerable"])] for i in items])
    print(name, {k: m[k] for k in ("correct_total", "correct_answerable", "correct_unanswerable", "false_abstain", "pair_joint")})
for k in P:
    p, f = P[k], F[k]
    if p["pred"] != f["pred"] or p["calls"] != f["calls"]:
        tp, tf = p["trace"], f["trace"]
        if isinstance(tp, list):
            first = next((n for n, (a, b) in enumerate(zip(tp, tf)) if a != b), min(len(tp), len(tf)))
            where = f"search #{first + 1} (queries: port={[s['query'] for s in tp]} frozen={[s['query'] for s in tf]})"
        else:
            where = d_node(tp, tf)
        print(k, "| pred", repr(p["pred"]), "vs", repr(f["pred"]), "| calls", p["calls"], "vs", f["calls"], "|", where)
