"""Sanity checks for the frozen sets and the scorer (no LLM)."""
import json
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "/root/vtool/eval")
from scoring import load_jsonl, score_item, score_run  # noqa: E402

DEV = "/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl"
raw = {(r["id"], r["answerable"]): r for r in map(json.loads, open(DEV, encoding="utf-8"))}

for name in ("eval_set", "design_set"):
    items = load_jsonl(f"/root/vtool/eval/{name}/items.jsonl")
    pools = {p["pool_id"]: p for p in load_jsonl(f"/root/vtool/eval/{name}/pools.jsonl")}
    keys = Counter((x["id"], x["answerable"]) for x in items)
    assert all(v == 1 for v in keys.values())
    ids = Counter(x["id"] for x in items)
    assert all(v == 2 for v in ids.values()), "every id must appear as a twin pair"
    tw = defaultdict(dict)
    for x in items:
        tw[x["id"]][x["answerable"]] = x["pool_id"]
        p = pools[x["pool_id"]]
        assert p["answerable"] == x["answerable"] and x["id"] in p["members"]
        r = raw[(x["id"], x["answerable"])]
        assert len(x["supporting_idx"]) == sum(q["is_supporting"] for q in r["paragraphs"])
        for i in x["supporting_idx"]:
            q = p["paragraphs"][i]
            assert any(q["title"] == s["title"] and q["paragraph_text"] == s["paragraph_text"]
                       for s in r["paragraphs"] if s["is_supporting"])
        own = {(s["title"], s["paragraph_text"]) for s in r["paragraphs"]}
        assert own <= {(q["title"], q["paragraph_text"]) for q in p["paragraphs"]}
    assert all(v[True] != v[False] for v in tw.values())
    print(name, "items", len(items), "pairs", len(ids), "pools", len(pools),
          "hops", dict(Counter(x["hop"] for x in items if x["answerable"])),
          "types", dict(Counter(x["type"] for x in items if x["answerable"])))

# overlap between design and eval
e = {x["id"] for x in load_jsonl("/root/vtool/eval/eval_set/items.jsonl")}
d = {x["id"] for x in load_jsonl("/root/vtool/eval/design_set/items.jsonl")}
eq = {x["question"] for x in load_jsonl("/root/vtool/eval/eval_set/items.jsonl")}
dq = {x["question"] for x in load_jsonl("/root/vtool/eval/design_set/items.jsonl")}
print("design/eval id overlap", len(e & d), "question overlap", len(eq & dq))

# scorer on synthetic runs
items = load_jsonl("/root/vtool/eval/eval_set/items.jsonl")
m = score_run(items, [{"id": x["id"], "answerable": x["answerable"], "pred": "Unanswerable."} for x in items])
print("all-abstain:", {k: round(v, 3) for k, v in m.items() if k in ("EM", "false_abstain_rate", "pair_joint_acc", "abstain_acc_unanswerable")})
m = score_run(items, [{"id": x["id"], "answerable": x["answerable"], "retrieved": x["supporting_idx"],
                       "pred": x["answer"] if x["answerable"] else "unanswerable"} for x in items])
print("oracle:", {k: round(v, 3) for k, v in m.items() if k in ("EM", "F1", "pair_joint_acc", "evidence_all_hit")})

# scorer agrees with the pilot's score() on the pilot P1 results
pilot = load_jsonl("/root/vtool/react/results/pool5_text_strict.jsonl")
dis = sum(bool(score_item(r["final"], raw[(r["id"], r["answerable"])])["em"]) != bool(r["correct"]) for r in pilot)
print("pilot pool5_text_strict: records", len(pilot), "EM", sum(r["correct"] for r in pilot), "disagreements with scoring.py", dis)
