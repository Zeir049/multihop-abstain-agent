"""Split dir for the P0 port check: the week-1 pilot's 60 items (react/results/p0.jsonl) with the pilot's own P0
answers as the reference run. P0 uses the question only, so no pools are needed."""
import json
import os

D = "/root/vtool/port/checks/pilot_p0"
os.makedirs(D, exist_ok=True)
recs = [json.loads(l) for l in open("/root/vtool/react/results/p0.jsonl", encoding="utf-8")]
with open(f"{D}/items.jsonl", "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps({"id": r["id"], "answerable": r["answerable"], "question": r["question"], "answer": r["answer"],
                            "answer_aliases": r.get("aliases", []), "hop": int(r["id"][0]), "pool_id": "NONE",
                            "supporting_idx": r.get("supporting", [])}, ensure_ascii=False) + "\n")
open(f"{D}/pools.jsonl", "w").close()
with open(f"{D}/ref_p0.jsonl", "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps({"id": r["id"], "answerable": r["answerable"], "pred": r["final"], "calls": r["calls"]}, ensure_ascii=False) + "\n")
print(len(recs), "items ->", D)
