"""Which P1 empty predictions scored EM=1 on an answerable item (gold normalizing to an empty string?)."""
import json
import sys

sys.path.insert(0, "/root/vtool/eval")
from scoring import normalize, score_item  # noqa: E402

items = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/dev3/items.jsonl", encoding="utf-8"))}
for r in map(json.loads, open("/root/vtool/agent/runs/dev3/p1_text_strict.jsonl", encoding="utf-8")):
    k = (r["id"], r["answerable"])
    if r["pred"].strip() == "" and r["answerable"] and score_item(r["pred"], items[k])["em"] == 1:
        it = items[k]
        print(k, "gold", repr(it["answer"]), "aliases", it.get("answer_aliases"),
              "normalized", [normalize(g) for g in [it["answer"]] + list(it.get("answer_aliases") or [])])
