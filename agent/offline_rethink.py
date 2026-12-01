"""Offline structural checks on frozen-M dev2 traces (no model calls).

(1) compression loss: answerable items whose supporting paragraphs were ALL retrieved somewhere in the run but
    NOT all given to the final reader (the reader only sees the one source paragraph picked per step)
(2) final-answer chain check (last-hop blind spot): for items M answered, does some retrieved paragraph contain
    BOTH the predicted answer and the bridge the last step depended on? Fire = no such paragraph.
    Reported on answerable-correct (should not fire), answerable-wrong, and unanswerable-answered (should fire).
(3) degenerate steps: step answers already contained in the question text; rule abstentions involving them.
"""

import json
import re
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, normalize, score_item  # noqa: E402


def mentions(text, ent):
    t, e = normalize(text), normalize(ent)
    if len(e) >= 2 and e in t:
        return True
    return any(len(p) >= 3 and p in t for p in (normalize(x) for x in re.split(r"[,;()]", ent)))


for o in ("o0", "o1", "o2"):
    items = {(i["id"], i["answerable"]): i for i in map(json.loads, open(f"/root/vtool/dev2/{o}/items.jsonl", encoding="utf-8"))}
    pools = {p["pool_id"]: {q["idx"]: q for q in p["paragraphs"]} for p in map(json.loads, open(f"/root/vtool/dev2/{o}/pools.jsonl", encoding="utf-8"))}
    c1 = Counter()
    c2 = Counter()
    c3 = Counter()
    for r in map(json.loads, open(f"/root/vtool/agent/runs/dev2_{o}/m3_research_trace.jsonl", encoding="utf-8")):
        it = items[(r["id"], r["answerable"])]
        t = r["trace"] or {}
        paras = pools[it["pool_id"]]
        s = score_item(r["pred"], it)
        sup = set(it["supporting_idx"])
        # (1)
        if it["answerable"]:
            allr = sup <= set(r["retrieved"])
            allk = sup <= set(t.get("reader_docs") or [])
            if "early_abstain_at" not in t:
                c1["answered"] += 1
                c1["all_retrieved"] += allr
                c1["all_to_reader"] += allk
                c1["retrieved_not_reader"] += allr and not allk
                c1["retrieved_not_reader_and_wrong"] += allr and not allk and s["em"] < 1
        # (2)
        if "early_abstain_at" not in t and not is_abstain(r["pred"]):
            steps = t.get("steps", [])
            deps = steps[-1].get("depends_on", []) if steps else []
            bridges = [steps[j - 1].get("answer") for j in deps if 0 < j <= len(steps)]
            bridges = [b for b in bridges if b and b != "NONE"]
            if bridges:
                ok = any(mentions(p["title"] + " " + p["paragraph_text"], r["pred"]) and
                         all(mentions(p["title"] + " " + p["paragraph_text"], b) for b in bridges)
                         for i, p in paras.items() if i in set(r["retrieved"]))
                grp = ("ans_correct" if s["em"] == 1 else "ans_wrong") if it["answerable"] else "unans_answered"
                c2[grp] += 1
                c2[grp + "_fire"] += not ok
        # (3)
        q = normalize(it["question"])
        deg = [st for st in t.get("steps", []) if st.get("answer") and st["answer"] != "NONE" and normalize(st["answer"]) in q]
        c3["items_with_degenerate_step"] += bool(deg)
        if "early_abstain_at" in t:
            st = t["steps"][t["early_abstain_at"] - 1]
            if any(normalize(t["steps"][j - 1].get("answer") or "") in q for j in st["depends_on"] if t["steps"][j - 1].get("answer") not in (None, "NONE")):
                c3[f"rule_abstain_on_question_entity_{'ans' if it['answerable'] else 'unans'}"] += 1
    print(f"\n{o} (1) answerable answered by M: {c1['answered']}; all support retrieved {c1['all_retrieved']}, all given to reader {c1['all_to_reader']}, "
          f"retrieved-but-not-given {c1['retrieved_not_reader']} (wrong among them {c1['retrieved_not_reader_and_wrong']})")
    print(f"{o} (2) final chain check fires: answerable-correct {c2['ans_correct_fire']}/{c2['ans_correct']}, "
          f"answerable-wrong {c2['ans_wrong_fire']}/{c2['ans_wrong']}, unanswerable-answered {c2['unans_answered_fire']}/{c2['unans_answered']}")
    print(f"{o} (3) {dict(c3)}")
