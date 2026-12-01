"""Does the previous hop's bridge entity vanish from an unanswerable item's documents?

Uses MuSiQue-Full TRAIN (no overlap with the dev split we evaluate on).
For each answerable/unanswerable pair and each hop k>=2, the bridge is the gold answer of the hop that
hop k depends on ("#j" in its sub-question). We check, within the item's own 20 paragraphs:
  any   : the bridge string appears in at least one paragraph
  n     : how many paragraphs mention it
Comparing answerable vs unanswerable versions tells whether "bridge absent => unanswerable" is a usable rule.
"""

import collections
import json
import os
import re

from huggingface_hub import hf_hub_download

path = hf_hub_download("bdsaglam/musique", "musique_full_v1.0_train.jsonl", repo_type="dataset",
                       local_dir=os.path.expanduser("~/vtool/ext/musique"))
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
by_q = collections.defaultdict(dict)
for r in rows:
    by_q[r["question"]][r["answerable"]] = r
pairs = [v for v in by_q.values() if len(v) == 2]
print("train rows", len(rows), "pairs", len(pairs))


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


stats = {True: collections.Counter(), False: collections.Counter()}
item_level = {True: collections.Counter(), False: collections.Counter()}
for p in pairs:
    dec = p[True]["question_decomposition"]
    answers = [d["answer"] for d in dec]
    for flag in (True, False):
        texts = [norm(x["title"] + " " + x["paragraph_text"]) for x in p[flag]["paragraphs"]]
        missing_any = False
        for d in dec:
            for j in map(int, re.findall(r"#(\d+)", d["question"])):
                if j > len(answers):
                    continue
                b = norm(answers[j - 1])
                if len(b) < 3:
                    continue
                n = sum(b in t for t in texts)
                stats[flag]["hops"] += 1
                stats[flag]["absent"] += n == 0
                stats[flag]["in_1"] += n == 1
                missing_any |= n == 0
        item_level[flag]["items"] += 1
        item_level[flag]["some_bridge_absent"] += missing_any

for flag, name in [(True, "answerable"), (False, "unanswerable")]:
    s, it = stats[flag], item_level[flag]
    print(f"{name:12s} hops {s['hops']:6d} | bridge absent from all 20 paragraphs {100 * s['absent'] / s['hops']:5.1f}% "
          f"| in exactly one {100 * s['in_1'] / s['hops']:5.1f}% || items with some bridge absent {100 * it['some_bridge_absent'] / it['items']:5.1f}%")
tp = item_level[False]["some_bridge_absent"]
fp = item_level[True]["some_bridge_absent"]
print(f"rule 'some bridge absent => unanswerable' (oracle bridges): catches {tp}/{item_level[False]['items']} unanswerable, "
      f"wrongly flags {fp}/{item_level[True]['items']} answerable")

# Refined rule: the bridge must show up in a paragraph OTHER than the one it was found in.
# (count <= 1 means only its source paragraph mentions it, or none does)
ref = {True: collections.Counter(), False: collections.Counter()}
for p in pairs:
    dec = p[True]["question_decomposition"]
    answers = [d["answer"] for d in dec]
    for flag in (True, False):
        texts = [norm(x["title"] + " " + x["paragraph_text"]) for x in p[flag]["paragraphs"]]
        hit = False
        for d in dec:
            for j in map(int, re.findall(r"#(\d+)", d["question"])):
                if j > len(answers) or len(norm(answers[j - 1])) < 3:
                    continue
                hit |= sum(norm(answers[j - 1]) in t for t in texts) <= 1
        ref[flag]["items"] += 1
        ref[flag]["flag"] += hit
print(f"refined rule 'some bridge in <=1 paragraph => unanswerable': catches {ref[False]['flag']}/{ref[False]['items']} "
      f"({100 * ref[False]['flag'] / ref[False]['items']:.1f}%) unanswerable, wrongly flags {ref[True]['flag']}/{ref[True]['items']} "
      f"({100 * ref[True]['flag'] / ref[True]['items']:.1f}%) answerable")
