"""MuSiQue paper S8: an unanswerable item is made by choosing one sub-question and ensuring its ANSWER
string appears in none of the context paragraphs. Check this on dev, and how often the same strings appear
in answerable versions (i.e. how much of the bridge rule is the dataset's construction artifact)."""
import json
import re
from collections import Counter, defaultdict


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


by_id = defaultdict(dict)
for l in open("/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl", encoding="utf-8"):
    r = json.loads(l)
    by_id[r["id"]][r["answerable"]] = r

c = Counter()
for i, v in by_id.items():
    A, U = v[True], v[False]
    dec = U["question_decomposition"]
    miss = [h for h, d in enumerate(dec) if d["paragraph_support_idx"] is None]
    if not miss:
        c["no_missing_marked"] += 1
        continue
    h = miss[0]
    ans = norm(dec[h]["answer"])
    pos = "last" if h == len(dec) - 1 else ("first" if h == 0 else "middle")
    tU = [norm(p["title"] + " " + p["paragraph_text"]) for p in U["paragraphs"]]
    tA = [norm(p["title"] + " " + p["paragraph_text"]) for p in A["paragraphs"]]
    c[f"{pos}_n"] += 1
    c[f"{pos}_absent_in_unans"] += not any(ans in t for t in tU)
    c[f"{pos}_present_in_ans"] += any(ans in t for t in tA)
for pos in ("first", "middle", "last"):
    n = c[f"{pos}_n"]
    print(f"{pos:6s} n={n:4d} | removed hop's answer absent from all unanswerable paragraphs: "
          f"{100 * c[f'{pos}_absent_in_unans'] / n:5.1f}% | present in answerable twin: {100 * c[f'{pos}_present_in_ans'] / n:5.1f}%")
print("unanswerable items with no hop marked missing:", c["no_missing_marked"])
