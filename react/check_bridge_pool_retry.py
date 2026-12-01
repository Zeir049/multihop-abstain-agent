"""Does the bridge-entity rule survive 5-item pools, and can it be run with the shared search tool only?

MuSiQue-Full TRAIN (never the dev eval set), gold bridges (upper bound), 5-item pools built like eval
(answerable with answerable, unanswerable with unanswerable). Rule fires for an item if, for some hop k
that uses '#j', the bridge b = gold answer of hop j appears in <= 1 paragraph of the searched scope.
Scopes:
  own20   the item's own 20 paragraphs (original check_bridge.py)
  pool    the whole 100-paragraph pool (code scans the corpus = extra exact-match capability)
  tool    shared tool only: BM25(word, top-4) with query = hop k's sub-question with '#j' filled by b;
          fires if no retrieved paragraph contains b, ignoring hop j's own supporting paragraph
Breakdown for unanswerable items by which hop lost its supporting paragraph (first / middle / last).
"""

import json
import random
import re
import sys
from collections import Counter, defaultdict

from rank_bm25 import BM25Okapi

N_PAIRS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
K = 4


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()


def toks(s):
    return re.findall(r"\w+", s.lower())


by_id = defaultdict(dict)
for l in open("/root/vtool/ext/musique/musique_full_v1.0_train.jsonl", encoding="utf-8"):
    r = json.loads(l)
    by_id[r["id"]][r["answerable"]] = r
ids = sorted(i for i, v in by_id.items() if set(v) == {True, False})
ids = random.Random(0).sample(ids, N_PAIRS)
ids = ids[: len(ids) // 5 * 5]


def missing_hop(i):
    dec = by_id[i][False]["question_decomposition"]
    miss = [h for h, d in enumerate(dec) if d["paragraph_support_idx"] is None]
    if not miss:
        return "none"
    h = miss[0]
    return "first" if h == 0 else ("last" if h == len(dec) - 1 else "middle")


res = {f: Counter() for f in (True, False)}
brk = defaultdict(Counter)
for flag in (True, False):
    order = list(ids)
    random.Random(1 if flag else 2).shuffle(order)
    for g in range(0, len(order), 5):
        group = order[g:g + 5]
        paras = []
        for i in group:
            paras += [(i, p) for p in by_id[i][flag]["paragraphs"]]
        texts = [norm(p["title"] + " " + p["paragraph_text"]) for _, p in paras]
        bm = BM25Okapi([toks(t) for t in texts])
        for i in group:
            r = by_id[i][flag]
            dec = by_id[i][True]["question_decomposition"]
            ans = [d["answer"] for d in dec]
            own = [n for n, (src, _) in enumerate(paras) if src == i]
            fire = Counter()
            for d in dec:
                for j in map(int, re.findall(r"#(\d+)", d["question"])):
                    if j > len(ans) or len(norm(ans[j - 1])) < 3:
                        continue
                    b = norm(ans[j - 1])
                    fire["own20"] |= sum(b in texts[n] for n in own) <= 1
                    fire["pool"] |= sum(b in t for t in texts) <= 1
                    # hop j's supporting paragraph (where the bridge was found), if present in this version
                    sidx = r["question_decomposition"][j - 1]["paragraph_support_idx"]
                    src_text = norm(r["paragraphs"][sidx]["title"] + " " + r["paragraphs"][sidx]["paragraph_text"]) if sidx is not None else None
                    q = d["question"]
                    for m in range(len(ans), 0, -1):
                        q = q.replace(f"#{m}", ans[m - 1])
                    s = bm.get_scores(toks(q.replace(">>", " ")))
                    top = sorted(range(len(s)), key=lambda n: (-s[n], n))[:K]
                    ok1 = any(b in texts[n] for n in top if texts[n] != src_text); fire["tool"] |= not ok1; s2 = bm.get_scores(toks(b)); top2 = sorted(range(len(s2)), key=lambda n: (-s2[n], n))[:K]; fire["tool_retry"] |= not (ok1 or any(b in texts[n] for n in top2 if texts[n] != src_text))
            res[flag]["items"] += 1
            for k in ("own20", "pool", "tool", "tool_retry"):
                res[flag][k] += fire[k]
                if not flag:
                    brk[missing_hop(i)][k] += fire[k]
            if not flag:
                brk[missing_hop(i)]["items"] += 1

print(f"train pairs {len(ids)}, pools of 5, top-{K} word BM25, gold bridges")
print(f"{'scope':6s} {'catch unanswerable':>20s} {'false abstain (answerable)':>28s}")
for k in ("own20", "pool", "tool", "tool_retry"):
    print(f"{k:6s} {100 * res[False][k] / res[False]['items']:19.1f}% {100 * res[True][k] / res[True]['items']:27.1f}%")
print("unanswerable catch by which hop lost its support:")
for h in ("first", "middle", "last", "none"):
    c = brk[h]
    if c["items"]:
        print(f"  {h:6s} n={c['items']:5d}  " + "  ".join(f"{k} {100 * c[k] / c['items']:5.1f}%" for k in ("own20", "pool", "tool", "tool_retry")))
