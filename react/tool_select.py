"""Week-1 step 2: choose the shared search tool WITHOUT an LLM, on the design set only.

Design set = /root/vtool/eval/design_set (30 pairs, leak-free 5-item pools). Answerable items only
(supporting paragraphs exist). Variants: tokenizer {raw = lower().split() as in the pilot,
word = regex \\w+ lowercase, stem = word + Snowball English stemmer} x top-k {2, 3, 4}.
Query sources (all LLM-free):
  question  the full question as a single query
  oracle    gold decomposition: one query per hop, '#k' replaced by the gold answer of hop k
            (upper bound on what a good decomposer can retrieve)
  p1        the queries the pilot P1 agent actually issued (pool5_text_strict.jsonl), replayed
Metrics: all-hit (every supporting paragraph retrieved by the union of queries), paragraph recall,
for oracle also per-hop hit (hop j's support in hop j's own top-k), and mean tokens shown per search.
"""

import json
import re
from collections import defaultdict

import snowballstemmer
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer

ES = "/root/vtool/eval/design_set"
STEM = snowballstemmer.stemmer("english")
TOK = AutoTokenizer.from_pretrained("/root/vtool/models/Qwen2.5-7B-Instruct-AWQ")


def tokenize(text, mode):
    if mode == "raw":
        return text.lower().split()
    w = re.findall(r"\w+", text.lower())
    return STEM.stemWords(w) if mode == "stem" else w


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


items = [x for x in load(f"{ES}/items.jsonl") if x["answerable"]]
pools = {p["pool_id"]: p for p in load(f"{ES}/pools.jsonl")}
raw = {r["id"]: r for r in map(json.loads, open("/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl")) if r["answerable"]}
p1 = {r["id"]: [s["query"] for s in r["searches"]] for r in load("/root/vtool/react/results/pool5_text_strict.jsonl") if r["answerable"]}


def hop_support(it, pool):
    """Pool idx of each hop's supporting paragraph (via the original paragraph)."""
    r = raw[it["id"]]
    where = {(q["title"], q["paragraph_text"]): q["idx"] for q in pool["paragraphs"]}
    return [where[(r["paragraphs"][d["paragraph_support_idx"]]["title"], r["paragraphs"][d["paragraph_support_idx"]]["paragraph_text"])]
            for d in it["question_decomposition"]]


def oracle_queries(it):
    dec = it["question_decomposition"]
    out = []
    for d in dec:
        q = d["question"]
        for k in range(len(dec), 0, -1):
            q = q.replace(f"#{k}", dec[k - 1]["answer"])
        out.append(q.replace(">>", " "))
    return out


para_tok = {pid: [len(TOK(q["title"] + " " + q["paragraph_text"])["input_ids"]) for q in p["paragraphs"]] for pid, p in pools.items()}
results = {}
for mode in ("raw", "word", "stem"):
    index = {pid: BM25Okapi([tokenize(q["title"] + " " + q["paragraph_text"], mode) for q in p["paragraphs"]]) for pid, p in pools.items()}

    def top(pid, query, k):
        s = index[pid].get_scores(tokenize(query, mode))
        return sorted(range(len(s)), key=lambda i: (-s[i], i))[:k]

    for k in (2, 3, 4):
        m = defaultdict(list)
        for it in items:
            pid, sup = it["pool_id"], set(it["supporting_idx"])
            hs = hop_support(it, pools[pid])
            assert set(hs) == sup
            for src, qs in (("question", [it["question"]]), ("oracle", oracle_queries(it)), ("p1", p1.get(it["id"], []))):
                tops = [top(pid, q, k) for q in qs]
                got = {i for t in tops for i in t}
                m[f"{src}_all_hit"].append(float(sup <= got))
                m[f"{src}_recall"].append(len(sup & got) / len(sup))
                if src == "oracle":
                    m["oracle_hop_hit"] += [float(h in t) for h, t in zip(hs, tops)]
                    for j, (h, t) in enumerate(zip(hs, tops)):
                        m[f"oracle_hop{min(j + 1, 3)}_hit"].append(float(h in t))
                m[f"{src}_tok_per_search"] += [sum(para_tok[pid][i] for i in t) for t in tops]
        results[f"{mode}_k{k}"] = {key: round(sum(v) / len(v), 3) for key, v in m.items()}

json.dump(results, open("/root/vtool/react/results/tool_select.json", "w"), indent=1)
cols = ["question_all_hit", "oracle_all_hit", "oracle_hop_hit", "oracle_hop1_hit", "oracle_hop2_hit", "oracle_hop3_hit",
        "p1_all_hit", "p1_recall", "oracle_tok_per_search"]
print(f"{'variant':9s} " + " ".join(f"{c:>16s}" for c in cols))
for v, r in results.items():
    print(f"{v:9s} " + " ".join(f"{r[c]:16.3f}" for c in cols))
print("n answerable items", len(items), "| oracle hops", sum(len(i['question_decomposition']) for i in items),
      "| items with P1 queries", sum(1 for i in items if p1.get(i['id'])))
