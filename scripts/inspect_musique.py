"""Download MuSiQue-Full dev and summarise its structure."""

import collections
import json
import os

from huggingface_hub import hf_hub_download, list_repo_files

REPO = "bdsaglam/musique"
files = list_repo_files(REPO, repo_type="dataset")
print([f for f in files if "dev" in f])
name = next(f for f in files if "full" in f and "dev" in f)
path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=os.path.expanduser("~/vtool/ext/musique"))
print("file", path, os.path.getsize(path) // 2**20, "MB")
if path.endswith(".parquet"):
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
else:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
print("rows", len(rows), "keys", list(rows[0].keys()))
print("answerable", collections.Counter(r["answerable"] for r in rows))
print("hops", collections.Counter(r["id"].split("__")[0] for r in rows))
print("paragraphs per item", collections.Counter(len(r["paragraphs"]) for r in rows).most_common(3))
r = rows[0]
print("Q:", r["question"], "| A:", r["answer"], r.get("answer_aliases"), "| answerable", r["answerable"])
print("decomp:", [(d["question"], d["answer"], d["paragraph_support_idx"]) for d in r["question_decomposition"]])
print("supporting:", [p["title"] for p in r["paragraphs"] if p["is_supporting"]])
words = [sum(len(p["paragraph_text"].split()) for p in x["paragraphs"]) for x in rows[:500]]
print("context words per item (first 500): mean", sum(words) // len(words))
pair = collections.defaultdict(list)
for x in rows:
    pair[x["question"]].append(x["answerable"])
print("questions appearing as both answerable and unanswerable:", sum(1 for v in pair.values() if len(set(v)) == 2))
