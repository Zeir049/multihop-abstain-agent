"""Three paragraph orders of a split (plan §7): seeds [0, 41, 42], with dev2/build_dev2.py's `permuted` unchanged.
Prints only counts and sha256 (never item text), so it can be run on the evaluation set without reading it.
Usage: python build_orders.py <split_dir> <out_root>   ->  <out_root>/o0, o41, o42 / {items,pools}.jsonl"""
import hashlib
import importlib.util
import json
import os
import sys

spec = importlib.util.spec_from_file_location("build_dev2", "/root/vtool/dev2/build_dev2.py")
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)              # module body only defines constants and functions (main is guarded)
SEEDS = [0, 41, 42]

src, root = sys.argv[1], sys.argv[2]
items = [json.loads(l) for l in open(f"{src}/items.jsonl", encoding="utf-8")]
pools = [json.loads(l) for l in open(f"{src}/pools.jsonl", encoding="utf-8")]
for seed in SEEDS:
    P, I = bd.permuted(pools, items, seed)
    d = f"{root}/o{seed}"
    os.makedirs(d, exist_ok=True)
    for name, rows in (("items", I), ("pools", P)):
        with open(f"{d}/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    h = {n: hashlib.sha256(open(f"{d}/{n}.jsonl", "rb").read()).hexdigest()[:16] for n in ("items", "pools")}
    print(f"o{seed}: {len(I)} items, {len(P)} pools, sha256 {h}")
