"""New development set from MuSiQue-Full TRAIN (the dev-based design set is used up after 5 iterations).

Reuses the frozen eval builder's functions unchanged (/root/vtool/eval/build_eval.py): hop-stratified
pair sampling, 5-item pools (twins never share a pool), leak re-draws for unanswerable pools.
  * dev2: 50 pairs (100 items, 20 pools) from train, seed 3030. Excluded: ids whose question text is shared
    with another id, and any train question that also appears in dev (none expected).
  * fewshot pool: 20 further answerable train items (seed 3031), never in dev2 -- source of prompt examples.
  * three paragraph orders o0/o1/o2: the same pools with paragraph order permuted (idx and supporting_idx
    remapped), to measure how much results move when nothing but presentation order changes.
Outputs: /root/vtool/dev2/{o0,o1,o2}/{items,pools}.jsonl, fewshot_pool.jsonl, build_report.json
"""

import hashlib
import json
import os
import random
import sys

sys.path.insert(0, "/root/vtool/eval")
from build_eval import build, dump_jsonl, load_pairs  # noqa: E402

TRAIN = "/root/vtool/ext/musique/musique_full_v1.0_train.jsonl"
DEV = "/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl"
OUT = "/root/vtool/dev2"
SEED, FEWSHOT_SEED, ORDER_SEEDS = 3030, 3031, [0, 41, 42]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def permuted(pools, items, seed):
    """Same pools, paragraph order shuffled; idx / supporting_idx remapped consistently."""
    if seed == 0:
        return pools, items
    newpools, remap = [], {}
    for p in pools:
        order = list(range(len(p["paragraphs"])))
        random.Random(f"{p['pool_id']}|{seed}").shuffle(order)
        m = {old: new for new, old in enumerate(order)}
        remap[p["pool_id"]] = m
        paras = [dict(p["paragraphs"][old], idx=new) for new, old in enumerate(order)]
        newpools.append({**p, "paragraphs": paras})
    newitems = [{**it, "supporting_idx": sorted(remap[it["pool_id"]][i] for i in it["supporting_idx"])} for it in items]
    return newpools, newitems


def main():
    pairs, dup = load_pairs(TRAIN)
    dev_questions = {json.loads(l)["question"] for l in open(DEV, encoding="utf-8")}
    overlap = {i for i, v in pairs.items() if v[True]["question"] in dev_questions}
    avail = set(pairs) - dup - overlap
    # Hop mix matched to the frozen eval set (2/3/4-hop = 39/23/13 of 75 pairs -> 26/15/9 of 50),
    # because train is far more 2-hop-heavy than dev (a natural sample gave 36/11/3).
    rng = random.Random(SEED)
    quota = {2: 26, 3: 15, 4: 9}
    chosen = []
    for h in sorted(quota):
        chosen += rng.sample(sorted(i for i in avail if int(i.split("__")[0][0]) == h), quota[h])
    chosen, take = sorted(chosen), quota
    pools, items, log, leaks = build(pairs, chosen, SEED, "T")
    assert leaks == 0 and len(items) == 100

    rest = sorted(avail - set(chosen))
    few = random.Random(FEWSHOT_SEED).sample(rest, 20)
    assert not set(few) & set(chosen)
    os.makedirs(OUT, exist_ok=True)
    dump_jsonl(f"{OUT}/fewshot_pool.jsonl", [pairs[i][True] for i in few])

    report = {"source": os.path.basename(TRAIN), "source_sha256": sha(TRAIN), "seed": SEED, "pairs": len(chosen),
              "sampled_pairs_by_hop": take, "excluded_dup_question_ids": len(dup), "excluded_dev_overlap": len(overlap),
              "n_pools": len(pools), "paragraphs_per_pool": [p["n_paragraphs"] for p in pools],
              "unanswerable_pool_draws": len(log), "final_leaks": leaks, "fewshot_ids": few, "order_seeds": ORDER_SEEDS, "sha256": {}}
    for k, s in enumerate(ORDER_SEEDS):
        pp, ii = permuted(pools, items, s)
        d = f"{OUT}/o{k}"
        os.makedirs(d, exist_ok=True)
        dump_jsonl(f"{d}/pools.jsonl", pp)
        dump_jsonl(f"{d}/items.jsonl", ii)
        report["sha256"][f"o{k}/items.jsonl"] = sha(f"{d}/items.jsonl")
        report["sha256"][f"o{k}/pools.jsonl"] = sha(f"{d}/pools.jsonl")
    report["sha256"]["fewshot_pool.jsonl"] = sha(f"{OUT}/fewshot_pool.jsonl")
    with open(f"{OUT}/build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("sha256", "fewshot_ids")}, indent=1))


if __name__ == "__main__":
    main()
