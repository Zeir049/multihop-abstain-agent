"""Confirmation set dev3 from MuSiQue-Full TRAIN -- built once, after the pre-registration (docs/dev3_preregistration.md)
was written and the candidate code was hashed. Looked at once.

Same frozen builder functions as the eval set and dev2 (/root/vtool/eval/build_eval.py).
  * 300 pairs (600 items, 120 pools of 5), hop mix matched to the eval set (39/23/13 of 75 -> 156/92/52), seed 4040
  * excluded: ids with shared question text, train questions that also appear in dev, every dev2 id and few-shot id
  * one paragraph order (as built); size chosen by the power analysis in agent/power_dev3.py
Outputs: /root/vtool/dev3/{items,pools}.jsonl, build_report.json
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
OUT = "/root/vtool/dev3"
SEED = 4040
QUOTA = {2: 156, 3: 92, 4: 52}


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    pairs, dup = load_pairs(TRAIN)
    dev_questions = {json.loads(l)["question"] for l in open(DEV, encoding="utf-8")}
    overlap = {i for i, v in pairs.items() if v[True]["question"] in dev_questions}
    dev2_ids = {json.loads(l)["id"] for l in open("/root/vtool/dev2/o0/items.jsonl", encoding="utf-8")}
    few_ids = {json.loads(l)["id"] for l in open("/root/vtool/dev2/fewshot_pool.jsonl", encoding="utf-8")}
    avail = set(pairs) - dup - overlap - dev2_ids - few_ids
    rng = random.Random(SEED)
    chosen = []
    for h in sorted(QUOTA):
        chosen += rng.sample(sorted(i for i in avail if int(i.split("__")[0][0]) == h), QUOTA[h])
    chosen = sorted(chosen)
    assert not set(chosen) & (dev2_ids | few_ids)
    pools, items, log, leaks = build(pairs, chosen, SEED, "V")
    assert leaks == 0 and len(items) == 2 * sum(QUOTA.values())
    os.makedirs(OUT, exist_ok=True)
    dump_jsonl(f"{OUT}/pools.jsonl", pools)
    dump_jsonl(f"{OUT}/items.jsonl", items)
    report = {"source": os.path.basename(TRAIN), "source_sha256": sha(TRAIN), "seed": SEED, "pairs": len(chosen),
              "sampled_pairs_by_hop": QUOTA, "excluded_dup_question_ids": len(dup), "excluded_dev_overlap": len(overlap),
              "excluded_dev2_and_fewshot": len(dev2_ids | few_ids), "n_pools": len(pools),
              "unanswerable_pool_draws": len(log), "final_leaks": leaks,
              "sha256": {"items.jsonl": sha(f"{OUT}/items.jsonl"), "pools.jsonl": sha(f"{OUT}/pools.jsonl")}}
    with open(f"{OUT}/build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "sha256"}, indent=1))


if __name__ == "__main__":
    main()
