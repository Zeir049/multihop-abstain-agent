"""dev4 (development) and conf1 (sealed confirmation) from MuSiQue-Full TRAIN, same method as dev3/build_dev3.py.

Same frozen builder functions as dev2/dev3 (/root/vtool/eval/build_eval.py: build, load_pairs; imported, not modified).
  * each set: 300 pairs (600 items, 120 pools of 5), hop mix 156/92/52 (= dev3 = eval set mix), twins never share a pool,
    unanswerable pools re-drawn until leak-free
  * dev4 seed 5050, pool prefix "W"; conf1 seed 6060, pool prefix "C", sampled after removing every dev4 id
  * excluded before sampling: ids with shared question text, train questions that also appear in MuSiQue dev (the
    design set and the eval set are drawn from dev), every id already used (dev2 o0/o1/o2 + few-shot pool, dev3,
    port/checks/** item files)
  * additional overlap checks after building (ids AND question texts) against all of the above and between the two sets
conf1 is written once and sealed (files made read-only, only hashes are recorded); it is not run in this work.
Outputs: next/dev4/{items,pools}.jsonl, next/conf1/{items,pools}.jsonl, next/docs/sets_build_report.json
"""

import glob
import hashlib
import json
import os
import random
import stat
import sys

sys.path.insert(0, "/root/vtool/eval")
from build_eval import build, dump_jsonl, load_pairs  # noqa: E402

TRAIN = "/root/vtool/ext/musique/musique_full_v1.0_train.jsonl"
DEV = "/root/vtool/ext/musique/musique_full_v1.0_dev.jsonl"
ROOT = "/root/vtool/next"
QUOTA = {2: 156, 3: 92, 4: 52}
SETS = [("dev4", 5050, "W"), ("conf1", 6060, "C")]
USED_FILES = (["/root/vtool/dev2/o0/items.jsonl", "/root/vtool/dev2/o1/items.jsonl", "/root/vtool/dev2/o2/items.jsonl",
               "/root/vtool/dev2/fewshot_pool.jsonl", "/root/vtool/dev3/items.jsonl"]
              + sorted(glob.glob("/root/vtool/port/checks/**/items.jsonl", recursive=True)))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    pairs, dup = load_pairs(TRAIN)
    dev_questions = {json.loads(l)["question"] for l in open(DEV, encoding="utf-8")}
    overlap_dev = {i for i, v in pairs.items() if v[True]["question"] in dev_questions or v[False]["question"] in dev_questions}
    used_ids, used_q = set(), set()
    for f in USED_FILES:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            used_ids.add(r["id"])
            used_q.add(r["question"])
    used_by_q = {i for i, v in pairs.items() if v[True]["question"] in used_q or v[False]["question"] in used_q}
    avail = set(pairs) - dup - overlap_dev - used_ids - used_by_q
    report = {"source": os.path.basename(TRAIN), "source_sha256": sha(TRAIN), "used_files": USED_FILES,
              "excluded_dup_question_ids": len(dup), "excluded_dev_question_overlap": len(overlap_dev),
              "excluded_used_ids": len(used_ids & set(pairs)), "excluded_used_question_text": len(used_by_q - used_ids),
              "available_pairs_before_dev4": len(avail), "sets": {}}
    taken = set()
    for name, seed, prefix in SETS:
        pool = avail - taken
        rng = random.Random(seed)
        chosen = []
        for h in sorted(QUOTA):
            chosen += rng.sample(sorted(i for i in pool if int(i.split("__")[0][0]) == h), QUOTA[h])
        chosen = sorted(chosen)
        pools, items, log, leaks = build(pairs, chosen, seed, prefix)
        assert leaks == 0 and len(items) == 2 * sum(QUOTA.values())
        out = f"{ROOT}/{name}"
        os.makedirs(out, exist_ok=True)
        for fn in ("items.jsonl", "pools.jsonl"):           # sealed files may already be read-only from an earlier build
            if os.path.exists(f"{out}/{fn}"):
                raise SystemExit(f"{out}/{fn} exists: refusing to rebuild")
        dump_jsonl(f"{out}/pools.jsonl", pools)
        dump_jsonl(f"{out}/items.jsonl", items)
        # post-build overlap checks: ids and question texts vs everything used before, and vs the earlier set(s)
        qs = {it["question"] for it in items}
        ids = {it["id"] for it in items}
        report["sets"][name] = {
            "seed": seed, "pool_prefix": prefix, "pairs": len(chosen), "sampled_pairs_by_hop": QUOTA,
            "n_items": len(items), "n_pools": len(pools), "unanswerable_pool_draws": len(log), "final_leaks": leaks,
            "overlap_ids_with_used": len(ids & used_ids), "overlap_questions_with_used": len(qs & used_q),
            "overlap_questions_with_musique_dev": len(qs & dev_questions),
            "overlap_ids_with_earlier_new_sets": len(ids & taken),
            "twins_in_same_pool": sum(1 for it in items if it["answerable"]
                                      for u in items if not u["answerable"] and u["id"] == it["id"] and u["pool_id"] == it["pool_id"]),
            "sha256": {"items.jsonl": sha(f"{out}/items.jsonl"), "pools.jsonl": sha(f"{out}/pools.jsonl")}}
        if name == "conf1":
            report["sets"][name]["overlap_questions_with_dev4"] = len(qs & dev4_q)
            for fn in ("items.jsonl", "pools.jsonl"):
                os.chmod(f"{out}/{fn}", stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            os.chmod(out, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        else:
            dev4_q = qs
        taken |= set(chosen)
    with open(f"{ROOT}/docs/sets_build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
