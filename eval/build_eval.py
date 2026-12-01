"""Freeze the evaluation set (and rebuild the design set with the same pooling code).

Standard library only, so it re-runs unchanged on Colab:
    python build_eval.py --data musique_full_v1.0_dev.jsonl --design-ids design_set_ids.json --out .

Evaluation set
  * MuSiQue-Full dev, managed per pair: key = (id, answerable). Twins share the original `id`.
  * 75 pairs (150 items), stratified by hop count (2/3/4) with largest-remainder rounding.
  * Excluded before sampling: the 30 design pairs (both versions) and every id whose question text
    is shared with another id (5 such questions in dev -> 10 ids).
Pools (document collections)
  * 5 items per pool, 15 answerable pools + 15 unanswerable pools. Twins never share a pool.
  * Pool paragraphs = the 5 items' paragraphs, exact (title, text) duplicates removed, one fixed shuffle.
  * Leak check (unanswerable pools): the "missing" paragraphs of an item are its answerable twin's
    supporting paragraphs whose text is absent from the item's own paragraphs. A pool leaks if a
    paragraph contributed by ANOTHER member has the same text or the same title as a missing paragraph.
    Leaky pool assignments are re-drawn (whole shuffle with the next seed) until no pool leaks.
"""

import argparse
import hashlib
import json
import os
import random
from collections import defaultdict

SEED = 2026
POOL_K = 5


def hop(id_):
    return int(id_.split("__")[0][0])  # "2hop" / "3hop1" / "4hop3" -> 2 / 3 / 4


def load_pairs(path):
    by_id = defaultdict(dict)
    by_q = defaultdict(set)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        by_id[r["id"]][r["answerable"]] = r
        by_q[r["question"]].add(r["id"])
    pairs = {i: v for i, v in by_id.items() if set(v) == {True, False}}
    dup_q_ids = {i for ids in by_q.values() if len(ids) > 1 for i in ids}
    return pairs, dup_q_ids


def stratified_sample(pairs, ids, n_pairs, rng):
    strata = defaultdict(list)
    for i in sorted(ids):
        strata[hop(i)].append(i)
    total = sum(len(v) for v in strata.values())
    quota = {h: n_pairs * len(v) / total for h, v in strata.items()}
    take = {h: int(q) for h, q in quota.items()}
    for h in sorted(quota, key=lambda h: (-(quota[h] - take[h]), h))[: n_pairs - sum(take.values())]:
        take[h] += 1
    chosen = []
    for h in sorted(strata):
        chosen += rng.sample(strata[h], take[h])
    return sorted(chosen), take, {h: len(v) for h, v in strata.items()}


def missing_paras(pair):
    own = {p["paragraph_text"] for p in pair[False]["paragraphs"]}
    return [p for p in pair[True]["paragraphs"] if p["is_supporting"] and p["paragraph_text"] not in own]


def pool_leaks(member_ids, pairs):
    """Unanswerable pool -> list of (item id, leaked paragraph title, kind)."""
    out = []
    for i in member_ids:
        miss = missing_paras(pairs[i])
        mt, mx = {p["title"] for p in miss}, {p["paragraph_text"] for p in miss}
        for j in member_ids:
            if j == i:
                continue
            for p in pairs[j][False]["paragraphs"]:
                if p["paragraph_text"] in mx:
                    out.append((i, p["title"], "same_text"))
                elif p["title"] in mt:
                    out.append((i, p["title"], "same_title"))
    return out


def assign_pools(ids, flag, pairs, seed):
    """Shuffle and chunk; for unanswerable, re-draw until no pool leaks. Returns groups, attempts log."""
    log = []
    for attempt in range(1000):
        order = list(ids)
        random.Random(seed * 1000 + attempt + (0 if flag else 500)).shuffle(order)
        groups = [order[g:g + POOL_K] for g in range(0, len(order), POOL_K)]
        leaky = [] if flag else [(gi, pool_leaks(g, pairs)) for gi, g in enumerate(groups)]
        leaky = [(gi, lk) for gi, lk in leaky if lk]
        log.append({"attempt": attempt, "leaky_pools": len(leaky),
                    "leaks": [{"item": i, "title": t, "kind": k} for _, lk in leaky for i, t, k in lk]})
        if not leaky:
            return groups, log
    raise RuntimeError("could not build leak-free pools")


def build(pairs, chosen, seed, prefix):
    pools, items = [], []
    for flag in (True, False):
        groups, log = assign_pools(chosen, flag, pairs, seed)
        for g in groups:
            pid = f"{prefix}{'A' if flag else 'U'}{len(pools):02d}"
            seen, paras = set(), []
            for i in g:
                for p in pairs[i][flag]["paragraphs"]:
                    key = (p["title"], p["paragraph_text"])
                    if key not in seen:
                        seen.add(key)
                        paras.append({"title": p["title"], "paragraph_text": p["paragraph_text"]})
            random.Random(seed * 7919 + len(pools)).shuffle(paras)
            for k, p in enumerate(paras):
                p["idx"] = k
            index = {(p["title"], p["paragraph_text"]): p["idx"] for p in paras}
            pools.append({"pool_id": pid, "answerable": flag, "members": g, "n_paragraphs": len(paras),
                          "paragraphs": [{"idx": p["idx"], "title": p["title"], "paragraph_text": p["paragraph_text"]} for p in paras]})
            for i in g:
                r = pairs[i][flag]
                sup = sorted(index[(p["title"], p["paragraph_text"])] for p in r["paragraphs"] if p["is_supporting"])
                items.append({"id": i, "answerable": flag, "hop": hop(i), "type": i.split("__")[0],
                              "question": r["question"], "answer": r["answer"], "answer_aliases": r.get("answer_aliases", []),
                              "question_decomposition": r["question_decomposition"],
                              "pool_id": pid, "supporting_idx": sup})
        if not flag:
            unans_log = log
    # final leak re-check on the built pools (paranoia: must be zero)
    final_leaks = sum(len(pool_leaks(p["members"], pairs)) for p in pools if not p["answerable"])
    items.sort(key=lambda x: (x["id"], not x["answerable"]))
    return pools, items, unans_log, final_leaks


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def dump_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def write_set(out_dir, pools, items, report):
    os.makedirs(out_dir, exist_ok=True)
    dump_jsonl(os.path.join(out_dir, "pools.jsonl"), pools)
    dump_jsonl(os.path.join(out_dir, "items.jsonl"), items)
    with open(os.path.join(out_dir, "ids.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump([{"id": x["id"], "answerable": x["answerable"], "hop": x["hop"], "pool_id": x["pool_id"]} for x in items],
                  f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "build_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--design-ids", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    pairs, dup_q_ids = load_pairs(a.data)
    design = sorted(set(json.load(open(a.design_ids, encoding="utf-8"))))
    assert len(design) == 30 and all(i in pairs for i in design)
    pool_ids = set(pairs) - set(design) - dup_q_ids
    chosen, take, avail = stratified_sample(pairs, pool_ids, 75, random.Random(SEED))
    assert not set(chosen) & set(design) and len(set(chosen)) == 75

    pools, items, log, final_leaks = build(pairs, chosen, SEED, "E")
    assert final_leaks == 0 and len(items) == 150
    write_set(os.path.join(a.out, "eval_set"), pools, items, {
        "seed": SEED, "pool_k": POOL_K, "source": os.path.basename(a.data), "source_sha256": sha(a.data),
        "pairs_in_dev": len(pairs), "excluded_design_pairs": len(design), "excluded_dup_question_ids": sorted(dup_q_ids),
        "available_pairs_by_hop": avail, "sampled_pairs_by_hop": take,
        "n_items": len(items), "n_pools": len(pools), "paragraphs_per_pool": [p["n_paragraphs"] for p in pools],
        "unanswerable_pool_draws": log, "final_leaks": final_leaks})

    # design set: same 30 pairs as the pilot, pooled with the same (leak-free) procedure
    dpools, ditems, dlog, dleaks = build(pairs, design, SEED + 1, "D")
    assert dleaks == 0
    write_set(os.path.join(a.out, "design_set"), dpools, ditems, {
        "seed": SEED + 1, "pool_k": POOL_K, "source": os.path.basename(a.data), "source_sha256": sha(a.data),
        "pairs": len(design), "n_items": len(ditems), "n_pools": len(dpools),
        "paragraphs_per_pool": [p["n_paragraphs"] for p in dpools], "unanswerable_pool_draws": dlog, "final_leaks": dleaks})
    print("eval:", take, "pools", len(pools), "unans draws", len(log), "| design: unans draws", len(dlog))


if __name__ == "__main__":
    main()
