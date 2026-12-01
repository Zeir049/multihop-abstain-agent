"""Scoring v2 (decided 2026-11-27, before any evaluation-set run). Wraps the frozen scoring.py, which stays unchanged
(its sha256 is in docs/dev3_preregistration.md §7).

One added rule, applied to every condition alike:
  a prediction that normalizes to the empty string is never scored correct (EM = F1 = 0).
  It is not an abstention either (is_abstain is unchanged), so on an unanswerable item it is still wrong.
Reason: some gold aliases normalize to "" (e.g. dev3 2hop__136294_84128 has alias "a"), which made an empty
prediction count as correct. The rule is on the prediction side, so the evaluation set's aliases need not be inspected.
"""
import sys

import scoring as v1
from scoring import ABSTAIN, evidence, is_abstain, load_jsonl, normalize, token_f1  # noqa: F401


_V1_SCORE_ITEM = v1.score_item        # bound once: score_run below swaps the module attribute temporarily


def score_item(pred, item):
    if item["answerable"] and normalize(pred) == "":
        return {"em": 0.0, "f1": 0.0, "abstained": False}
    return _V1_SCORE_ITEM(pred, item)


def score_run(items, recs):
    v1.score_item = score_item          # score_run looks score_item up in the v1 module at call time
    try:
        return v1.score_run(items, recs)
    finally:
        v1.score_item = _V1_SCORE_ITEM


def score_runs(items, runs):
    per = [score_run(items, r) for r in runs]
    keys = [k for k in per[0] if all(k in p for p in per)]
    return {k: {"mean": v1._mean([p[k] for p in per]), "min": min(p[k] for p in per), "max": max(p[k] for p in per)}
            for k in keys}, per


if __name__ == "__main__":
    items = load_jsonl(sys.argv[1])
    agg, per = score_runs(items, [load_jsonl(p) for p in sys.argv[2:]])
    print(f"runs: {len(per)} (scoring v2)")
    for k, v in agg.items():
        print(f"{k:28s} {v['mean']:.4f}  (min {v['min']:.4f}, max {v['max']:.4f})")
