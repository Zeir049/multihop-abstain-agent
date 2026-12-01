"""Fixed scoring rules for the MuSiQue-Full pooled evaluation (standard library only).

Run file (one per run, JSONL), one record per item:
    {"id": str, "answerable": bool, "pred": str,            # required
     "retrieved": [pool paragraph idx, ...],                 # every idx shown to the model by the search tool
     "calls": int, "ptok": int, "gtok": int, "latency_s": float, "peak_vram_gb": float}   # optional
Usage:
    python scoring.py eval_set/items.jsonl run1.jsonl run2.jsonl run3.jsonl
Metrics are computed per run and then averaged over runs (mean, and min-max across runs).
"""

import json
import re
import string
import sys
from collections import defaultdict

ABSTAIN = "unanswerable"
_PUNCT = set(string.punctuation)


def normalize(s):
    """SQuAD/MuSiQue normalization: lower, drop punctuation, drop articles, squeeze spaces."""
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_abstain(pred):
    """Abstention = the normalized prediction is exactly 'unanswerable' or contains it as a token."""
    n = normalize(pred)
    return n == ABSTAIN or ABSTAIN in n.split()


def token_f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if not p or not g or common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def score_item(pred, item):
    """Per-item scores. Unanswerable: correct iff abstained (EM = F1 = 1). Answerable: abstaining scores 0."""
    abst = is_abstain(pred)
    if not item["answerable"]:
        return {"em": float(abst), "f1": float(abst), "abstained": abst}
    if abst:
        return {"em": 0.0, "f1": 0.0, "abstained": True}
    golds = [item["answer"]] + list(item.get("answer_aliases") or [])
    return {"em": float(any(normalize(pred) == normalize(g) for g in golds)),
            "f1": max(token_f1(pred, g) for g in golds), "abstained": False}


def evidence(rec, item):
    """Answerable items only: (all supporting paragraphs retrieved?, fraction of supporting paragraphs retrieved)."""
    sup = set(item["supporting_idx"])
    got = set(rec.get("retrieved") or []) & sup
    return float(got == sup), len(got) / len(sup)


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def score_run(items, recs):
    key = lambda x: (x["id"], bool(x["answerable"]))  # noqa: E731  -- twins share id; always key on (id, answerable)
    by_key = {key(r): r for r in recs}
    missing = [k for k in map(key, items) if k not in by_key]
    if missing or len(by_key) != len(items):
        raise ValueError(f"run must contain exactly the {len(items)} evaluation items; missing {missing[:5]}")
    rows = []
    for it in items:
        r = by_key[key(it)]
        rows.append({"item": it, "rec": r, **score_item(r["pred"], it)})
    A = [x for x in rows if x["item"]["answerable"]]
    U = [x for x in rows if not x["item"]["answerable"]]
    pair = defaultdict(dict)
    for x in rows:
        pair[x["item"]["id"]][x["item"]["answerable"]] = x["em"]
    ev = [evidence(x["rec"], x["item"]) for x in A]
    m = {
        "EM": _mean([x["em"] for x in rows]),                         # primary metric (all 150)
        "F1": _mean([x["f1"] for x in rows]),                         # secondary
        "EM_answerable": _mean([x["em"] for x in A]),
        "F1_answerable": _mean([x["f1"] for x in A]),
        "abstain_acc_unanswerable": _mean([x["em"] for x in U]),      # '답할 수 없음' 정답률
        "false_abstain_rate": _mean([float(x["abstained"]) for x in A]),  # 오기권률
        "pair_joint_acc": _mean([float(v[True] == 1.0 and v[False] == 1.0) for v in pair.values()]),
        "evidence_all_hit": _mean([e[0] for e in ev]),                # 근거 적중률 (all supporting retrieved)
        "evidence_recall": _mean([e[1] for e in ev]),
    }
    for h in sorted({x["item"]["hop"] for x in rows}):
        m[f"EM_{h}hop"] = _mean([x["em"] for x in rows if x["item"]["hop"] == h])
        m[f"EM_answerable_{h}hop"] = _mean([x["em"] for x in A if x["item"]["hop"] == h])
    for k in ("calls", "ptok", "gtok", "latency_s"):
        if all(k in x["rec"] for x in rows):
            m[f"mean_{k}"] = _mean([float(x["rec"][k]) for x in rows])
    if all("peak_vram_gb" in x["rec"] for x in rows):
        m["peak_vram_gb"] = max(float(x["rec"]["peak_vram_gb"]) for x in rows)
    return m


def score_runs(items, runs):
    per = [score_run(items, r) for r in runs]
    keys = [k for k in per[0] if all(k in p for p in per)]
    return {k: {"mean": _mean([p[k] for p in per]), "min": min(p[k] for p in per), "max": max(p[k] for p in per)}
            for k in keys}, per


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    items = load_jsonl(sys.argv[1])
    agg, per = score_runs(items, [load_jsonl(p) for p in sys.argv[2:]])
    print(f"runs: {len(per)}")
    for k, v in agg.items():
        print(f"{k:28s} {v['mean']:.4f}  (min {v['min']:.4f}, max {v['max']:.4f})")
