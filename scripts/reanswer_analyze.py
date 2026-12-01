"""Gain/loss of evidence-first re-answering, and simple label-free routing policies."""

import json
import sys
from math import comb

base = {json.loads(l)["doc_id"]: json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()}
ra = {json.loads(l)["doc_id"]: json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
n = len(base)


def mcnemar(b, c):
    m = b + c
    return 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2**m)


def pred_of(doc, cond, kind):
    r = ra.get(doc)
    v = (r or {}).get("conds", {}).get(cond)
    if not v or "error" in v:
        return None
    return v[kind]["pred"]


def evaluate(name, choose):
    """choose(doc) -> predicted letter; falls back to Native when it returns None."""
    rows = []
    for doc, b in base.items():
        p = choose(doc)
        rows.append((b["native"]["correct"], (p == b["gt"]) if p is not None else b["native"]["correct"], b["category"], p is not None))
    acc = sum(r[1] for r in rows) / n
    gain = sum(r[1] and not r[0] for r in rows)
    loss = sum(r[0] and not r[1] for r in rows)
    per = {c: sum(r[1] for r in rows if r[2] == c) / sum(r[2] == c for r in rows) for c in ("direct_attributes", "relative_position")}
    used = sum(r[3] for r in rows)
    print(f"  {name:44s} acc {acc:.3f}  (+{gain:2d} / -{loss:2d}, McNemar p={mcnemar(gain, loss):.3f})  "
          f"attr {per['direct_attributes']:.3f} rel {per['relative_position']:.3f}  applied {used}")


nat = sum(b["native"]["correct"] for b in base.values()) / n
print(f"Native {nat:.3f}, Direct {sum(b['direct']['pred'] == b['gt'] for b in base.values()) / n:.3f}, re-answer records {len(ra)}")
print("\nAlways replace Native (called items):")
evaluate("two_image (own crop)", lambda d: pred_of(d, "own", "two_image"))
evaluate("strip-think (own crop)", lambda d: pred_of(d, "own", "strip"))

print("\nUpper bound on Native-wrong items with ground-truth crop:")
wrong = [d for d, b in base.items() if not b["native"]["correct"] and d in ra]
for kind in ("two_image", "strip"):
    fixed = sum(pred_of(d, "oracle", kind) == base[d]["gt"] for d in wrong)
    own = sum(pred_of(d, "own", kind) == base[d]["gt"] for d in wrong)
    print(f"  {kind:10s} fixed with oracle crop {fixed}/{len(wrong)}   with own crop {own}/{len(wrong)}")

print("\nGated: re-answer only when pre-call confidence (direct margin) < t:")
for t in [0.5, 0.8, 0.9, 0.95, 0.99, 0.999]:
    for kind in ("two_image", "strip"):
        evaluate(f"{kind} if direct_margin<{t}",
                 lambda d, k=kind, t=t: pred_of(d, "own", k) if base[d]["direct"]["margin"] < t else None)

print("\nGated: two_image only when its own margin >= t:")
for t in [0.3, 0.5, 0.7, 0.9]:
    evaluate(f"two_image if margin>={t}",
             lambda d, t=t: pred_of(d, "own", "two_image")
             if d in ra and "error" not in ra[d]["conds"]["own"] and ra[d]["conds"]["own"]["two_image"]["margin"] >= t else None)

print("\nWhere answers changed (own crop, vs Native):")
for kind in ("two_image", "strip"):
    ch = [d for d in ra if pred_of(d, "own", kind) not in (None, base[d]["native"]["pred"])]
    print(f"  {kind:10s} changed {len(ch)}/{len(ra)}")
