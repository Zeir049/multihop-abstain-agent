"""Question-type-aware policies (question type is readable from the text, so still label-free)."""

import json
import sys
from math import comb

base = {json.loads(l)["doc_id"]: json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()}
ra = {json.loads(l)["doc_id"]: json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()}
n = len(base)


def two_img(d):
    v = ra.get(d, {}).get("conds", {}).get("own")
    return None if not v or "error" in v else v["two_image"]["pred"]


def run(name, use):
    gain = loss = right = 0
    for d, b in base.items():
        p = two_img(d) if use(b) else None
        ok = (p == b["gt"]) if p is not None else b["native"]["correct"]
        right += ok
        gain += ok and not b["native"]["correct"]
        loss += b["native"]["correct"] and not ok
    m = gain + loss
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(min(gain, loss) + 1)) / 2**m)
    print(f"  {name:48s} acc {right / n:.3f}  (+{gain} / -{loss}, McNemar p={p:.3f})")


attr = lambda b: b["category"] == "direct_attributes"
print(f"Native {sum(b['native']['correct'] for b in base.values()) / n:.3f}")
run("attributes: always two_image", attr)
for t in [0.5, 0.8, 0.9, 0.95]:
    run(f"attributes: two_image if direct_margin<{t}", lambda b, t=t: attr(b) and b["direct"]["margin"] < t)
