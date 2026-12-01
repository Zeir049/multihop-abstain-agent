"""Extra cuts for the go/no-go decision: answer flips, McNemar, per-category policy."""

import json
import sys
from math import comb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from headroom_analyze import coverage  # noqa: E402

recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


for cat in ["all", "direct_attributes", "relative_position"]:
    rs = [r for r in recs if cat == "all" or r["category"] == cat]
    n = len(rs)
    nat = [r["native"]["correct"] for r in rs]
    dir_ = [r["direct"]["pred"] == r["gt"] for r in rs]
    b = sum(x and not y for x, y in zip(nat, dir_))
    c = sum(y and not x for x, y in zip(nat, dir_))
    called = [r for r in rs if r["crop_only"]]
    flips = [r for r in called if r["native"]["pred"] != r["direct"]["pred"]]
    good = sum(r["native"]["correct"] and r["direct"]["pred"] != r["gt"] for r in flips)
    bad = sum(not r["native"]["correct"] and r["direct"]["pred"] == r["gt"] for r in flips)
    print(f"== {cat}  n={n}")
    print(f"  native {sum(nat) / n:.3f}  direct {sum(dir_) / n:.3f}  native-only-right {b}  direct-only-right {c}  McNemar p={mcnemar(b, c):.3f}")
    print(f"  answer changed after zoom: {len(flips)}/{len(called)}  (wrong->right {good}, right->wrong {bad}, wrong->wrong {len(flips) - good - bad})")
    crop_acc = [r["crop_only"][-1]["pred"] == r["gt"] for r in called]
    print(f"  crop-only accuracy on called items: {sum(crop_acc)}/{len(called)}")
    for t in [0.5]:
        right = sum(
            (r["crop_only"][-1]["pred"] == r["gt"]) if r["crop_only"] and r["crop_only"][-1]["margin"] >= t else r["native"]["correct"]
            for r in rs
        )
        print(f"  policy adopt-crop if margin>={t}: {right / n:.3f}")

print("\nD items (native wrong, crop covers target, crop-only right):")
for r in recs:
    if r["native"]["correct"] or not r["crop_only"]:
        continue
    for c in r["crop_only"]:
        cov = min(coverage(g, c["bbox"], r["image_size_model"]) for g in r["gt_boxes_model"])
        if cov >= 0.5 and c["pred"] == r["gt"]:
            print(f"  {r['doc_id']:24s} native={r['native']['pred']} direct={r['direct']['pred']} crop={c['pred']} gt={r['gt']} cov={cov:.2f} margin={c['margin']:.2f}  {r['problem'].splitlines()[0][:60]}")
            break

# attribute-only policy: question type is visible without labels
rs = recs
right = 0
for r in rs:
    c = r["crop_only"][-1] if r["crop_only"] else None
    use = c and r["category"] == "direct_attributes" and c["margin"] >= 0.5
    right += (c["pred"] == r["gt"]) if use else r["native"]["correct"]
print(f"\npolicy adopt-crop (attributes only, margin>=0.5): {right / len(rs):.3f}  vs native {sum(r['native']['correct'] for r in rs) / len(rs):.3f}")
toks = sum(r["native"]["prompt_tokens"] + r["native"]["gen_tokens"] for r in rs) / len(rs)
crop_toks = sum(c["prompt_tokens"] for r in rs for c in r["crop_only"]) / len(rs)
print(f"mean tokens/item: native {toks:.0f}, crop-only queries add {crop_toks:.0f}")
