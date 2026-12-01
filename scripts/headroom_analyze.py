"""Turn headroom_run.py output into the go/no-go counts.

Native-wrong items are split by what went wrong:
  no_call      - the model never zoomed
  miss (C)     - no crop covered the ground-truth target
  ignored (D)  - a crop covered the target and the crop alone answers correctly  -> headroom
  insufficient - a crop covered the target but the crop alone is still wrong
The reverse case (Native right, crop alone wrong) is counted as the loss side.
"""

import argparse
import collections
import json


def coverage(gt, crop, size):
    w, h = size
    cx1, cy1, cx2, cy2 = max(0, crop[0]), max(0, crop[1]), min(w, crop[2]), min(h, crop[3])
    gx1, gy1, gx2, gy2 = gt
    iw, ih = max(0.0, min(gx2, cx2) - max(gx1, cx1)), max(0.0, min(gy2, cy2) - max(gy1, cy1))
    area = max(1e-6, (gx2 - gx1) * (gy2 - gy1))
    return iw * ih / area


def crop_area_ratio(crop, size):
    w, h = size
    cw, ch = max(0, min(w, crop[2]) - max(0, crop[0])), max(0, min(h, crop[3]) - max(0, crop[1]))
    return cw * ch / (w * h)


def auroc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--cov", type=float, default=0.5)
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]
    n = len(recs)

    cells = collections.Counter()
    by_cat = collections.defaultdict(collections.Counter)
    loss = loss_any = 0
    same_as_direct = called = 0
    margins, crop_ok, covered_flags = [], [], []
    status = collections.Counter()
    judge = collections.Counter()
    for r in recs:
        nat, gt, size = r["native"], r["gt"], r["image_size_model"]
        status[nat["status"]] += 1
        judge[nat["judge_source"]] += 1
        crops = r["crop_only"]
        for c in crops:
            c["cov"] = min(coverage(g, c["bbox"], size) for g in r["gt_boxes_model"])
            c["area"] = crop_area_ratio(c["bbox"], size)
            c["ok"] = c["pred"] == gt
            margins.append(c["margin"])
            crop_ok.append(c["ok"])
            covered_flags.append(c["cov"] >= a.cov)
        if crops:
            called += 1
            same_as_direct += nat["pred"] == r["direct"]["pred"]
        if nat["correct"]:
            cell = "native_correct"
            if crops and not crops[-1]["ok"]:
                loss += 1
            if crops and any(not c["ok"] for c in crops):
                loss_any += 1
        elif not crops:
            cell = "wrong_no_call"
        else:
            hit = [c for c in crops if c["cov"] >= a.cov]
            if not hit:
                cell = "wrong_miss_C"
            elif any(c["ok"] for c in hit):
                cell = "wrong_ignored_D"
            else:
                cell = "wrong_insufficient"
        cells[cell] += 1
        by_cat[r["category"]][cell] += 1

    acc = lambda key: sum(key(r) for r in recs) / n
    print(f"items: {n}   statuses: {dict(status)}   native judge: {dict(judge)}")
    print(f"accuracy  native {acc(lambda r: r['native']['correct']):.3f}  "
          f"direct {acc(lambda r: r['direct']['pred'] == r['gt']):.3f}")
    print(f"call rate {called / n:.3f}   mean calls {sum(len(r['crop_only']) for r in recs) / n:.2f}")
    print(f"called items whose final answer == direct answer: {same_as_direct}/{called}")
    print(f"\ncells (coverage threshold {a.cov}):")
    for k in ["native_correct", "wrong_no_call", "wrong_miss_C", "wrong_ignored_D", "wrong_insufficient"]:
        print(f"  {k:20s} {cells[k]:4d}   " + "  ".join(f"{c}={by_cat[c][k]}" for c in sorted(by_cat)))
    print(f"\nheadroom (gain side, D)        : {cells['wrong_ignored_D']}")
    print(f"loss side (native ok, last crop-only wrong): {loss}   (any crop wrong: {loss_any})")
    print(f"net if crop answer were always adopted for called items: {sum((r['crop_only'][-1]['ok']) - r['native']['correct'] for r in recs if r['crop_only'])}")

    cov_ok = [ok for ok, cv in zip(crop_ok, covered_flags) if cv]
    cov_no = [ok for ok, cv in zip(crop_ok, covered_flags) if not cv]
    print(f"\ncrop-only accuracy  covered {sum(cov_ok)}/{len(cov_ok)}   not covered {sum(cov_no)}/{len(cov_no)}")
    print(f"crop margin AUROC for crop-only correctness: {auroc(margins, crop_ok):.3f}")
    print(f"crop margin AUROC for target coverage     : {auroc(margins, covered_flags):.3f}")

    print("\nlabel-free policy preview: adopt last-crop answer when its margin >= t")
    for t in [0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]:
        right = 0
        for r in recs:
            c = r["crop_only"][-1] if r["crop_only"] else None
            right += (c["ok"] if c and c["margin"] >= t else r["native"]["correct"])
        print(f"  t={t:.2f}  acc {right / n:.3f}")


if __name__ == "__main__":
    main()
