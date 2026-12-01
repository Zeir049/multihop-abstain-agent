import collections
import json
import sys

recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
cell = lambda r: "C" if r["orig_max_cov"] < 0.5 else "D/insufficient"
for pad in sorted({v["pad"] for r in recs for v in r["variants"]}):
    t = collections.defaultdict(lambda: [0, 0, 0, 0])
    for r in recs:
        v = next(x for x in r["variants"] if x["pad"] == pad)
        for key in ("all", cell(r), r["category"]):
            s = t[key]
            s[0] += 1
            s[1] += v["correct"]
            s[2] += v["crop_only_correct"]
            s[3] += v["pred"] == r["native_pred"]
    print(f"pad={pad}")
    for k, (n, inctx, co, same) in t.items():
        print(f"  {k:18s} n={n:2d}  in-context fixed {inctx:2d}  crop-only right {co:2d}  kept native answer {same:2d}")
print("\nsample post-crop responses (pad 0.25):")
for r in recs[:4] + recs[17:19]:
    v = r["variants"][0]
    print(f"  {r['doc_id']}: {v['final_response'][:220]!r}")
