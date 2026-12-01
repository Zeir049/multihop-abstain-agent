"""Plan-B preview: skip the zoom when the direct answer is already confident.

If direct margin >= t, answer with the direct answer (no tool call); otherwise use the
Native trajectory. Reports accuracy vs fraction of items that still call the tool.
"""

import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from headroom_analyze import auroc  # noqa: E402

recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
n = len(recs)
called = [r for r in recs if r["crop_only"]]
flip = [r["native"]["pred"] != r["direct"]["pred"] for r in called]
helpful = [r["native"]["correct"] and r["direct"]["pred"] != r["gt"] for r in called]
m = [r["direct"]["margin"] for r in called]
print(f"AUROC of (1 - direct margin) for 'zoom changes the answer': {auroc([-x for x in m], flip):.3f}")
print(f"AUROC of (1 - direct margin) for 'zoom fixes the answer'  : {auroc([-x for x in m], helpful):.3f}")
print(f"\n{'t':>6} {'acc':>6} {'call rate':>9} {'tokens/item':>11}")
for t in [1.01, 0.999, 0.99, 0.98, 0.95, 0.9, 0.8, 0.7, 0.5, 0.0]:
    right = calls = toks = 0
    for r in recs:
        if r["direct"]["margin"] >= t:
            right += r["direct"]["pred"] == r["gt"]
            toks += r["direct"]["prompt_tokens"]
        else:
            right += r["native"]["correct"]
            calls += bool(r["crop_only"])
            toks += r["direct"]["prompt_tokens"] + r["native"]["prompt_tokens"] + r["native"]["gen_tokens"]
    label = "native" if t > 1 else f"{t:.3f}"
    print(f"{label:>6} {right / n:6.3f} {calls / n:9.3f} {toks / n:11.0f}")
