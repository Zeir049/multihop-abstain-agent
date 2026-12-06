"""Power of the confirmation (non-inferiority) test, from dev4 per-pair differences. Report only; conf1 is not read.

Test (confirmation plan): variant non-inferior to E0 on overall correct items if the lower end of the two-sided 95%
pair-bootstrap interval of (variant - E0) is above -margin (= one-sided alpha 0.025).
Inputs: dev4 runs of E0 and each variant -> per-pair difference d_i in {-2..2} (sum over the two twins).
  * normal approximation: total diff over n pairs ~ N(n*mu, n*sd^2); power = Phi((n*mu + M) / (sqrt(n)*sd) - 1.96)
  * simulation: draw n pairs from the dev4 pair differences re-centred to the assumed true mean mu, compute the pair
    bootstrap lower bound (2000 resamples), count lower bound > -M. 1000 simulated sets per cell.
Scenarios for the true difference mu: 0 (as observed for E2) and -0.5%p (= -3 items per 600, as E1).
Sensitivity: discordance on a new set may be larger than on dev4 -> sd x1.5.
Usage: python power_confirm.py E2 [E2b ...]"""
import json
import os
import random
import statistics as st
import sys
from math import erf, sqrt

sys.path.insert(0, "/root/vtool/eval")
from scoring_v2 import score_item  # noqa: E402

R = "/root/vtool/next/runs"
by = {(i["id"], i["answerable"]): i for i in map(json.loads, open("/root/vtool/next/dev4/items.jsonl", encoding="utf-8"))}
ids = sorted({k[0] for k in by})
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))  # noqa: E731


def em(c):
    pr = {(r["id"], r["answerable"]): r["pred"] for r in map(json.loads, open(f"{R}/{os.environ.get('XPFX', 'dev4_')}{c}.jsonl", encoding="utf-8"))}
    return {k: score_item(pr[k], by[k])["em"] for k in by}


def normal_power(n, mu_pair, sd, margin):
    return Phi((n * mu_pair + margin) / (sqrt(n) * sd) - 1.959964)


def sim_power(d, n, mu_pair, margin, sims=1000, boots=2000, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    dc = np.array(d, dtype=float) - np.mean(d) + mu_pair      # re-centred to the assumed true mean
    ok = 0
    for _ in range(sims):
        s = rng.choice(dc, n)
        tot = s[rng.integers(0, n, (boots, n))].sum(axis=1)
        ok += np.sort(tot)[int(0.025 * boots) - 1] > -margin
    return ok / sims


def n_needed(mu_pair, sd, margin_pct, target):
    """smallest n pairs (step 50) whose normal-approx power >= target, margin in %p of 2n items."""
    for n in range(300, 5001, 50):
        if normal_power(n, mu_pair, sd, margin_pct / 100 * 2 * n) >= target:
            return n
    return None


out = {}
base = em("E0")
for c in sys.argv[1:] or ["E2"]:
    v = em(c)
    d = [(v[(i, True)] - base[(i, True)]) + (v[(i, False)] - base[(i, False)]) for i in ids]
    sd = st.pstdev(d)
    disc = sum(v[k] != base[k] for k in by)
    res = {"dev4_total_diff": sum(d), "dev4_discordant_items": disc, "pair_sd": sd,
           "pairs_nonzero": sum(x != 0 for x in d), "rows": []}
    # (n pairs, margin items) cells: current plan, option A (margin 12), option B (bigger set, margin 1%p)
    cells = [("현행: 300쌍, 6문항(1%p)", 300, 6), ("안 A: 300쌍, 12문항(2%p)", 300, 12),
             ("안 B: 600쌍, 12문항(1%p)", 600, 12), ("안 B: 900쌍, 18문항(1%p)", 900, 18),
             ("안 B: 1200쌍, 24문항(1%p)", 1200, 24), ("참고 A+B: 600쌍, 24문항(2%p)", 600, 24)]
    for label, n, M in cells:
        row = {"cell": label, "n_pairs": n, "margin_items": M}
        for mu_name, mu_pct in (("mu0", 0.0), ("mu-0.5pp", -0.5)):
            mu_pair = mu_pct / 100 * 2         # items per pair
            row[f"normal_{mu_name}"] = round(normal_power(n, mu_pair, sd, M), 3)
            row[f"normal_{mu_name}_sd1.5"] = round(normal_power(n, mu_pair, 1.5 * sd, M), 3)
            row[f"sim_{mu_name}"] = sim_power(d, n, mu_pair, M, sims=1000)
        res["rows"].append(row)
    res["n_pairs_for_80pct_at_1pp"] = {"mu0": n_needed(0, sd, 1, 0.8), "mu0_sd1.5": n_needed(0, 1.5 * sd, 1, 0.8),
                                       "mu-0.5pp": n_needed(-0.01, sd, 1, 0.8), "mu-0.5pp_sd1.5": n_needed(-0.01, 1.5 * sd, 1, 0.8)}
    res["n_pairs_for_90pct_at_1pp"] = {"mu0": n_needed(0, sd, 1, 0.9), "mu0_sd1.5": n_needed(0, 1.5 * sd, 1, 0.9)}
    out[c] = res
    print(c, json.dumps(res, ensure_ascii=False, indent=1))
json.dump(out, open("/root/vtool/next/docs/power_confirm.json", "w"), ensure_ascii=False, indent=1)
