"""Technical check of evaluation-set runs (session_rules_2026-11-30.md §8). Never prints accuracy fields.
Checks per condition x order: item count, single expected signature, context (over 8192, reported < counted),
s/item and peak device VRAM (recorded only). Also: session-check results, truncation-rule lines, bundle shas.
Usage: python check_eval.py <runs dir> [<session log glob pattern>]"""
import glob
import json
import os
import re
import sys

SIG = {"ABSTAIN": "55de1175c96db383", "P0": "39800b5ffc2b7ddd", "P1": "188534f4ad303665", "P1FIX": "50aba2909e0245f4",
       "SOFTFIX": "4d6ca2c98f08b892", "D": "3f2d605d87ac0be8", "DNOQENT": "fddff43443d54213",
       "DNOEARLY": "639a69fddd573bdc", "A": "1ec77bc87d464877"}
BUNDLES = {"8969c7f4a4473587645327954d55ec038c20a8cd4df7685dc06777e21bd437c4": "code bundle (ok)",
           "9a50bcda877a4e4d2c3ae37cb6fc4ae46551b8419db52e2b96c8c93bb5797df6": "eval-set bundle (ok)"}
N_PER_ORDER = 150
R = sys.argv[1]
bad = []

print("== runs (condition x order)")
for C in SIG:
    for O in ("o0", "o41", "o42"):
        f = f"{R}/eval_{O}_{C}.jsonl"
        if not os.path.exists(f):
            continue
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        sigs = set()
        tf = f"{R}/eval_{O}_{C}_trace.jsonl"
        if os.path.exists(tf):
            sigs = {json.loads(l).get("sig") for l in open(tf, encoding="utf-8")} - {None}
        s = json.load(open(f"{R}/eval_{O}_{C}_summary.json"))
        sigs.add(s.get("signature_id"))
        cx = s["context"]
        over = cx.get("items_over_limit", 0)
        rlc = cx.get("calls_reported_lt_counted", 0)
        n = len({(r["id"], r["answerable"]) for r in recs})
        lat = sum(float(r.get("latency_s") or 0) for r in recs) / max(1, len(recs))
        ok = n == N_PER_ORDER and sigs == {SIG[C]} and over == 0 and rlc == 0
        if not ok:
            bad.append(f"{C} {O}")
        print(f"{C:9s} {O:4s} items {n:3d} | sig {','.join(sorted(map(str, sigs)))} | over8192 {over} | reported<counted {rlc} "
              f"| max_in {cx.get('max_input_counted')} | s/item {lat:.2f} | peak device VRAM {s.get('peak_vram_gb', 0):.2f}GB "
              f"| resumed_from {s.get('resumed_from', 0)} | {'OK' if ok else 'CHECK'}")

print("== session checks")
for f in sorted(glob.glob(f"{R}/session_check_s*.json")):
    if f.endswith("_summary.json"):
        continue
    j = json.load(open(f))
    print(f"session {j['session']}: same pred {j['same_pred']}/{j['n']} (>=36 pass, <30 stop) -> "
          f"{'PASS' if j['pass'] else ('STOP' if j['stop'] else 'MARKED')}")
    if j.get("stop"):
        bad.append(f"session check {j['session']}")

print("== truncation rule and stop lines in session logs")
for f in sorted(glob.glob(sys.argv[2] if len(sys.argv) > 2 else f"{R}/*session_s*.log")):
    for l in open(f, encoding="utf-8", errors="replace"):
        if re.search(r"truncation rule|STOP|CHANGED|SESSION_DONE", l):
            print(f"{os.path.basename(f)}: {l.rstrip()[:160]}")
            if "STOP" in l or "CHANGED" in l:
                bad.append(f"{os.path.basename(f)}: {l.strip()[:60]}")

print("== bundle shas")
for f in sorted(glob.glob(f"{R}/bundle_sha_s*.txt")):
    for l in open(f):
        h = l.split()[0] if l.strip() else ""
        print(f"{os.path.basename(f)}: {h[:16]}... {BUNDLES.get(h, 'UNEXPECTED')}")
        if h and h not in BUNDLES:
            bad.append(f"bundle sha {h[:16]}")

for f in sorted(glob.glob(f"{R}/ollama_ps*.txt")):
    print(os.path.basename(f), "|", " ".join(open(f).read().split()[-8:]))
print("RESULT:", "all technical checks passed" if not bad else f"CHECK: {bad}")
