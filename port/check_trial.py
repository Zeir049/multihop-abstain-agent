"""Check a downloaded Colab trial run against docs/colab_trial_criteria_2026-11-29.md (criteria fixed before the trial).
Usage: python check_trial.py <downloaded runs dir> [<serve log>]. Reports only; changes nothing."""
import json
import os
import sys

D = sys.argv[1]
LOG = sys.argv[2] if len(sys.argv) > 2 else None
SIG = {"ABSTAIN": "55de1175c96db383", "P0": "39800b5ffc2b7ddd", "P1": "188534f4ad303665", "P1FIX": "50aba2909e0245f4",
       "SOFTFIX": "4d6ca2c98f08b892", "D": "3f2d605d87ac0be8", "DNOQENT": "fddff43443d54213",
       "DNOEARLY": "639a69fddd573bdc", "A": "1ec77bc87d464877"}
LOCAL = "/root/vtool/port/runs/dev3full_local_"
L = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
stop = []
d_ratio = float("nan")

sc = json.load(open(os.path.join(D, "session_check_strial.json"), encoding="utf-8"))
print(f"5 session check: same pred {sc['same_pred']}/{sc['n']} (>= 36/40) -> {'PASS' if sc['pass'] else 'BELOW: mark and proceed'}")
for c, sig in SIG.items():
    sp = os.path.join(D, f"trial_dev3_p5_{c}_summary.json")
    if not os.path.exists(sp):
        stop.append(f"{c}: no summary"); continue
    s = json.load(open(sp, encoding="utf-8"))
    ids = s.get("signature_ids_in_trace") or []
    cx = s.get("context", {})
    n = s["n_items"]
    sec = s["cost"]["sum_latency_s"] / n if n else 0
    if not (s.get("signature_id") == sig and ids == [sig]):
        stop.append(f"{c}: signature {s.get('signature_id')} ids {ids}, local {sig}")
    if cx.get("items_over_limit") or cx.get("calls_reported_lt_counted"):
        stop.append(f"{c}: over 8192 {cx.get('items_over_limit')}, reported<counted {cx.get('calls_reported_lt_counted')}")
    same, ratio = "-", "-"
    lp = f"{LOCAL}{c}.jsonl"
    if c != "ABSTAIN" and os.path.exists(lp):
        a, b = L(os.path.join(D, f"trial_dev3_p5_{c}.jsonl")), L(lp)
        same = f"{sum(a[k]['pred'] == b[k]['pred'] for k in a)}/{len(a)}"
        loc = sum(float(b[k].get("latency_s") or 0) for k in a) / len(a)  # local time on the same items
        ratio = f"x{sec / loc:.2f}" if loc else "-"
        if c == "D":
            d_ratio = sec / loc
    print(f"{c:9s} n {n} | signature {'ok' if s.get('signature_id') == sig and ids == [sig] else 'DIFFERENT'} | "
          f"over8192 {cx.get('items_over_limit')} | s/item {sec:.2f} ({ratio} local) | peak device VRAM {s.get('peak_vram_gb', 0):.2f}GB | "
          f"same pred as local (record only) {same}")
if LOG:
    t = sum("truncating input" in l for l in open(LOG, encoding="utf-8", errors="replace"))
    print("server log truncation warnings", t)
    if t:
        stop.append(f"truncation warnings {t}")
    oom = sum("out of memory" in l.lower() for l in open(LOG, encoding="utf-8", errors="replace"))
    print("server log out-of-memory lines", oom)
    if oom:
        stop.append(f"out of memory {oom}")
ps = os.path.join(D, "ollama_ps_strial.txt")
if os.path.exists(ps):
    txt = open(ps, encoding="utf-8").read()
    print("ollama ps:", txt.strip().splitlines()[-1] if txt.strip() else "(empty: model unloaded)")
    if "100% GPU" not in txt:
        stop.append("ollama ps does not show 100% GPU")
else:
    stop.append("no ollama_ps_strial.txt")
print(f"7 D T4/local time on the same items x{d_ratio:.2f} (<= 1.5) -> "
      f"{'plan sessions as is' if d_ratio <= 1.5 else 'recompute session times; split by condition if needed (settings unchanged)'}")
print("item 1 (freeze check, bundle sha) is read from the notebook output (cells 2 and 8)")
print("STOP before the eval set, report first:" if stop else "no stop items", stop or "")
