"""Colab cross-session check (plan §1, fixed 2026-11-29): this session's D on dev3 first 20 pairs vs a reference run
(session 1: the local Ollama run; sessions 2 and 3: session 1's check run). Criterion fixed before any Colab run:
same pred >= 36/40 -> proceed; below -> record the environment difference, mark the session, proceed unchanged.
Added 2026-11-29 before any Colab run: below 30/40 -> stop (exit 2); a gap that large is a setup error, not noise.
Usage: python session_check.py <session> <this_run.jsonl> <reference_run.jsonl> <this_env.txt> [<reference_env.txt>]"""
import json
import sys

S, run, ref, env = sys.argv[1:5]
ref_env = sys.argv[5] if len(sys.argv) > 5 else None
L = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p, encoding="utf-8"))}  # noqa: E731
a, b = L(run), L(ref)
ks = sorted(set(a) & set(b))
same = sum(a[k]["pred"] == b[k]["pred"] for k in ks)
calls = sum(a[k]["calls"] == b[k]["calls"] for k in ks)
out = {"session": S, "run": run, "reference": ref, "n": len(ks), "same_pred": same, "same_calls": calls,
       "threshold_same_pred": 36, "stop_below": 30, "stop": same < 30, "pass": same >= 36 and len(ks) == 40,
       "differing_items": [list(k) for k in ks if a[k]["pred"] != b[k]["pred"]],
       "env": open(env, encoding="utf-8").read()}
if ref_env:
    e1, e2 = open(env, encoding="utf-8").read().splitlines(), open(ref_env, encoding="utf-8").read().splitlines()
    out["env_lines_differing"] = [l for l in e1 if l not in e2] + [f"(reference) {l}" for l in e2 if l not in e1]
json.dump(out, open(f"/root/vtool/port/runs/session_check_s{S}.json", "w"), indent=1, ensure_ascii=False)
print(f"session {S}: same pred {same}/{len(ks)}, same calls {calls}/{len(ks)} -> "
      f"{'PASS' if out['pass'] else 'BELOW 36/40: mark this session and proceed unchanged (plan §1)'}")
if ref_env:
    print("environment lines that differ:", out["env_lines_differing"] or "none")
if same < 30:
    print(f"STOP: same pred {same}/{len(ks)} < 30/40 -- a setup difference, not noise. Do not run the conditions; report the environment lines above.")
    sys.exit(2)
