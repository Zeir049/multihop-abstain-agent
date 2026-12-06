#!/usr/bin/env bash
# Repeat check: each listed pair x P1FIX, D x 3 runs; one JSON line per run in demo/logs/repeat_<tag>.jsonl.
#   bash demo/repeat_check.sh <tag> <pair id> [<pair id> ...]
set -u
cd "${VTOOL_ROOT:-/root/vtool}"
PY=${PY:-/root/vtool/.venv-port/bin/python}
tag=$1; shift
mkdir -p demo/logs
out=demo/logs/repeat_$tag.jsonl
for rep in 1 2 3; do
  for pair in "$@"; do
    for cond in P1FIX D; do
      NO_COLOR=1 $PY demo/demo.py --pair "$pair" --cond "$cond" --json "$out" > "demo/logs/repeat_${tag}_${pair}_${cond}_r$rep.txt" || echo "FAILED $pair $cond r$rep"
    done
  done
done
$PY - "$out" <<'EOF'
import json, sys, collections
g = collections.defaultdict(list)
for r in map(json.loads, open(sys.argv[1], encoding="utf-8")):
    g[(r["pair"], r["cond"])].append(r)
for (p, c), rs in sorted(g.items()):
    same = len({json.dumps(r["preds"]) for r in rs}) == 1
    print(f"{p:28s} {c:6s} runs={len(rs)} same={same} preds={rs[0]['preds']} ok={rs[0]['ok']} "
          f"secs={[sum(r['secs']) for r in rs]}")
EOF
