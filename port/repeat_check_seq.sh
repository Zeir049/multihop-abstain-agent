#!/usr/bin/env bash
# Is the Ollama run-to-run difference caused by concurrent requests? Same setup, one request at a time (--workers 1), twice.
cd /root/vtool/port
TAG=${TAG:-local}   # the parallel (--workers 4) run to compare with: runs/dev3_p20_${TAG}_{C}.jsonl
export TAG
for C in P1 D; do
  for R in a b; do
    /root/vtool/.venv-port/bin/python run_port.py /root/vtool/dev3 --cond $C --model qwen2.5-7b-pinned --pairs 20 --workers 1 \
      --out runs/dev3_p20_seq${R}_${C}.jsonl 2>/dev/null > runs/dev3_p20_seq${R}_${C}.log
  done
  python3 - "$C" <<'EOF'
import json, os, sys
c = sys.argv[1]
load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p))}
a, b, par = load(f"runs/dev3_p20_seqa_{c}.jsonl"), load(f"runs/dev3_p20_seqb_{c}.jsonl"), load(f"runs/dev3_p20_{os.environ['TAG']}_{c}.jsonl")
same = lambda x, y, f: sum(x[k][f] == y[k][f] for k in x)
print(c, "seq a vs seq b: pred", same(a, b, "pred"), "calls", same(a, b, "calls"), "| seq a vs parallel run: pred", same(a, par, "pred"),
      "| wall s/item seq", round(json.load(open(f"runs/dev3_p20_seqa_{c}_summary.json"))["cost"]["wall_s_per_item"], 2))
EOF
done
