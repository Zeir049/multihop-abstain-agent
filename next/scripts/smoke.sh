#!/usr/bin/env bash
# Smoke test on 2 pairs of dev3 (an already-used set), same server. Not part of the results.
cd /root/vtool/next; mkdir -p runs/smoke
for C in ${SMOKE_CONDS:-E0 E1 E2}; do
  /root/vtool/.venv-port/bin/python run_next.py /root/vtool/dev3 --cond $C --backend ollama --model qwen2.5-7b-pinned --workers 1 \
     --pairs 2 --fresh --out runs/smoke/dev3_$C.jsonl 2>runs/smoke/$C.err | tail -1 | cut -c1-500
  tail -2 runs/smoke/$C.err
done
python3 - <<'PY'
import json
for C in __import__("os").environ.get("SMOKE_CONDS","E0 E1 E2").split():
  for l in open(f'runs/smoke/dev3_{C}_trace.jsonl'):
    t=json.loads(l)
    for s in t['trace']['steps']:
      for a in s.get('x_attempts',[]): print(C, t['id'][:22], t['answerable'], s['n'], a['gtok'], a['parsed'], a.get('fmt'), a.get('quote_words'), repr(a['raw'][:140]))
PY
