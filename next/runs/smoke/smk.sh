cd /root/vtool/next/runs/smoke
python3 - <<'PY'
import json
keep=set()
for l in open('dev3_E0.jsonl'): r=json.loads(l); keep.add(r['id'])
with open('items_sub.jsonl','w') as f:
    for l in open('/root/vtool/dev3/items.jsonl'):
        if json.loads(l)['id'] in keep: f.write(l)
PY
cp dev3_E0.jsonl dev3_E0rep.jsonl; cp dev3_E0_trace.jsonl dev3_E0rep_trace.jsonl; cp dev3_E0_calls.jsonl dev3_E0rep_calls.jsonl; cp dev3_E0_summary.json dev3_E0rep_summary.json
XR=. XOUT=. XITEMS=items_sub.jsonl XPFX=dev3_ /root/vtool/.venv-port/bin/python /root/vtool/next/scripts/analyze_extract.py | head -150
