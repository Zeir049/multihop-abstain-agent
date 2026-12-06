import json, glob
for f in sorted(glob.glob('/root/vtool/port/runs/dev3full_local_*_summary.json')):
    s = json.load(open(f))
    print(f.split('/')[-1], s['cond'], {k: round(v, 2) for k, v in s['cost'].items()}, s['metrics']['correct_total'], s.get('signature_id'))
