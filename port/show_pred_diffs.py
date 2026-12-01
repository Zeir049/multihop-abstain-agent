"""Print items whose pred differs between two run files."""
import json
import sys

load = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(p))}  # noqa: E731
a, b = load(sys.argv[1]), load(sys.argv[2])
for k in a:
    if a[k]["pred"] != b[k]["pred"] or a[k]["calls"] != b[k]["calls"]:
        print(k, repr(a[k]["pred"])[:80], "|", repr(b[k]["pred"])[:80], "| calls", a[k]["calls"], b[k]["calls"])
