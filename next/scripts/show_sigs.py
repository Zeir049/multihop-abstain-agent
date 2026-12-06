import json
import sys

for f in sys.argv[1:]:
    d = json.load(open(f))
    print(f, list(d.keys()))
    print({k: v for k, v in d.items() if "sig" in k or k in ("n", "items", "context")})
