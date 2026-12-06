"""Verify the pinned baseline A2 (next/baselines/A2.json): own code, frozen dependencies, freeze manifest, model files.
Exit 1 on any mismatch. Usage: python verify_baseline.py [path/to/A2.json]"""
import hashlib
import json
import sys

ROOT = "/root/vtool"
P = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/next/baselines/A2.json"
m = json.load(open(P, encoding="utf-8"))


def sha(p):
    return hashlib.sha256(open(p if p.startswith("/") else f"{ROOT}/{p}", "rb").read()).hexdigest()


bad = []
for group in ("sha256_own", "sha256_frozen_deps"):
    for p, h in m[group].items():
        if sha(p) != h:
            bad.append(p)
if sha(m["freeze_manifest"]["path"]) != m["freeze_manifest"]["sha256"]:
    bad.append(m["freeze_manifest"]["path"])
man = f"{m['model']['store']}/manifests-v2/ollama.com/library/{m['model']['name']}/latest"
if sha(man) != m["model"]["manifest_sha256"]:
    bad.append(man)
print(f"{m['name']}: " + ("OK, all pinned hashes match" if not bad else "MISMATCH " + ", ".join(bad)))
sys.exit(1 if bad else 0)
