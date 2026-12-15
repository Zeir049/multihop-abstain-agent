"""Environment check for the A2 T4 sessions (next/docs/a2_t4_plan.md section 5). Reads only; changes nothing.
Usage: python env_check_a2.py <session_label> <mode conf1|dry> <out.json>
Stops (exit 2) on: GPU not Tesla T4 (mode conf1 only), Ollama version != 0.40.18, GGUF layer != A2.json,
code hash mismatch (A2.json sha256_own / sha256_frozen_deps / freeze manifest). Records only: model manifest sha256.
verify_baseline.py is also run and its output kept verbatim."""
import hashlib
import json
import subprocess
import sys

ROOT = "/root/vtool"
S, MODE, OUT = sys.argv[1:4]
A2 = json.load(open(f"{ROOT}/next/baselines/A2.json", encoding="utf-8"))
OLLAMA_VERSION = "0.40.18"


def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip(), r.returncode


def sha_file(p):
    try:
        return hashlib.sha256(open(p if p.startswith("/") else f"{ROOT}/{p}", "rb").read()).hexdigest()
    except FileNotFoundError:
        return None


gpu, _ = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
ver, _ = sh("ollama --version")
vb_out, vb_rc = sh(f"{sys.executable} {ROOT}/next/scripts/verify_baseline.py")
modelfile, _ = sh(f"ollama show {A2['model']['name']} --modelfile")
from_line = next((l for l in modelfile.splitlines() if l.startswith("FROM")), "")

man_path = f"{A2['model']['store']}/manifests-v2/ollama.com/library/{A2['model']['name']}/latest"
try:
    man = json.load(open(man_path))
    layers = {l["mediaType"].rsplit(".", 1)[-1]: l["digest"] for l in man["layers"]}
except (FileNotFoundError, ValueError, KeyError):
    man, layers = None, {}

code_bad = [p for g in ("sha256_own", "sha256_frozen_deps") for p, h in A2[g].items() if sha_file(p) != h]
if sha_file(A2["freeze_manifest"]["path"]) != A2["freeze_manifest"]["sha256"]:
    code_bad.append(A2["freeze_manifest"]["path"])
gguf_want = A2["model"]["gguf_layer"]
checks = {
    "gpu_is_t4": "Tesla T4" in gpu,
    "ollama_version_ok": OLLAMA_VERSION in ver,
    "gguf_layer_ok": layers.get("model") == gguf_want and gguf_want.split(":")[1] in from_line,
    "params_layer_ok": layers.get("params") == A2["model"]["params_layer"],
    "code_hashes_ok": not code_bad,
    "manifest_sha_ok": sha_file(man_path) == A2["model"]["manifest_sha256"],
}
stop_keys = ["ollama_version_ok", "gguf_layer_ok", "code_hashes_ok"] + (["gpu_is_t4"] if MODE == "conf1" else [])
stop = [k for k in stop_keys if not checks[k]]
out = {"session": S, "mode": MODE, "gpu": gpu, "ollama_version": ver, "modelfile_from": from_line,
       "manifest_path": man_path, "manifest_sha256": sha_file(man_path), "layers": layers,
       "code_hash_mismatch": code_bad, "verify_baseline_output": vb_out, "verify_baseline_rc": vb_rc,
       "checks": checks, "stop_on": stop_keys, "stop": stop,
       "record_only_mismatch": [k for k in checks if not checks[k] and k not in stop_keys]}
json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"env check {S} ({MODE}): gpu '{gpu}', {ver}, gguf {layers.get('model', 'none')[:19]}..., verify_baseline: {vb_out}")
print("checks:", json.dumps(checks))
if out["record_only_mismatch"]:
    print("RECORD (not a stop):", out["record_only_mismatch"])
if stop:
    print("STOP: environment differs from the plan:", stop, "-- not running. Report as is; do not change settings.")
    sys.exit(2)
print("env check OK")
