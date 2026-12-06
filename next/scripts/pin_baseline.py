"""Pin the post-submission baseline design "A2" (= A + E2 extraction) by code hashes. Writes next/baselines/A2.json once;
refuses to overwrite. Verify later with scripts/verify_baseline.py. The course design M(D) and the frozen files
(docs/freeze_2026-11-30.json) are not changed; A2 only references them."""
import hashlib
import json
import os
import sys
import time

ROOT = "/root/vtool"
OUT = f"{ROOT}/next/baselines/A2.json"
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists; not overwriting")


def sha(p):
    return hashlib.sha256(open(f"{ROOT}/{p}", "rb").read()).hexdigest()


# own code (not in the freeze list): pinned here
OWN = ["next/m_graph_x.py", "next/run_next.py"]
# frozen dependencies actually imported by the two files above (resolved module paths), plus the Modelfile
FROZEN_DEPS = ["agent/common.py", "agent/m_proto.py", "port/signature.py", "port/backend.py", "eval/scoring_v2.py",
               "eval/scoring.py", "port/Modelfile"]
freeze = json.load(open(f"{ROOT}/docs/freeze_2026-11-30.json"))["sha256"]
for p in FROZEN_DEPS:
    assert freeze[p] == sha(p), f"frozen dependency changed: {p}"

MODEL_DIR = "/root/.ollama/models"
man_path = f"{MODEL_DIR}/manifests-v2/ollama.com/library/qwen2.5-7b-pinned/latest"
man = json.load(open(man_path))
manifest = {
    "name": "A2",
    "definition": "A (D + CoT reader, question-entity skip, early abstain, final check) with the E2 extraction: "
                  "no quote, JSON {para_idx, answer}, check 'answer appears in the paragraph', max 48 tokens, 1 retry",
    "status": "post-submission baseline, adopted 2026-12-05 by user decision after conf1 confirmation (확증 통과)",
    "scope": "after the course submission only. The course design M(D) and all frozen files stay as they are.",
    "pinned_at": time.strftime("%Y-%m-%d %H:%M:%S KST"),
    "run": {"entry": "next/run_next.py <split_dir> --cond E2 --backend ollama --model qwen2.5-7b-pinned --workers 1",
            "cond_alias": "A2 == run_next.py --cond E2 (the runner is not edited, so its hash stays pinned)",
            "num_ctx": 8192, "temperature": 0, "seed": 0, "repeat_penalty": 1.0,
            "server": "ollama 0.40.18, OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192, run as root so that the model "
                      "store /root/.ollama/models is used (the systemd service runs as user 'ollama' and does not see "
                      "qwen2.5-7b-pinned); see next/scripts/start_server_s3.sh",
            "python": "/root/vtool/.venv-port/bin/python"},
    "signature_id": "11fc3992c72a5b55",
    "signature": {"graph": "m_graph", "qent": True, "early": True, "reader_node": "cot_reader", "extract_mode": "noquote",
                  "extract_max": 48, "prompt_sha": {"plan": "cd03651ebd37a6ee", "extract": "638848e72f132263",
                                                    "reader": "ae5e84d66ab01fa3"}},
    "sha256_own": {p: sha(p) for p in OWN},
    "sha256_frozen_deps": {p: freeze[p] for p in FROZEN_DEPS},
    "freeze_manifest": {"path": "docs/freeze_2026-11-30.json", "sha256": sha("docs/freeze_2026-11-30.json")},
    "model": {"name": "qwen2.5-7b-pinned", "store": MODEL_DIR,
              "manifest_sha256": hashlib.sha256(open(man_path, "rb").read()).hexdigest(),
              "gguf_layer": [l["digest"] for l in man["layers"] if l["mediaType"].endswith("image.model")][0],
              "params_layer": [l["digest"] for l in man["layers"] if l["mediaType"].endswith("image.params")][0],
              "quantization": "Q4_K_M"},
    "evidence": {"dev4": "next/docs/extract_short_results.md (E2 sections 1-6)",
                 "conf1": "next/docs/confirm_results.md, next/docs/conf1/confirm_judgment.json",
                 "plan": "next/docs/extract_short_plan.md, next/docs/confirm_plan.md (sha256 in docs/confirm_plan.sha256)",
                 "cross_server": "E2 identical 600/600 on dev4 across servers (session 1 vs session 3)"},
    "known_defects": ["false abstain +6 vs E0 on both dev4 and conf1 (intervals include 0)",
                      "48-token truncation: ~84 extract calls per 600 items are cut while copying a whole sentence",
                      "JSON parse failure -> NONE with no retry (frozen behaviour, also in E0)",
                      "time measured only locally (RTX 3060, Ollama); not measured on Colab T4"],
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(manifest, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(manifest, ensure_ascii=False, indent=1))
