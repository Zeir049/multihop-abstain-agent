"""Builds next/colab_a2/colab_a2.ipynb: one notebook for the three A2 T4 sessions (next/docs/a2_t4_plan.md).
Cells follow port/colab/make_notebook.py (not run, not edited): GPU check, bundle upload, packages, pinned Ollama,
server + port/ollama_setup_model.sh, overflow probe (port/ollama_probe.py), the session, cost table, download.
Added: after each condition its result files are zipped and downloaded at once."""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})


md("""
# A2 on Colab T4 + Ollama: one session of the reproduction run on conf1 (`next/docs/a2_t4_plan.md`)
- Post-hoc measurement of cost and accuracy. **No pass/fail, no design change.** conf1 is not the evaluation set.
- Three sessions, **each on a fresh runtime, in this order: 1 -> 2 -> 3** (never two at once on one account).
  - Session 1 (required): P1FIX -> E2 (= A2)   about 2 h 25 min
  - Session 2 (recommended): D                about 1 h 50 min
  - Session 3 (optional): E0 (= A)            about 2 h 15 min
- Upload in cell 2: `a2_t4_bundle.zip`. Sessions 2 and 3 also upload, in cell 3, `session_check_a2s1_D.jsonl` and
  `session_env_a2s1.txt` from session 1's results.
- **Every session starts with the session check** (D, dev3 first 20 pairs) against the local run (session 1) or session 1's
  check (sessions 2, 3). Below 36/40 it is marked and runs on; below 30/40 it stops.
- **Stops without running** if: the GPU is not a Tesla T4, Ollama is not 0.40.18, the GGUF layer differs from A2.json,
  a code hash differs, frozen files changed, the model is not 100% GPU. Nothing may be changed to get past a stop.
- **Truncation rule:** the only allowed server truncation line is the deliberate probe in cell 7 (`prompt=12541`).
  Any call with input + max output > 8192, or any truncation line after the session start, makes the session unusable.
- **If the runtime disconnects** (`docs/session_rules_2026-11-30.md` section 4):
  - files in /root/vtool still there (kernel restart only): run every cell again from cell 1; finished items are skipped.
  - files gone (new machine): start the session from scratch. Nothing from the lost machine is used, including the
    per-condition zips already downloaded (keep them as a record only).
- Runtime: **GPU (T4)**.
""")
code("""
# 1. Session settings and GPU check (must be a Tesla T4)
SESSION = "1"     # "1", "2", "3" (run in this order, each on a fresh runtime)
MODE = "conf1"
CONDS = {"1": ["P1FIX", "E2"], "2": ["D"], "3": ["E0"]}[SESSION]
import subprocess, time
_t0 = time.time()
_gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
print(time.strftime("%F %T %Z"), "|", _gpu, "| session", SESSION, CONDS)
if "Tesla T4" not in _gpu:
    raise SystemExit(f"STOP: GPU is '{_gpu}', not a Tesla T4. Do not run; change the runtime type or try later.")
""")
code("""
# 2. Code, conf1, dev3, reference runs -> /root/vtool  (upload a2_t4_bundle.zip)
from google.colab import files
up = files.upload()
!mkdir -p /root/vtool && cd /root/vtool && unzip -o -q /content/a2_t4_bundle.zip && mkdir -p /root/vtool/port/runs /root/vtool/next/runs_t4 && sha256sum /content/a2_t4_bundle.zip | tee -a /root/vtool/next/runs_t4/bundle_sha_a2s{SESSION}.txt
!cd /root/vtool && test -z "$(ls eval 2>/dev/null | grep -E 'eval_set|orders')" && echo "bundle has no evaluation set (as intended)"
""")
code("""
# 3. Sessions 2 and 3 only: upload session_check_a2s1_D.jsonl and session_env_a2s1.txt from session 1's results
if SESSION != "1":
    up = files.upload()
    !ls -la /content/session_check_a2s1_D.jsonl /content/session_env_a2s1.txt
""")
code("""
# 4. Python packages (same versions as the local port environment)
!pip -q install langgraph==1.2.23 rank_bm25==0.2.2
!pip list 2>/dev/null | grep -i -E "^(langgraph|rank.bm25|transformers|requests) " | tee /root/vtool/next/runs_t4/pip_a2s{SESSION}.txt
""")
code("""
# 5. Ollama, pinned to the locally checked version
!apt-get -qq install -y zstd > /dev/null
!curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.18 sh 2>&1 | tail -3
!ollama --version
""")
code("""
# 6. Server (sequential, context 8192), then pull and create the pinned model and record versions
import os
env = dict(os.environ, OLLAMA_NUM_PARALLEL="1", OLLAMA_CONTEXT_LENGTH="8192")
os.makedirs("/root/vtool/logs", exist_ok=True)
srv = subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/root/vtool/logs/ollama_serve.log", "a"), stderr=subprocess.STDOUT)
time.sleep(5)
!KEEP_SERVER=1 TAG=colab_a2s{SESSION} bash /root/vtool/port/ollama_setup_model.sh
!grep -E "^FROM" /root/vtool/port/runs/ollama_env_colab_a2s{SESSION}.txt
""")
code("""
# 7. Context check: inputs of ~4k / ~6k / ~7.5k tokens must not be cut; one deliberately over the limit must be cut
#    The 900-paragraph probe (12,541 tokens) leaves one allowed truncation line in the server log (truncation rule).
for n in (300, 430, 540, 900):
    !cd /root/vtool/port && python ollama_probe.py overflow qwen2.5-7b-pinned {n} 2>/dev/null | tee -a /root/vtool/next/runs_t4/overflow_probe_a2s{SESSION}.txt | grep -E "counted|reported|response|truncating"
""")
code("""
# 8. Before the conditions: freeze check -> conf1/plan hashes -> environment record + check -> truncation rule (start)
#    -> session check (D, dev3 first 20 pairs). Resume points: item counts of every run file before this call.
ts = int(time.time())
!cd /root/vtool/next && (wc -l runs_t4/*.jsonl 2>/dev/null || true) > runs_t4/resume_points_a2s{SESSION}_{ts}.txt
!cd /root/vtool/next && SESSION={SESSION} MODE={MODE} PHASE=pre PY=python bash colab_a2/run_a2_session.sh 2>&1 | tee -a runs_t4/session_a2s{SESSION}.log
if not os.path.exists(f"/root/vtool/next/runs_t4/pre_ok_a2s{SESSION}.txt"):
    raise SystemExit("STOP before the conditions (see the lines above). Do not change settings; download with cell 11 and report.")
""")
code("""
# 9. This session's conditions, one by one. After each condition its files are zipped and downloaded at once.
for C in CONDS:
    ts = int(time.time())
    !cd /root/vtool/next && (wc -l runs_t4/*.jsonl 2>/dev/null || true) > runs_t4/resume_points_a2s{SESSION}_{ts}.txt
    !cd /root/vtool/next && SESSION={SESSION} MODE={MODE} PHASE=cond COND={C} PY=python bash colab_a2/run_a2_session.sh 2>&1 | tee -a runs_t4/session_a2s{SESSION}.log
    !cd /root/vtool && cp logs/ollama_serve.log next/runs_t4/ollama_serve_a2s{SESSION}.log && zip -q -j /content/a2_t4_s{SESSION}_{C}.zip next/runs_t4/conf1_{C}* next/runs_t4/*a2s{SESSION}*
    files.download(f"/content/a2_t4_s{SESSION}_{C}.zip")
    if not os.path.exists(f"/root/vtool/next/runs_t4/cond_ok_a2s{SESSION}_{C}.txt"):
        raise SystemExit(f"STOP after {C} (see the lines above). Do not run further conditions; download with cell 11 and report.")
""")
code("""
# 10. End: truncation rule (end), memory record (the model must be 100% GPU; OOM lines in the server log)
!cd /root/vtool/next && SESSION={SESSION} MODE={MODE} PHASE=post PY=python bash colab_a2/run_a2_session.sh 2>&1 | tee -a runs_t4/session_a2s{SESSION}.log
!ollama ps | tee /root/vtool/next/runs_t4/ollama_ps_a2s{SESSION}_end.txt
!grep -c -i "out of memory" /root/vtool/logs/ollama_serve.log || true
!python /root/vtool/next/scripts/verify_baseline.py | tee /root/vtool/next/runs_t4/verify_baseline_a2s{SESSION}.txt
import json, glob, pandas as pd
rows = []
for p in sorted(glob.glob("/root/vtool/next/runs_t4/conf1_*_summary.json")):
    s = json.load(open(p)); c, cx = s["cost"], s["context"]
    rows.append([p.split("/")[-1].replace("_summary.json", ""), s["n_items"], round(c["mean_calls"], 2), round(c["mean_ptok"]),
                 round(c["mean_gtok"]), round(c["sum_latency_s"] / max(1, s["n_items"]), 2), round(c["sum_latency_s"] / 60, 1),
                 cx["max_input_plus_max_output"], cx["items_over_limit"], round(s["peak_vram_gb"], 2), s["resumed_from"], s.get("signature_id")])
display(pd.DataFrame(rows, columns=["run", "items", "calls", "in_tok", "out_tok", "s/item", "total_min", "max_in+out",
                                    "over_ctx", "peak_VRAM_GB", "resumed_from", "signature"]))
print(open(f"/root/vtool/port/runs/session_check_sa2s{SESSION}.json").read()[:600])  # session_check.py names it session_check_s<label>.json
print(f"cell 1 to here: {(time.time() - _t0) / 60:.1f} min")
""")
code("""
# 11. Download everything this session produced (keep it: sessions 2 and 3 need session 1's check files)
!cd /root/vtool && cp logs/ollama_serve.log next/runs_t4/ollama_serve_a2s{SESSION}.log && zip -q -r /content/a2_t4_results_s{SESSION}.zip next/runs_t4 port/runs
files.download(f"/content/a2_t4_results_s{SESSION}.zip")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("/root/vtool/next/colab_a2/colab_a2.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote colab_a2.ipynb with", len(cells), "cells")
