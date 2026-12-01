"""Builds colab_session.ipynb: one notebook for every Colab session (plan §1, frozen 2026-11-29).
Set SESSION ("trial", "1", "2", "3") and MODE ("trial" / "eval") in cell 1. Run "trial" once before the evaluation set."""
import json

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})


md("""
# Colab T4 + Ollama: one session of the official runs (plan `docs/eval_analysis_plan.md` §1, §3, §7)
- **First**, run once with `SESSION="trial"`, `MODE="trial"`: every condition on dev3 first 5 pairs plus the session check.
  No evaluation set is needed. This measures T4 speed and memory and checks the whole path.
- **Then** run five sessions with `MODE="eval"`, each on a fresh runtime, **in this order: 1 -> 2a -> 3a -> 3b -> 2b**
  (split 2026-11-30 after the T4 trial; only the grouping changed).
  - Session 1: ABSTAIN, P0, P1-fix, D (the main comparison)
  - Session 2a: frozen P1, soft P1-fix
  - Session 3a: D - early abstain
  - Session 3b: A
  - Session 2b: D - question-entity exclusion
  - D - final check is computed from D's trace and has no run.
- **Every session starts with the session check.** D runs on dev3 first 20 pairs and is compared with the reference: the local run for session 1, session 1's check for the other sessions. Below 36/40 the session is marked and runs on unchanged; below 30/40 it stops.
- **Truncation rule:** the only allowed server truncation line is the deliberate probe in cell 7 (`prompt=12541`), one per probe run, before the session. Anything else stops.
- **If the runtime disconnects** (rules in `docs/session_rules_2026-11-30.md`):
  - files in /root/vtool still there (kernel restart only): run every cell again from cell 1; finished items are skipped.
  - files gone (new machine): start the session from scratch; nothing from the lost machine is used.
- **Nothing may be tuned.** The freeze check stops the run if any frozen file changed.
- Runtime: **GPU (T4)**.
""")
code("""
# 1. Session settings
SESSION = "trial"   # "trial", "1", "2a", "3a", "3b", "2b" (run in this order)
MODE = "trial"      # "trial" (dev3 only) or "eval" (needs the evaluation-set bundle in cell 3)
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
""")
code("""
# 2. Code, dev3 data, reference runs -> /root/vtool  (upload vtool_port_bundle.zip)
from google.colab import files
up = files.upload()
!mkdir -p /root/vtool && cd /root/vtool && unzip -o -q /content/vtool_port_bundle.zip && mkdir -p /root/vtool/port/runs && sha256sum /content/vtool_port_bundle.zip | tee -a /root/vtool/port/runs/bundle_sha_s{SESSION}.txt
!cd /root/vtool && test -z "$(ls eval 2>/dev/null | grep eval_set)" && echo "bundle has no evaluation set (as intended)"
""")
code("""
# 3. MODE="eval" only: upload vtool_eval_set.zip and build the three paragraph orders (prints counts and hashes only)
#    Sessions 2a, 3a, 3b, 2b also need session_check_s1_D.jsonl and session_env_s1.txt from session 1's results.
if MODE == "eval":
    up = files.upload()
    !cd /root/vtool && unzip -o -q /content/vtool_eval_set.zip && sha256sum /content/vtool_eval_set.zip | tee -a /root/vtool/port/runs/bundle_sha_s{SESSION}.txt
    !cd /root/vtool/port && python build_orders.py /root/vtool/eval/eval_set /root/vtool/eval/orders
    if SESSION != "1":
        up = files.upload()   # session_check_s1_D.jsonl, session_env_s1.txt
""")
code("""
# 4. Python packages (same versions as the local port environment)
!pip -q install langgraph==1.2.23 rank_bm25==0.2.2
!pip list 2>/dev/null | grep -i -E "^(langgraph|rank.bm25|transformers|requests) "
""")
code("""
# 5. Ollama, pinned to the locally checked version
!apt-get -qq install -y zstd > /dev/null
!curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.40.18 sh 2>&1 | tail -3
!ollama --version
""")
code("""
# 6. Server (sequential, context 8192), then pull and create the pinned model and record versions
import os, subprocess, time
env = dict(os.environ, OLLAMA_NUM_PARALLEL="1", OLLAMA_CONTEXT_LENGTH="8192")
os.makedirs("/root/vtool/logs", exist_ok=True)
srv = subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/root/vtool/logs/ollama_serve.log", "a"), stderr=subprocess.STDOUT)
time.sleep(5)
!KEEP_SERVER=1 TAG=colab_s{SESSION} bash /root/vtool/port/ollama_setup_model.sh
""")
code("""
# 7. Context check: inputs of ~4k / ~6k / ~7.5k tokens must not be cut; one deliberately over the limit must be cut
#    The 900-paragraph probe (12,541 tokens) leaves one allowed truncation line in the server log (truncation rule).
#    (Python loop: a shell `$n` here kept IPython from filling in {SESSION} in the trial run.)
for n in (300, 430, 540, 900):
    !cd /root/vtool/port && mkdir -p runs && python ollama_probe.py overflow qwen2.5-7b-pinned {n} 2>/dev/null | tee -a runs/overflow_probe_s{SESSION}.txt | grep -E "counted|reported|response|truncating"
""")
code("""
# 8. The session: freeze check -> environment record -> session check -> this session's conditions (sequential)
#    resume points: item counts of every run file before this call (cost table drops the first item after each resume)
import time; ts = int(time.time())
!cd /root/vtool/port && mkdir -p runs && (wc -l runs/*.jsonl 2>/dev/null || true) > runs/resume_points_s{SESSION}_{ts}.txt
!cd /root/vtool/port && SESSION={SESSION} MODE={MODE} PY=python bash run_session.sh 2>&1 | tee -a runs/session_s{SESSION}.log
# memory record: the model must be 100% GPU (no CPU split); OOM lines in the server log
!ollama ps | tee /root/vtool/port/runs/ollama_ps_s{SESSION}.txt
!grep -c -i "out of memory" /root/vtool/logs/ollama_serve.log || true
""")
code("""
# 9. Cost table for this session (T4). Scores are not shown here.
import json, glob, pandas as pd
rows = []
for p in sorted(glob.glob("/root/vtool/port/runs/*_summary.json")):
    s = json.load(open(p)); c, cx = s["cost"], s["context"]
    rows.append([p.split("/")[-1].replace("_summary.json", ""), s["n_items"], round(c["mean_calls"], 2), round(c["mean_ptok"]),
                 round(c["mean_gtok"]), round(c["sum_latency_s"] / max(1, s["n_items"]), 2), cx["max_input_counted"],
                 cx["items_over_limit"], cx["calls_reported_lt_counted"], round(s["peak_vram_gb"], 2), s.get("signature_id")])
display(pd.DataFrame(rows, columns=["run", "items", "calls", "in_tok", "out_tok", "s/item", "max_in", "over_ctx",
                                    "reported<counted", "peak_VRAM_GB", "signature"]))
print(open(f"/root/vtool/port/runs/session_check_s{SESSION}.json").read()[:600])
""")
code("""
# 10. Download everything this session produced (keep it: sessions 2 and 3 need session 1's check files)
!cd /root/vtool && cp logs/ollama_serve.log port/runs/ollama_serve_s{SESSION}.log && zip -q -r /content/colab_results_s{SESSION}.zip port/runs
files.download(f"/content/colab_results_s{SESSION}.zip")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("/root/vtool/port/colab/colab_session.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote colab_session.ipynb with", len(cells), "cells")
