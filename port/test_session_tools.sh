#!/usr/bin/env bash
# Non-LLM checks of the Colab session tools (the dev3 ablation run is using Ollama, so nothing here calls the model).
cd /root/vtool/port
PY=/root/vtool/.venv-port/bin/python
MODEL=qwen2.5-7b-pinned
mkdir -p ref
# local environment record, same format as run_session.sh writes on Colab
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; ollama --version;
  ollama list | grep -E "^($MODEL|qwen2.5:7b-instruct-q4_K_M)"; ollama show $MODEL --modelfile | grep -E "^(FROM|PARAMETER)"; } > ref/local_session_env.txt 2>&1
cat ref/local_session_env.txt
echo "== build_orders on dev3 (o0 must equal the input)"
$PY build_orders.py /root/vtool/dev3 /root/vtool/port/checks/dev3_orders
cmp /root/vtool/dev3/items.jsonl checks/dev3_orders/o0/items.jsonl && echo "o0 items identical to input"
$PY - <<'EOF'
import json
a = [json.loads(l) for l in open("/root/vtool/dev3/pools.jsonl")]
b = [json.loads(l) for l in open("/root/vtool/port/checks/dev3_orders/o41/pools.jsonl")]
same_set = all(sorted(p["paragraph_text"] for p in x["paragraphs"]) == sorted(p["paragraph_text"] for p in y["paragraphs"]) for x, y in zip(a, b))
moved = sum(x["paragraphs"][i]["paragraph_text"] != y["paragraphs"][i]["paragraph_text"] for x, y in zip(a, b) for i in range(len(x["paragraphs"])))
print("o41: same paragraphs per pool", same_set, "| positions changed", moved)
EOF
echo "== session_check (signed D run vs itself and vs the earlier full run)"
$PY session_check.py test runs/dev3_p20_sig_D.jsonl runs/dev3_p20_sig_D.jsonl ref/local_session_env.txt ref/local_session_env.txt
$PY session_check.py test runs/dev3_p20_sig_D.jsonl runs/dev3full_local_D.jsonl ref/local_session_env.txt
rm -f runs/session_check_stest.json
echo "== freeze (adds the session tools) and verify"
$PY freeze.py | tail -1
$PY freeze.py --verify /root/vtool/docs/freeze_2026-11-29.json
echo "== bundle and notebook"
bash make_bundle.sh
$PY colab/make_notebook.py
unzip -l colab/vtool_port_bundle.zip | awk '{print $4}' | grep -E "^(port|agent|react|dev2|eval|docs|dev3)/" | tr '\n' ' '; echo
