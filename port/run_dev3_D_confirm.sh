#!/usr/bin/env bash
# D confirmation run on dev3 full with the frozen code (docs/d_confirm_prereg_2026-11-29.md). Resumable.
cd /root/vtool/port
PY=/root/vtool/.venv-port/bin/python
$PY freeze.py --verify /root/vtool/docs/freeze_2026-11-29.json || { echo "frozen files changed -- not running"; exit 1; }
MODEL=qwen2.5-7b-pinned
curl -s localhost:11434/api/version || { echo "ollama server not running"; exit 1; }
L0=$(grep -c "truncating input" /root/vtool/logs/ollama_serve_abl.log)
$PY run_port.py /root/vtool/dev3 --cond D --backend ollama --model $MODEL --workers 1 \
    --out runs/dev3full_local_Dconfirm.jsonl 2>&1 | grep -v "^resuming" | tail -1 | tee runs/dev3full_local_Dconfirm.log
L1=$(grep -c "truncating input" /root/vtool/logs/ollama_serve_abl.log)
echo "new truncation warnings: $((L1 - L0))"
$PY compare_D_confirm.py
echo ALL_DONE
