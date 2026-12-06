#!/usr/bin/env bash
# 실행 후 추가 (confirm_plan §6, plan §9.8): rerun E2 on dev4 on the session-3 server (runs/server_s3.pid, started by
# scripts/start_server_s3.sh) and compare predictions with the session-1 E2 (runs/dev4_E2.jsonl). Output runs/dev4_s3_E2*.
# The session-2 attempt was stopped at 81/600 (runs/aborted_2026-12-04_s2/), not used.
set -u
cd /root/vtool/next
PY=/root/vtool/.venv-port/bin/python
MODEL=qwen2.5-7b-pinned
PID=$(cat runs/server_s3.pid)
NOW=$(pgrep -x ollama | head -1)
if [ "$NOW" != "$PID" ]; then echo "SERVER CHANGED ($PID -> $NOW): not running E2 recheck" | tee -a runs/STOPPED.txt; exit 1; fi
echo "== $(date) s3 start E2 recheck (server pid $PID)" | tee -a runs/progress.log
$PY run_next.py /root/vtool/next/dev4 --cond E2 --backend ollama --model $MODEL --workers 1 \
    --out runs/dev4_s3_E2.jsonl --compare runs/dev4_E2.jsonl 2>runs/dev4_s3_E2.err | tee runs/dev4_s3_E2.log
rc=${PIPESTATUS[0]}
echo "== $(date) s3 end E2 recheck rc=$rc server pid $(pgrep -x ollama | head -1)" | tee -a runs/progress.log
exit $rc
