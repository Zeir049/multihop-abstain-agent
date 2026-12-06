#!/usr/bin/env bash
# Session 2 (plan §9.5): the session-1 server (pid 364797) is gone after the PC shutdown, so every post-hoc condition is
# run again on ONE new server, together with E0 as the in-session reference for E2b:
#   E0 -> P1FIX -> D -> E2b   (outputs runs/dev4_s2_<cond>*, session-1 files are not touched)
# E0_s2 vs session-1 E0 also gives the cross-server difference. Resumable: re-run this script on the SAME server to
# continue; it refuses to continue if the server process changed (start a fresh session 3 instead, and record it).
# Usage: bash scripts/run_session2.sh            (starts the server only if runs/server_s2.pid is missing)
set -u
cd /root/vtool/next
PY=/root/vtool/.venv-port/bin/python
MODEL=qwen2.5-7b-pinned
if [ ! -f runs/server_s2.pid ]; then
  systemctl stop ollama 2>/dev/null || true; pkill -x ollama 2>/dev/null || true; sleep 2
  OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > runs/ollama_serve_s2.log 2>&1 &
  for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
  pgrep -x ollama | head -1 > runs/server_s2.pid
  { date; echo "pid $(cat runs/server_s2.pid)"; ollama --version; ollama show $MODEL | sed -n '1,25p'; cat /root/vtool/port/Modelfile;
    echo "OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 workers=1"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } > runs/env_s2.txt 2>&1
  echo "== $(date) session 2 server started pid $(cat runs/server_s2.pid)" | tee -a runs/progress.log
fi
PID=$(cat runs/server_s2.pid)
for N in E0 P1FIX D E2b; do
  NOW=$(pgrep -x ollama | head -1)
  if [ "$NOW" != "$PID" ]; then echo "SERVER CHANGED ($PID -> $NOW): stopping before $N" | tee -a runs/STOPPED.txt; exit 1; fi
  echo "== $(date) s2 start $N (server pid $PID)" | tee -a runs/progress.log
  if [ "$N" = "P1FIX" ] || [ "$N" = "D" ]; then   # frozen runner, unchanged
    (cd /root/vtool/port && $PY run_port.py /root/vtool/next/dev4 --cond $N --backend ollama --model $MODEL --workers 1 \
        --out /root/vtool/next/runs/dev4_s2_$N.jsonl) 2>runs/dev4_s2_$N.err | tee runs/dev4_s2_$N.log
  else
    CMP=""; [ "$N" = "E0" ] && CMP="--compare runs/dev4_E0.jsonl"   # cross-server check vs session-1 E0
    $PY run_next.py /root/vtool/next/dev4 --cond $N --backend ollama --model $MODEL --workers 1 \
        --out runs/dev4_s2_$N.jsonl $CMP 2>runs/dev4_s2_$N.err | tee runs/dev4_s2_$N.log
  fi
  rc=${PIPESTATUS[0]}
  echo "== $(date) s2 end $N rc=$rc" | tee -a runs/progress.log
  [ "$rc" = "0" ] || { echo "s2 run $N failed rc=$rc" | tee -a runs/STOPPED.txt; exit 1; }
done
echo "== $(date) SESSION 2 DONE server pid $(pgrep -x ollama | head -1)" | tee -a runs/progress.log
