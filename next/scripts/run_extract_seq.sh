#!/usr/bin/env bash
# E0 -> E1 -> E2 -> E0rep on dev4, sequential, on the ONE server started by start_server.sh (never restarted here).
# Resumable (finished items are skipped). Stops if the server process changed.
cd /root/vtool/next
PY=/root/vtool/.venv-port/bin/python
PID=$(cat runs/server.pid)
for RUN in E0:E0 E1:E1 E2:E2 E0:E0rep; do
  C=${RUN%%:*}; N=${RUN##*:}
  NOW=$(pgrep -x ollama | head -1)
  if [ "$NOW" != "$PID" ]; then echo "SERVER CHANGED ($PID -> $NOW): stopping before $N" | tee -a runs/STOPPED.txt; exit 1; fi
  CMP=""; [ "$N" = "E0rep" ] && CMP="--compare runs/dev4_E0.jsonl"
  echo "== $(date) start $N (server pid $PID)" | tee -a runs/progress.log
  $PY run_next.py /root/vtool/next/dev4 --cond $C --backend ollama --model qwen2.5-7b-pinned --workers 1 \
      --out runs/dev4_${N}.jsonl $CMP 2>runs/dev4_${N}.err | tee runs/dev4_${N}.log
  rc=${PIPESTATUS[0]}
  echo "== $(date) end $N rc=$rc" | tee -a runs/progress.log
  [ "$rc" = "0" ] || { echo "run $N failed rc=$rc" | tee -a runs/STOPPED.txt; exit 1; }
done
echo "== $(date) ALL DONE server pid $(pgrep -x ollama | head -1)" | tee -a runs/progress.log
