#!/usr/bin/env bash
# Added after the run (plan §9): P1FIX and D (frozen port/run_port.py, unchanged) and E2b, on dev4, sequential,
# on the SAME server instance as E0..E0rep (pid in runs/server.pid). Stops if the server process changed.
cd /root/vtool/next
PY=/root/vtool/.venv-port/bin/python
PID=$(cat runs/server.pid)
for N in P1FIX D E2b; do
  NOW=$(pgrep -x ollama | head -1)
  if [ "$NOW" != "$PID" ]; then echo "SERVER CHANGED ($PID -> $NOW): stopping before $N" | tee -a runs/STOPPED.txt; exit 1; fi
  echo "== $(date) start $N (server pid $PID)" | tee -a runs/progress.log
  if [ "$N" = "E2b" ]; then
    $PY run_next.py /root/vtool/next/dev4 --cond E2b --backend ollama --model qwen2.5-7b-pinned --workers 1 \
        --out runs/dev4_E2b.jsonl 2>runs/dev4_E2b.err | tee runs/dev4_E2b.log
  else
    (cd /root/vtool/port && $PY run_port.py /root/vtool/next/dev4 --cond $N --backend ollama --model qwen2.5-7b-pinned --workers 1 \
        --out /root/vtool/next/runs/dev4_$N.jsonl) 2>runs/dev4_$N.err | tee runs/dev4_$N.log
  fi
  rc=${PIPESTATUS[0]}
  echo "== $(date) end $N rc=$rc" | tee -a runs/progress.log
  [ "$rc" = "0" ] || { echo "run $N failed rc=$rc" | tee -a runs/STOPPED.txt; exit 1; }
done
echo "== $(date) POSTHOC DONE server pid $(pgrep -x ollama | head -1)" | tee -a runs/progress.log
