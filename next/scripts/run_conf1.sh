#!/usr/bin/env bash
# Confirmation run on the sealed conf1 (docs/confirm_plan.md, option A).
#   E0 -> E2 -> D -> P1FIX on ONE server instance (pid in runs/server_s3.pid), no restart. Outputs runs/conf1_<cond>*.
#   E0 vs E2 is judged (scripts/confirm_judge.py); D and P1FIX are report-only.
# Refuses to start unless: freeze verify passes, conf1 hashes match plan §2, confirm_plan.md matches its recorded sha256.
# Stops (no settings change) if the server process changes between conditions or a run fails.
set -u
cd /root/vtool/next
PY=/root/vtool/.venv-port/bin/python
MODEL=qwen2.5-7b-pinned
python3 /root/vtool/port/freeze.py --verify /root/vtool/docs/freeze_2026-11-30.json | grep -q "unchanged since freeze" \
  || { echo "STOP: freeze verify failed" | tee -a runs/STOPPED.txt; exit 1; }
echo "7e50611687c2c7c01e923f61fbcc5ae96c764fd641f61867cbcd6511b4639d25  conf1/items.jsonl
0f5386d0c61b0b941ff32d50fe88f433258eb72cedbebbab1259fe0e9c7016b3  conf1/pools.jsonl" | sha256sum -c --quiet \
  || { echo "STOP: conf1 hash mismatch" | tee -a runs/STOPPED.txt; exit 1; }
sha256sum -c --quiet docs/confirm_plan.sha256 || { echo "STOP: confirm_plan.md changed after sealing" | tee -a runs/STOPPED.txt; exit 1; }
PID=$(cat runs/server_s3.pid)
for N in E0 E2 D P1FIX; do
  NOW=$(pgrep -x ollama | head -1)
  if [ "$NOW" != "$PID" ]; then echo "SERVER CHANGED ($PID -> $NOW): stopping before conf1 $N" | tee -a runs/STOPPED.txt; exit 1; fi
  echo "== $(date) conf1 start $N (server pid $PID)" | tee -a runs/progress.log
  if [ "$N" = "P1FIX" ] || [ "$N" = "D" ]; then   # frozen runner, unchanged
    (cd /root/vtool/port && $PY run_port.py /root/vtool/next/conf1 --cond $N --backend ollama --model $MODEL --workers 1 \
        --out /root/vtool/next/runs/conf1_$N.jsonl) 2>runs/conf1_$N.err | tee runs/conf1_$N.log
  else
    $PY run_next.py /root/vtool/next/conf1 --cond $N --backend ollama --model $MODEL --workers 1 \
        --out runs/conf1_$N.jsonl 2>runs/conf1_$N.err | tee runs/conf1_$N.log
  fi
  rc=${PIPESTATUS[0]}
  echo "== $(date) conf1 end $N rc=$rc" | tee -a runs/progress.log
  [ "$rc" = "0" ] || { echo "conf1 run $N failed rc=$rc" | tee -a runs/STOPPED.txt; exit 1; }
done
echo "== $(date) CONF1 DONE server pid $(pgrep -x ollama | head -1)" | tee -a runs/progress.log
