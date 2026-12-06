#!/usr/bin/env bash
# Start ONE Ollama server for the whole experiment (same settings as port/run_dev3_full_seq.sh). Run once, before any condition.
set -e
systemctl stop ollama 2>/dev/null || true; pkill -x ollama 2>/dev/null || true; sleep 2
OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > /root/vtool/next/runs/ollama_serve.log 2>&1 &
for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
pgrep -x ollama | head -1 > /root/vtool/next/runs/server.pid
{ date; echo "pid $(cat /root/vtool/next/runs/server.pid)"; ollama --version; ollama show qwen2.5-7b-pinned | sed -n '1,25p'; cat /root/vtool/port/Modelfile;
  echo "OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 workers=1"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } > /root/vtool/next/runs/env.txt 2>&1
cat /root/vtool/next/runs/env.txt
