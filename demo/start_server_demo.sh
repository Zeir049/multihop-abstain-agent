#!/usr/bin/env bash
# Local demo server (as next/scripts/start_server_s3.sh): root Ollama so qwen2.5-7b-pinned is visible, sequential, ctx 8192.
# Logs and the environment record go to demo/logs/ (nothing is written under next/).
set -u
cd /root/vtool/demo
mkdir -p logs
MODEL=qwen2.5-7b-pinned
if curl -s localhost:11434/api/tags 2>/dev/null | grep -q "\"$MODEL"; then echo "server with $MODEL already running"; exit 0; fi
systemctl stop ollama 2>/dev/null || true; pkill -x ollama 2>/dev/null || true; sleep 2
OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > logs/ollama_serve_demo.log 2>&1 &
for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
{ date; echo "pid $(pgrep -x ollama | head -1)"; ollama --version; ollama show $MODEL | sed -n '1,25p';
  echo "OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } > logs/env_demo.txt 2>&1
cat logs/env_demo.txt
