#!/usr/bin/env bash
# Session 3 server (confirm_plan §2): one new Ollama server instance for the E2 recheck on dev4 and all four conf1
# conditions. Writes runs/server_s3.pid and runs/env_s3.txt. Does nothing if runs/server_s3.pid exists and that
# process is still the running ollama.
set -u
cd /root/vtool/next
MODEL=qwen2.5-7b-pinned
if [ -f runs/server_s3.pid ] && [ "$(pgrep -x ollama | head -1)" = "$(cat runs/server_s3.pid)" ]; then
  echo "session 3 server already running pid $(cat runs/server_s3.pid)"; exit 0
fi
[ -f runs/server_s3.pid ] && { echo "STOP: runs/server_s3.pid exists but that server is gone; record session 4 in the plan first"; exit 1; }
systemctl stop ollama 2>/dev/null || true; pkill -x ollama 2>/dev/null || true; sleep 2
OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > runs/ollama_serve_s3.log 2>&1 &
for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
pgrep -x ollama | head -1 > runs/server_s3.pid
{ date; echo "pid $(cat runs/server_s3.pid)"; ollama --version; ollama show $MODEL | sed -n '1,25p'; cat /root/vtool/port/Modelfile;
  echo "OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 workers=1"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } > runs/env_s3.txt 2>&1
echo "== $(date) session 3 server started pid $(cat runs/server_s3.pid)" | tee -a runs/progress.log
