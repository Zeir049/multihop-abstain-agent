#!/usr/bin/env bash
# (Re)start Ollama with the same server env as the Colab notebook, pull the base model, build the pinned model, record versions.
#   KEEP_SERVER=1  -> do not restart (the notebook starts `ollama serve` itself with the same env)
#   TAG=colab|local -> name of the environment record
set -e
TAG=${TAG:-local}
if [ "${KEEP_SERVER:-0}" != "1" ]; then
  systemctl stop ollama 2>/dev/null || true
  pkill -x ollama 2>/dev/null || true
  sleep 2
  mkdir -p /root/vtool/logs
  OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > /root/vtool/logs/ollama_serve.log 2>&1 &
fi
for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama create qwen2.5-7b-pinned -f /root/vtool/port/Modelfile
mkdir -p /root/vtool/port/runs
{
  echo "ollama_version: $(ollama --version)"
  echo "--- ollama list"; ollama list
  echo "--- ollama show qwen2.5-7b-pinned"; ollama show qwen2.5-7b-pinned
  echo "--- Modelfile used"; cat /root/vtool/port/Modelfile
  echo "--- base model blob (GGUF)"; ollama show qwen2.5-7b-pinned --modelfile | grep '^FROM'
  echo "--- server env"; echo "OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192"
  echo "--- gpu"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
} > /root/vtool/port/runs/ollama_env_${TAG}.txt 2>&1
cat /root/vtool/port/runs/ollama_env_${TAG}.txt
