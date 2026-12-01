#!/usr/bin/env bash
# Local (WSL) stand-in for the Colab setup cell: install Ollama, start the server, build the pinned model.
set -e
command -v zstd >/dev/null || apt-get install -y zstd
command -v ollama >/dev/null || sh /root/ollama_install.sh
mkdir -p /root/vtool/logs
pgrep -x ollama >/dev/null || (OLLAMA_NUM_PARALLEL=4 nohup ollama serve > /root/vtool/logs/ollama_serve.log 2>&1 &)
for i in $(seq 1 30); do curl -s localhost:11434/api/version && break; sleep 2; done
echo
ollama --version
