#!/usr/bin/env bash
# Local OpenAI-compatible server with the same model/settings as the research runs (used only to check the port).
source /root/vtool/.venv/bin/activate
cd /root/vtool
nohup vllm serve /root/vtool/models/Qwen2.5-7B-Instruct-AWQ --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --seed 0 --port 8000 > logs/vllm_serve.log 2>&1 &
for i in $(seq 1 90); do
  if curl -s localhost:8000/v1/models > /dev/null; then echo up; exit 0; fi
  sleep 5
done
echo "server did not come up"; tail -20 logs/vllm_serve.log; exit 1
