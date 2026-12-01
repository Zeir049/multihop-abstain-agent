#!/usr/bin/env bash
# Environment of the three D runs (report only): server logs, restarts, GPU offload, versions, model digest.
cd /root/vtool
echo "== current"
ollama --version; ollama list | grep -E "qwen2.5"; ollama ps
for L in logs/ollama_serve_seq.log logs/ollama_serve_abl.log; do
  echo "== $L"
  echo "server starts: $(grep -c 'Listening on' $L)"
  grep -o 'Listening on[^"]*' $L | head -3
  echo "ollama version lines:"; grep -o 'version=[0-9.]*' $L | sort | uniq -c | head
  echo "offload lines:"; grep -o 'offloaded [0-9]*/[0-9]* layers to GPU' $L | sort | uniq -c
  echo "model loads: $(grep -c 'llama_model_load\|starting llama server\|starting runner' $L)"
  echo "OOM: $(grep -ci 'out of memory' $L)  truncation: $(grep -c 'truncating input' $L)"
  echo "model blob:"; grep -o 'sha256-[0-9a-f]\{12\}' $L | sort | uniq -c | head -3
done
echo "== which run used which log (run file times)"
ls -l --time-style=+%m-%d_%H:%M port/runs/dev3full_local_D.jsonl port/runs/dev3full_local_D_rep.jsonl port/runs/dev3full_local_Dconfirm.jsonl port/runs/dev3full_local_A.jsonl | awk '{print $6, $7}'
head -c 300 port/runs/dev3full_local_env.txt | head -2
