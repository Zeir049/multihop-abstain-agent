#!/usr/bin/env bash
ps -eo pid,etime,cmd | grep -E "run_port|vllm serve|ollama serve" | grep -v grep | cut -c1-170
cd /root/vtool/port/runs
for f in o0_openai_P1FIX.jsonl o0_openai_SOFTFIX.jsonl dev3full_local_*.jsonl; do
  case $f in *_trace.jsonl|*_calls.jsonl) continue;; esac
  [ -f "$f" ] && echo "$f lines=$(wc -l < "$f") modified=$(date -r "$f" +%m-%d_%H:%M)"
done
ls *.log 2>/dev/null | grep -E "o0_openai_(P1FIX|SOFTFIX)|dev3full" | while read l; do echo "== $l"; tail -c 600 "$l"; echo; done
echo "== vllm log tail"; tail -3 /root/vtool/logs/vllm_serve.log
date
