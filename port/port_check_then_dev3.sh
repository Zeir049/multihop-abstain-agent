#!/usr/bin/env bash
# 1) LangGraph P1-fix / soft P1-fix vs offline AWQ runs on dev2 o0 (local vLLM server, same model)
# 2) stop vLLM, then dev3 full on Ollama, sequential (run_dev3_full_seq.sh)
cd /root/vtool/port
PY=/root/vtool/.venv-port/bin/python
bash serve_vllm.sh || exit 1
for C in P1FIX:p1fix_text_strict SOFTFIX:p1fix_text_soft; do
  $PY run_port.py /root/vtool/dev2/o0 --cond ${C%%:*} --backend openai --fresh --out runs/o0_openai_${C%%:*}.jsonl \
      --compare /root/vtool/agent/runs/dev2_o0/${C#*:}.jsonl 2>/dev/null | tee runs/o0_openai_${C%%:*}.log
done
kill $(pgrep -f "vllm serve /root/vtool/models") 2>/dev/null; sleep 10
bash run_dev3_full_seq.sh
