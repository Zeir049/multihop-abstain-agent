#!/usr/bin/env bash
# Recompute summaries of finished runs (run files are complete; no LLM call is made because every item is already done).
cd /root/vtool/port
P=/root/vtool/.venv-port/bin/python
$P run_port.py /root/vtool/dev2/o0 --cond P1FIX --backend openai --out runs/o0_openai_P1FIX.jsonl --compare /root/vtool/agent/runs/dev2_o0/p1fix_text_strict.jsonl 2>&1 | tail -2 | tee runs/o0_openai_P1FIX.log
$P run_port.py /root/vtool/dev2/o0 --cond SOFTFIX --backend openai --out runs/o0_openai_SOFTFIX.jsonl --compare /root/vtool/agent/runs/dev2_o0/p1fix_text_soft.jsonl 2>&1 | tail -2 | tee runs/o0_openai_SOFTFIX.log
for C in ABSTAIN P1; do
  $P run_port.py /root/vtool/dev3 --cond $C --backend ollama --model qwen2.5-7b-pinned --workers 1 --out runs/dev3full_local_$C.jsonl 2>&1 | tail -2 | tee runs/dev3full_local_$C.log
done
