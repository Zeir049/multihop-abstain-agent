#!/usr/bin/env bash
pkill -f "run_dev3_full_seq.sh"; pkill -f "port_check_then_dev3.sh"; pkill -f "run_port.py"; sleep 2
pkill -x ollama; sleep 2
ps -eo pid,cmd | grep -E "run_port|ollama|run_dev3" | grep -v grep
wc -l /root/vtool/port/runs/dev3full_local_D_rep.jsonl
nvidia-smi --query-gpu=memory.used --format=csv,noheader
