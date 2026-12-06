#!/usr/bin/env bash
# What the backup video shows (run inside asciinema by demo/record_demo.sh; the model is warmed up before recording).
# Real runs, real time: nothing is pasted or sped up. The 3-second pauses between runs only give the audience time to read.
set -u
cd /root/vtool
PY=/root/vtool/.venv-port/bin/python
SUCC=$(sed -n 1p demo/pairs.txt)
FAIL=$(sed -n 4p demo/pairs.txt)
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
echo -e "\033[1m로컬 시연 $(date '+%Y-%m-%d %H:%M') · $gpu · Ollama $(ollama --version | awk '{print $NF}') · qwen2.5-7b-pinned\033[0m"
run() {
  echo -e "\033[33m\$ python demo/demo.py --pair $1 --cond $2\033[0m"
  $PY demo/demo.py --pair "$1" --cond "$2"
}
run "$SUCC" P1FIX; sleep 3
run "$SUCC" D;     sleep 3
run "$FAIL" D;     sleep 3
