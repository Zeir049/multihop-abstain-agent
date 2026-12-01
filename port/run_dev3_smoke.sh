#!/usr/bin/env bash
# dev3 first 20 pair ids (sorted) x {ABSTAIN, P1 strict, D} on Ollama; scoring is part of run_port.py.
cd /root/vtool/port
PY=${PY:-/root/vtool/.venv-port/bin/python}
[ -x "$PY" ] || PY=python   # Colab: system python
MODEL=${MODEL:-qwen2.5-7b-pinned}
TAG=${TAG:-local}
WORKERS=${WORKERS:-1}   # plan v2 §1: official runs are sequential
for C in ABSTAIN P1 P1FIX D; do
  $PY run_port.py /root/vtool/dev3 --cond $C --backend ollama --model $MODEL --pairs 20 --workers $WORKERS --fresh \
      --out runs/dev3_p20_${TAG}_${C}.jsonl 2>/dev/null | tee runs/dev3_p20_${TAG}_${C}.log
done
