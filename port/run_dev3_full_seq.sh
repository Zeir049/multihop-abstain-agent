#!/usr/bin/env bash
# dev3 full (300 pairs) on the Colab configuration (Ollama Q4_K_M), sequential (plan §1, §6). Resumable: re-run the same
# command after an interruption and finished items are skipped. Scoring v2. Then one sequential repeat of P1-fix and D
# for the noise footnote (plan §8).
cd /root/vtool/port
PY=${PY:-/root/vtool/.venv-port/bin/python}
[ -x "$PY" ] || PY=python
TAG=${TAG:-local}
MODEL=qwen2.5-7b-pinned
if [ "${KEEP_SERVER:-0}" != "1" ]; then
  systemctl stop ollama 2>/dev/null; pkill -x ollama 2>/dev/null; sleep 2
  OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > /root/vtool/logs/ollama_serve_seq.log 2>&1 &
  for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
fi
{ ollama --version; ollama show $MODEL | sed -n '1,25p'; cat Modelfile; echo "OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 workers=1"; } > runs/dev3full_${TAG}_env.txt 2>&1
for C in ABSTAIN P1 P1FIX D; do
  $PY run_port.py /root/vtool/dev3 --cond $C --backend ollama --model $MODEL --workers 1 \
      --out runs/dev3full_${TAG}_${C}.jsonl 2>/dev/null | tee runs/dev3full_${TAG}_${C}.log
done
for C in P1FIX D; do
  $PY run_port.py /root/vtool/dev3 --cond $C --backend ollama --model $MODEL --workers 1 \
      --out runs/dev3full_${TAG}_${C}_rep.jsonl --compare runs/dev3full_${TAG}_${C}.jsonl 2>/dev/null | tee runs/dev3full_${TAG}_${C}_rep.log
done
