#!/usr/bin/env bash
# dev3 full (300 pairs) on the Colab configuration (Ollama Q4_K_M), sequential, frozen code: the remaining conditions
# (plan §3, 2026-11-29). Resumable: re-run the same command and finished items are skipped. D is not changed whatever
# these show. Checks the freeze first and stops if any frozen file changed.
cd /root/vtool/port
PY=${PY:-/root/vtool/.venv-port/bin/python}
FREEZE=${FREEZE:-$(ls /root/vtool/docs/freeze_*.json | tail -1)}
$PY freeze.py --verify "$FREEZE" || { echo "frozen files changed -- not running"; exit 1; }
TAG=${TAG:-local}
MODEL=qwen2.5-7b-pinned
if [ "${KEEP_SERVER:-0}" != "1" ]; then
  systemctl stop ollama 2>/dev/null; pkill -x ollama 2>/dev/null; sleep 2
  OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > /root/vtool/logs/ollama_serve_abl.log 2>&1 &
  for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
fi
{ ollama --version; ollama show $MODEL | sed -n '1,25p'; cat Modelfile; echo "freeze: $FREEZE"; } > runs/dev3full_${TAG}_abl_env.txt 2>&1
for C in P0 SOFTFIX DNOQENT DNOEARLY A; do
  $PY run_port.py /root/vtool/dev3 --cond $C --backend ollama --model $MODEL --workers 1 \
      --out runs/dev3full_${TAG}_${C}.jsonl 2>&1 | grep -v "^resuming" | tail -1 | tee runs/dev3full_${TAG}_${C}.log
done
grep -c "truncating input" /root/vtool/logs/ollama_serve_abl.log
echo ALL_DONE
