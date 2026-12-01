#!/usr/bin/env bash
# Signed code: 20-pair runs of every condition on Ollama (sequential), then the negative tests.
cd /root/vtool/port
PY=/root/vtool/.venv-port/bin/python
systemctl stop ollama 2>/dev/null; pkill -x ollama 2>/dev/null; sleep 2
OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > /root/vtool/logs/ollama_serve_seq.log 2>&1 &
for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
for C in ABSTAIN P0 P1 P1FIX SOFTFIX D DNOQENT DNOEARLY A; do
  $PY run_port.py /root/vtool/dev3 --cond $C --pairs 20 --backend ollama --model qwen2.5-7b-pinned --workers 1 --fresh \
      --out runs/dev3_p20_sig_$C.jsonl > runs/dev3_p20_sig_$C.log 2>&1
  echo "$C exit=$? $(tail -1 runs/dev3_p20_sig_$C.log | cut -c1-120)"
  tail -1 runs/dev3_p20_sig_$C.log | $PY -c "import json,sys; d=json.loads(sys.stdin.read()); print('   events', d.get('events'), 'correct', d.get('correct_total'))" 2>/dev/null
done
$PY test_signature.py
pkill -x ollama
echo ALL_DONE
