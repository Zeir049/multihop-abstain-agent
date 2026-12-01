#!/usr/bin/env bash
# 1) vLLM AWQ server (same model as the research runs): port checks of the refactored D graph and the new conditions
#    against frozen offline runs. 2) stop vLLM. 3) Ollama (Colab config) smoke on dev3 first 20 pairs, sequential,
#    for SOFTFIX, P0, DNOQENT, DNOEARLY, A (truncation / cost / errors only; no performance judgment).
cd /root/vtool/port
PY=/root/vtool/.venv-port/bin/python
$PY make_p0_check_split.py
systemctl stop ollama 2>/dev/null; pkill -x ollama 2>/dev/null; sleep 2
bash serve_vllm.sh || exit 1
O="--backend openai --fresh --workers 4"
$PY run_port.py /root/vtool/dev2/o0 --cond D        $O --out runs/o0_openai_D_chk.jsonl 2>&1 | tail -1 | tee runs/o0_openai_D_chk.log
$PY run_port.py /root/vtool/dev2/o0 --cond DNOQENT  $O --out runs/o0_openai_DNOQENT.jsonl 2>&1 | tail -1 | tee runs/o0_openai_DNOQENT.log
$PY run_port.py /root/vtool/dev2/o0 --cond DNOEARLY $O --out runs/o0_openai_DNOEARLY.jsonl 2>&1 | tail -1 | tee runs/o0_openai_DNOEARLY.log
$PY run_port.py /root/vtool/dev3 --cond A --pairs 50 $O --out runs/dev3_openai_A_p50.jsonl 2>&1 | tail -1 | tee runs/dev3_openai_A_p50.log
$PY run_port.py /root/vtool/port/checks/pilot_p0 --cond P0 $O --out runs/pilot_p0_openai_P0.jsonl \
    --compare /root/vtool/port/checks/pilot_p0/ref_p0.jsonl 2>&1 | tail -1 | tee runs/pilot_p0_openai_P0.log
kill $(pgrep -f "vllm serve /root/vtool/models") 2>/dev/null; sleep 10
$PY compare_ablations.py 2>&1 | tee runs/compare_ablations.txt

OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > /root/vtool/logs/ollama_serve_seq.log 2>&1 &
for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
for C in SOFTFIX P0 DNOQENT DNOEARLY A; do
  $PY run_port.py /root/vtool/dev3 --cond $C --pairs 20 --backend ollama --model qwen2.5-7b-pinned --workers 1 --fresh \
      --out runs/dev3_p20_seq_$C.jsonl 2>&1 | tail -1 | tee runs/dev3_p20_seq_$C.log
done
grep -c "truncating input" /root/vtool/logs/ollama_serve_seq.log
pkill -x ollama
echo ALL_DONE
