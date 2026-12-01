#!/usr/bin/env bash
# Local main-result run of the evaluation set (docs/platform_decision_2026-11-30.md), written before any eval score was seen.
# Fresh server log -> context probe (as notebook cell 7) -> eval orders -> frozen run_session.sh for 1, 2a, 3a, 3b, 2b.
# Scores are not printed: run_session.sh writes run summaries to files and prints cost/context lines only.
set -u
cd /root/vtool/port
P=/root/vtool/.venv-port/bin/python
$P freeze.py --verify /root/vtool/docs/freeze_2026-11-30.json || { echo "frozen files changed"; exit 1; }
if ls runs | grep -qE '^(eval_o|session_check_s(1|2a|2b|3a|3b)[_.])'; then echo "eval/session files already in runs/ -- not starting"; ls runs | grep -E '^(eval_o|session_check_s)'; exit 1; fi
cp /root/vtool/logs/ollama_serve.log /root/vtool/logs/ollama_serve_before_localeval_2026-11-30.log
TAG=local_eval_2026-11-30 bash ollama_setup_model.sh > runs/local_eval_setup.txt 2>&1 || { echo "server setup failed"; tail runs/local_eval_setup.txt; exit 1; }
grep -E "ollama_version|^qwen|FROM /root" runs/local_eval_setup.txt
echo "== context probe"
for n in 300 430 540 900; do
  $P ollama_probe.py overflow qwen2.5-7b-pinned $n 2>/dev/null | tee -a runs/overflow_probe_s1.txt | grep -E '"counted_input_tokens"|"reported_prompt_eval_count"|"response"'
done
echo "== eval set check and orders"
(cd /root/vtool/eval && sha256sum -c SHA256SUMS 2>/dev/null | grep eval_set)
$P build_orders.py /root/vtool/eval/eval_set /root/vtool/eval/orders
for S in 1 2a 3a 3b 2b; do
  echo; echo "########## local session $S  $(date '+%F %T')"
  SESSION=$S MODE=eval PY=$P S1DIR=runs PROBE=runs/overflow_probe_s1.txt bash run_session.sh 2>&1 | tee -a runs/local_session_s$S.log
  if grep -q "STOP" runs/local_session_s$S.log; then echo "STOP in session $S -- not continuing"; break; fi
done
echo "== memory"; ollama ps | tee runs/ollama_ps_local_eval.txt
echo "OOM lines: $(grep -c -i 'out of memory' /root/vtool/logs/ollama_serve.log)"
cp /root/vtool/logs/ollama_serve.log runs/ollama_serve_local_eval.log
echo "LOCAL_EVAL_DONE $(date '+%F %T')"
