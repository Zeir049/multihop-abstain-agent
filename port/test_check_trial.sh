#!/usr/bin/env bash
# Dry test of check_trial.py on local signed 20-pair runs renamed as trial files (no model calls).
set -e
cd /root/vtool/port
PY=/root/vtool/.venv-port/bin/python
T=checks/fake_trial; rm -rf $T; mkdir -p $T
for C in ABSTAIN P0 P1 P1FIX SOFTFIX D DNOQENT DNOEARLY A; do
  cp runs/dev3_p20_sig_${C}.jsonl $T/trial_dev3_p5_${C}.jsonl
  cp runs/dev3_p20_sig_${C}_summary.json $T/trial_dev3_p5_${C}_summary.json
done
$PY session_check.py faketrial runs/dev3_p20_sig_D.jsonl ref/local_dev3_p20_D.jsonl ref/local_session_env.txt >/dev/null
mv runs/session_check_sfaketrial.json $T/session_check_strial.json
$PY check_trial.py $T /root/vtool/logs/ollama_serve_abl.log
rm -rf $T
