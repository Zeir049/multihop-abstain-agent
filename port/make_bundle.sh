#!/usr/bin/env bash
# Pack what the Colab sessions need (no evaluation set): frozen code + freeze record, dev3 data, reference runs.
# The evaluation set goes in a separate zip (make_eval_bundle.sh), uploaded only with MODE=eval.
set -e
cd /root/vtool
OUT=/root/vtool/port/colab/vtool_port_bundle.zip
mkdir -p port/colab port/ref
cp port/runs/dev3_p20_sig_D.jsonl port/ref/local_dev3_p20_D.jsonl
rm -f "$OUT"
zip -q "$OUT" \
  port/run_port.py port/m_graph.py port/p1_graph.py port/p0_graph.py port/signature.py port/backend.py \
  port/Modelfile port/ollama_setup_model.sh port/run_dev3_full_seq.sh port/ollama_probe.py \
  port/run_session.sh port/session_check.py port/trunc_rule.py port/build_orders.py port/freeze.py \
  port/ref/local_dev3_p20_D.jsonl port/ref/local_session_env.txt \
  agent/common.py agent/p1.py agent/m_proto.py agent/fullread_probe.py react/pilot.py dev2/build_dev2.py \
  eval/scoring.py eval/scoring_v2.py eval/build_eval.py \
  docs/eval_analysis_plan.md docs/freeze_2026-11-30.json \
  dev3/items.jsonl dev3/pools.jsonl
unzip -l "$OUT" | tail -1
sha256sum "$OUT"
# guard: the evaluation set must not be in this bundle
if unzip -l "$OUT" | grep -q eval_set; then echo "eval_set found in bundle"; rm -f "$OUT"; exit 1; fi
