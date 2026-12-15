#!/usr/bin/env bash
# Pack what the A2 T4 sessions need (next/docs/a2_t4_plan.md) -> next/colab_a2/a2_t4_bundle.zip. No evaluation set.
#   1. every file port/make_bundle.sh packs (so that the freeze check passes on Colab). port/make_bundle.sh is not run;
#      its file list is copied here. Its first step (copy port/runs/dev3_p20_sig_D.jsonl to port/ref/) is not repeated:
#      port/ref/local_dev3_p20_D.jsonl is checked to be identical instead.
#   2. the pinned A2 code and record, verify_baseline.py, conf1 data
#   3. the new session files (next/colab_a2/) and the plan with its sha256
# The guard deletes the zip and stops if any evaluation-set path is inside.
set -e
cd /root/vtool
OUT=/root/vtool/next/colab_a2/a2_t4_bundle.zip
cmp port/runs/dev3_p20_sig_D.jsonl port/ref/local_dev3_p20_D.jsonl
rm -f "$OUT"
zip -q -X "$OUT" \
  port/run_port.py port/m_graph.py port/p1_graph.py port/p0_graph.py port/signature.py port/backend.py \
  port/Modelfile port/ollama_setup_model.sh port/run_dev3_full_seq.sh port/ollama_probe.py \
  port/run_session.sh port/session_check.py port/trunc_rule.py port/build_orders.py port/freeze.py \
  port/ref/local_dev3_p20_D.jsonl port/ref/local_session_env.txt \
  agent/common.py agent/p1.py agent/m_proto.py agent/fullread_probe.py react/pilot.py dev2/build_dev2.py \
  eval/scoring.py eval/scoring_v2.py eval/build_eval.py \
  docs/eval_analysis_plan.md docs/freeze_2026-11-30.json \
  dev3/items.jsonl dev3/pools.jsonl \
  next/m_graph_x.py next/run_next.py next/baselines/A2.json next/scripts/verify_baseline.py \
  next/conf1/items.jsonl next/conf1/pools.jsonl \
  next/colab_a2/run_a2_session.sh next/colab_a2/env_check_a2.py next/colab_a2/cond_report_a2.py \
  next/docs/a2_t4_plan.md next/docs/a2_t4_plan.sha256
# guard: the evaluation set must not be in this bundle
if unzip -l "$OUT" | grep -E -q "eval_set|eval/orders|vtool_eval_set"; then echo "evaluation set found in bundle"; rm -f "$OUT"; exit 1; fi
unzip -l "$OUT" | awk 'NR>3 && $4 != "" {print $4}' >next/colab_a2/a2_t4_bundle_files.txt
unzip -l "$OUT" | tail -1
sha256sum "$OUT" | tee next/colab_a2/a2_t4_bundle.sha256
