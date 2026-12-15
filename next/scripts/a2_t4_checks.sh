#!/usr/bin/env bash
# Freeze check + A2 baseline check + read-only file hashes + plan sha (a2_t4_plan.md). Usage: bash a2_t4_checks.sh <label>
cd /root/vtool/next
echo "$(date '+%F %T %Z') # $1"
/root/vtool/.venv-port/bin/python /root/vtool/port/freeze.py --verify /root/vtool/docs/freeze_2026-11-30.json
echo "freeze rc=$?"
/root/vtool/.venv-port/bin/python scripts/verify_baseline.py
echo "verify_baseline rc=$?"
sha256sum m_graph_x.py run_next.py baselines/A2.json
sha256sum -c docs/a2_t4_plan.sha256
