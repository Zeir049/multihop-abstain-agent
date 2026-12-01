#!/usr/bin/env bash
# Q4_K_M (Ollama) vs frozen AWQ (vLLM offline) on the same dev3 items. Report only.
cd /root/vtool/port
TAG=${TAG:-local}
PY=${PY:-/root/vtool/.venv-port/bin/python}
echo "== P1"; $PY diff_runs.py /root/vtool/dev3 runs/dev3_p20_${TAG}_P1.jsonl /root/vtool/agent/runs/dev3/p1_text_strict.jsonl 2>/dev/null
echo "== D";  $PY diff_runs.py /root/vtool/dev3 runs/dev3_p20_${TAG}_D.jsonl /root/vtool/agent/runs/dev3/m3_research_qent_fc.jsonl 2>/dev/null
