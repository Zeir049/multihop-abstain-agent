#!/usr/bin/env bash
# P1-fix (offline vLLM AWQ, research setting): dev2 three orders (invariance + trigger check), dev3 (fills the blank row),
# soft rule on dev2 o0 (working check).
pkill -x ollama 2>/dev/null; systemctl stop ollama 2>/dev/null; sleep 3
cd /root/vtool/agent
PY=/root/vtool/.venv/bin/python
for S in /root/vtool/dev2/o0 /root/vtool/dev2/o1 /root/vtool/dev2/o2 /root/vtool/dev3; do
  $PY p1_fix.py $S strict > /root/vtool/logs/p1fix_$(basename $(dirname $S))_$(basename $S).log 2>&1 || echo "FAILED $S"
  tail -1 /root/vtool/logs/p1fix_$(basename $(dirname $S))_$(basename $S).log
done
$PY p1_fix.py /root/vtool/dev2/o0 soft > /root/vtool/logs/p1fix_soft_dev2_o0.log 2>&1 || echo "FAILED soft"
tail -1 /root/vtool/logs/p1fix_soft_dev2_o0.log
