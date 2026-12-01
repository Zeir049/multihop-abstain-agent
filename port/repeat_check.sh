#!/usr/bin/env bash
# Same Ollama setup, run twice: run-to-run agreement (noise floor for the AWQ vs Q4_K_M comparison).
cd /root/vtool/port
for C in P1 D; do
  /root/vtool/.venv-port/bin/python run_port.py /root/vtool/dev3 --cond $C --model qwen2.5-7b-pinned --pairs 20 \
    --out runs/dev3_p20_localrep_${C}.jsonl --compare runs/dev3_p20_local_${C}.jsonl 2>/dev/null > runs/dev3_p20_localrep_${C}.log
  python3 - "$C" <<'EOF'
import json, sys
d = json.loads(open(f"runs/dev3_p20_localrep_{sys.argv[1]}.log").read())
print(d["cond"], d["compare"], "correct_total", d["correct_total"])
EOF
done
