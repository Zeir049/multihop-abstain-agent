"""Server-log truncation rule for the Colab sessions (fixed 2026-11-30, before the evaluation set).
The context-check cell runs a deliberate overflow probe (12,541 input tokens, n=900 paragraphs) before the session.
Ollama logs one `truncating input prompt ... prompt=12541` line per probe run. That line is allowed; nothing else is.

  start <serve_log> <probe_file> <marker_out> : run by run_session.sh before the session check.
      Every truncation line so far must have prompt=12541, and their number must equal the number of probe runs
      at 12,541 tokens recorded in <probe_file>. Writes the log's line count to <marker_out>. Else exit 2 (stop).
  end <serve_log> <marker> : run after the conditions. No truncation line may come after the marker line. Else exit 2.
"""
import json
import re
import sys

PROBE_TOKENS = 12541


def trunc_lines(lines):
    return [(i + 1, l.strip()) for i, l in enumerate(lines) if "truncating input" in l]


mode, log = sys.argv[1], sys.argv[2]
lines = open(log, encoding="utf-8", errors="replace").readlines()

if mode == "start":
    probe_file, marker = sys.argv[3], sys.argv[4]
    try:
        probes = len(re.findall(rf'"counted_input_tokens":\s*{PROBE_TOKENS}\b', open(probe_file, encoding="utf-8").read()))
    except FileNotFoundError:
        probes = 0
    t = trunc_lines(lines)
    other = [x for x in t if f"prompt={PROBE_TOKENS} " not in x[1] + " "]
    ok = not other and len(t) == probes and probes >= 1
    open(marker, "w").write(str(len(lines)))
    print(f"truncation rule (start): {len(t)} truncation line(s) before the session, {probes} probe run(s) at {PROBE_TOKENS} tokens, "
          f"other lines {len(other)} -> {'OK' if ok else 'STOP'}")
    for x in other:
        print("  not the probe:", x)
    if not ok:
        print("STOP: truncation lines do not match the probe runs one to one -- report before running anything.")
        sys.exit(2)
elif mode == "end":
    start = int(open(sys.argv[3]).read().strip())
    after = [x for x in trunc_lines(lines) if x[0] > start]
    print(f"truncation rule (end): {len(after)} truncation line(s) after the session start (line {start}) -> "
          f"{'OK' if not after else 'STOP'}")
    for x in after:
        print("  ", x)
    if after:
        print("STOP: a run call was truncated -- report before the next session.")
        sys.exit(2)
else:
    sys.exit(f"unknown mode {mode}")
