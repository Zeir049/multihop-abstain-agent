#!/usr/bin/env bash
# One Colab session (plan §1). Usage: SESSION=1|2a|2b|3a|3b|trial MODE=eval|trial|dry bash run_session.sh
#   every session: freeze check -> environment record -> truncation rule (start) -> session check (D, dev3 first 20 pairs)
#                  -> its conditions -> truncation rule (end)
#   MODE=eval : conditions x 3 orders of the evaluation set (/root/vtool/eval/orders/o0,o41,o42), 150 items each
#   MODE=trial: every condition on dev3 first 5 pairs (10 items) -- a dry run of the whole path before the eval set
#   MODE=dry  : this session's conditions on dev3 first pair (2 items) -- local check that each session runs only its conditions
# 2026-11-30: sessions 2 and 3 split by condition (2a, 2b, 3a, 3b) after the T4 trial ran 2.26x local time (plan §1).
#   Only the grouping changed; the conditions, their settings and signatures are unchanged.
# Resumable within one runtime: re-run the same command; finished items are skipped.
set -u
cd /root/vtool/port
PY=${PY:-python}
SESSION=${SESSION:?set SESSION}; MODE=${MODE:-eval}
MODEL=qwen2.5-7b-pinned
S1DIR=${S1DIR:-/content}                                  # where session 1's check files are uploaded
SERVE_LOG=${SERVE_LOG:-/root/vtool/logs/ollama_serve.log}
PROBE=${PROBE:-runs/overflow_probe_s${SESSION}.txt}
case $SESSION in
  1)  CONDS="ABSTAIN P0 P1FIX D" ;;
  2a) CONDS="P1 SOFTFIX" ;;
  2b) CONDS="DNOQENT" ;;
  3a) CONDS="DNOEARLY" ;;
  3b) CONDS="A" ;;
  trial) CONDS="ABSTAIN P0 P1 P1FIX SOFTFIX D DNOQENT DNOEARLY A" ;;
  *) echo "unknown SESSION $SESSION"; exit 1 ;;
esac
mkdir -p runs
$PY freeze.py --verify /root/vtool/docs/freeze_2026-11-30.json || { echo "frozen files changed -- not running"; exit 1; }
ENV=runs/session_env_s${SESSION}.txt
{ nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; ollama --version;
  ollama list | grep -E "^($MODEL|qwen2.5:7b-instruct-q4_K_M)"; ollama show $MODEL --modelfile | grep -E "^(FROM|PARAMETER)"; } > $ENV 2>&1
cat $ENV
echo "session $SESSION mode $MODE conditions: $CONDS"
MARK=runs/serve_log_start_s${SESSION}.txt
$PY trunc_rule.py start $SERVE_LOG $PROBE $MARK || { echo "truncation rule STOP: not running the session"; exit 1; }

# session check: D on dev3 first 20 pairs vs reference
$PY run_port.py /root/vtool/dev3 --cond D --pairs 20 --backend ollama --model $MODEL --workers 1 \
    --out runs/session_check_s${SESSION}_D.jsonl 2>&1 | tail -1 | cut -c1-200
if [ "$SESSION" = "1" ] || [ "$SESSION" = "trial" ]; then
  $PY session_check.py $SESSION runs/session_check_s${SESSION}_D.jsonl ref/local_dev3_p20_D.jsonl $ENV ref/local_session_env.txt \
      || { echo "session check STOP (< 30/40): not running the conditions"; exit 1; }
else
  REF=$S1DIR/session_check_s1_D.jsonl; REFENV=$S1DIR/session_env_s1.txt
  [ -f $REF ] || { echo "upload session_check_s1_D.jsonl and session_env_s1.txt from session 1 first"; exit 1; }
  $PY session_check.py $SESSION runs/session_check_s${SESSION}_D.jsonl $REF $ENV $REFENV \
      || { echo "session check STOP (< 30/40): not running the conditions"; exit 1; }
fi

for C in $CONDS; do
  if [ "$MODE" = "trial" ]; then
    $PY run_port.py /root/vtool/dev3 --cond $C --pairs 5 --backend ollama --model $MODEL --workers 1 \
        --out runs/trial_dev3_p5_$C.jsonl 2>&1 | grep -v "^resuming" | tail -1 | tee runs/trial_dev3_p5_$C.log | cut -c1-200
  elif [ "$MODE" = "dry" ]; then
    $PY run_port.py /root/vtool/dev3 --cond $C --pairs 1 --backend ollama --model $MODEL --workers 1 \
        --out runs/dry_s${SESSION}_dev3_p1_$C.jsonl 2>&1 | grep -v "^resuming" | tail -1 | cut -c1-200
  else
    for O in o0 o41 o42; do
      $PY run_port.py /root/vtool/eval/orders/$O --cond $C --backend ollama --model $MODEL --workers 1 \
          --out runs/eval_${O}_$C.jsonl 2>&1 | grep -v "^resuming" | tail -1 > runs/eval_${O}_$C.log
      # progress line: cost and context only (scores stay in the run files until the analysis)
      $PY -c "import json,sys; d=json.load(open(sys.argv[1])); print(sys.argv[2], 'items', d['n_items'], 'calls/item', round(d['cost']['mean_calls'], 2), 's/item', round(d['cost']['sum_latency_s'] / d['n_items'], 2), 'over_ctx', d['context']['items_over_limit'], 'signature', d['signature_id'])" runs/eval_${O}_${C}_summary.json "$C $O"
    done
  fi
done
echo "truncation warnings in server log (all, probe included): $(grep -c 'truncating input' $SERVE_LOG)"
$PY trunc_rule.py end $SERVE_LOG $MARK || echo "truncation rule STOP: report before the next session"
echo SESSION_DONE
