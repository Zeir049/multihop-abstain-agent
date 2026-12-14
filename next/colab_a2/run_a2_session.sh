#!/usr/bin/env bash
# One Colab T4 session of the A2 reproduction run (next/docs/a2_t4_plan.md). Written new after port/run_session.sh
# (not edited, not called). Order: freeze check -> conf1/plan hashes -> environment record + check -> truncation rule (start)
#   -> session check (D, dev3 first 20 pairs) -> this session's conditions -> truncation rule (end).
# Usage: SESSION=1|2|3 MODE=conf1|dry [PHASE=all|pre|cond|post] [COND=P1FIX|E2|D|E0] PY=python bash run_a2_session.sh
#   session 1: P1FIX E2   session 2: D   session 3: E0      (sequential, --workers 1, qwen2.5-7b-pinned)
#   MODE=conf1: 600 items of next/conf1 -> /root/vtool/next/runs_t4/conf1_<COND>.jsonl
#   MODE=dry  : dev3 first pair (2 items), local check only; labels end in "dry"; GPU not required to be T4
#   PHASE=pre runs everything before the conditions; PHASE=cond COND=X runs one condition (needs pre done in this
#   runtime); PHASE=post runs the end truncation rule. PHASE=all does all three (the notebook calls them one by one
#   so that each finished condition can be downloaded at once).
# Resumable within one runtime: run the same command again; finished items are skipped (run_port.py / run_next.py).
set -u
ROOT=/root/vtool
PY=${PY:-python}
SESSION=${SESSION:?set SESSION}; MODE=${MODE:-conf1}; PHASE=${PHASE:-all}
MODEL=qwen2.5-7b-pinned
case $SESSION in
  1) CONDS="P1FIX E2" ;;
  2) CONDS="D" ;;
  3) CONDS="E0" ;;
  *) echo "unknown SESSION $SESSION"; exit 1 ;;
esac
case $MODE in conf1) S=a2s$SESSION; S1=a2s1 ;; dry) S=a2s${SESSION}dry; S1=a2s1dry ;; *) echo "unknown MODE $MODE"; exit 1 ;; esac
R=$ROOT/next/runs_t4
S1DIR=${S1DIR:-/content}                                   # where session 1's check files are uploaded (sessions 2, 3)
SERVE_LOG=${SERVE_LOG:-$ROOT/logs/ollama_serve.log}
PROBE=$R/overflow_probe_$S.txt
MARK=$R/serve_log_start_$S.txt
ENV=$R/session_env_$S.txt
PROG=$R/progress_$S.log
mkdir -p $R $ROOT/port/runs
stamp() { echo "== $(date '+%F %T %Z') $*" | tee -a $PROG; }

pre() {
  stamp "session $S pre start (mode $MODE, conditions: $CONDS)"
  rm -f $R/pre_ok_$S.txt
  $PY $ROOT/port/freeze.py --verify $ROOT/docs/freeze_2026-11-30.json | tee $R/freeze_verify_$S.txt
  grep -q "unchanged since freeze" $R/freeze_verify_$S.txt || { stamp "STOP: frozen files changed -- not running"; exit 1; }
  (cd $ROOT/next && echo "7e50611687c2c7c01e923f61fbcc5ae96c764fd641f61867cbcd6511b4639d25  conf1/items.jsonl
0f5386d0c61b0b941ff32d50fe88f433258eb72cedbebbab1259fe0e9c7016b3  conf1/pools.jsonl" | sha256sum -c \
    && sha256sum -c docs/a2_t4_plan.sha256) | tee $R/hash_check_$S.txt
  [ "${PIPESTATUS[0]}" = "0" ] || { stamp "STOP: conf1 or plan hash mismatch -- not running"; exit 1; }
  # environment record: same commands as port/run_session.sh, so session_check.py can compare the lines
  { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; ollama --version;
    ollama list | grep -E "^($MODEL|qwen2.5:7b-instruct-q4_K_M)"; ollama show $MODEL --modelfile | grep -E "^(FROM|PARAMETER)"; } > $ENV 2>&1
  cat $ENV
  $PY $ROOT/next/colab_a2/env_check_a2.py $S $MODE $R/env_check_$S.json || { stamp "STOP: environment check failed -- not running"; exit 1; }
  $PY $ROOT/port/trunc_rule.py start $SERVE_LOG $PROBE $MARK || { stamp "STOP: truncation rule (start) -- not running"; exit 1; }
  # session check: D on dev3 first 20 pairs (frozen runner) vs reference
  (cd $ROOT/port && $PY run_port.py $ROOT/dev3 --cond D --pairs 20 --backend ollama --model $MODEL --workers 1 \
      --out $R/session_check_${S}_D.jsonl) 2>$R/session_check_${S}_D.err | tail -1 > $R/session_check_${S}_D.log
  if [ "$SESSION" = "1" ]; then
    REF=$ROOT/port/ref/local_dev3_p20_D.jsonl; REFENV=$ROOT/port/ref/local_session_env.txt
  else
    REF=$S1DIR/session_check_${S1}_D.jsonl; REFENV=$S1DIR/session_env_${S1}.txt
    [ -f $REF ] && [ -f $REFENV ] || { stamp "STOP: upload session_check_${S1}_D.jsonl and session_env_${S1}.txt from session 1 first"; exit 1; }
  fi
  $PY $ROOT/port/session_check.py $S $R/session_check_${S}_D.jsonl $REF $ENV $REFENV
  rc=$?
  cp $ROOT/port/runs/session_check_$S.json $R/ 2>/dev/null
  [ "$rc" = "0" ] || { stamp "STOP: session check below 30/40 -- not running the conditions"; exit 1; }
  ollama ps | tee $R/ollama_ps_${S}_pre.txt
  grep -q "100% GPU" $R/ollama_ps_${S}_pre.txt || { stamp "STOP: model not 100% GPU after the session check -- not running"; exit 1; }
  stamp "session $S pre OK" | tee $R/pre_ok_$S.txt
}

cond() {
  local C=$1
  [ -f $R/pre_ok_$S.txt ] || { echo "STOP: run PHASE=pre first in this runtime"; exit 1; }
  echo " $CONDS " | grep -q " $C " || { echo "STOP: $C is not a condition of session $SESSION"; exit 1; }
  rm -f $R/cond_ok_${S}_$C.txt
  if [ "$MODE" = "conf1" ]; then SPLIT=$ROOT/next/conf1; EXTRA=""; OUT=$R/conf1_$C.jsonl; N=600
  else SPLIT=$ROOT/dev3; EXTRA="--pairs 1"; OUT=$R/dry_${S}_dev3_p1_$C.jsonl; N=2; fi
  stamp "session $S start $C -> $OUT"
  if [ "$C" = "P1FIX" ] || [ "$C" = "D" ]; then         # frozen runner, unchanged
    (cd $ROOT/port && $PY run_port.py $SPLIT --cond $C $EXTRA --backend ollama --model $MODEL --workers 1 --out $OUT) \
        2>>${OUT%.jsonl}.err | grep -v "^resuming" | tail -1 > ${OUT%.jsonl}.log
  else                                                   # A2 runner (read-only), --cond E2 == A2
    $PY $ROOT/next/run_next.py $SPLIT --cond $C $EXTRA --backend ollama --model $MODEL --workers 1 --out $OUT \
        2>>${OUT%.jsonl}.err | grep -v "^resuming" | tail -1 > ${OUT%.jsonl}.log
  fi
  rc=${PIPESTATUS[0]}
  stamp "session $S end $C rc=$rc"
  [ "$rc" = "0" ] || { stamp "STOP: $C failed rc=$rc (see ${OUT%.jsonl}.err)"; exit 1; }
  $PY $ROOT/next/colab_a2/cond_report_a2.py $OUT $C $N | tee ${OUT%.jsonl}_check.txt
  [ "${PIPESTATUS[0]}" = "0" ] || { stamp "STOP: $C check failed -- not running further conditions"; exit 1; }
  ollama ps > $R/ollama_ps_${S}_$C.txt
  grep -q "100% GPU" $R/ollama_ps_${S}_$C.txt || stamp "NOTE: model not shown 100% GPU after $C (see ollama_ps_${S}_$C.txt)"
  $PY $ROOT/port/trunc_rule.py end $SERVE_LOG $MARK || { stamp "STOP: truncation after the session start -- this session is not used"; exit 1; }
  stamp "session $S $C OK" | tee $R/cond_ok_${S}_$C.txt
}

post() {
  echo "truncation warnings in server log (all, probe included): $(grep -c 'truncating input' $SERVE_LOG)"
  $PY $ROOT/port/trunc_rule.py end $SERVE_LOG $MARK || { stamp "STOP: truncation rule (end) -- this session is not used"; exit 1; }
  for C in $CONDS; do [ -f $R/cond_ok_${S}_$C.txt ] || { stamp "session $S: $C not finished"; exit 1; }; done
  stamp "SESSION_DONE $S"
}

case $PHASE in
  pre) pre ;;
  cond) cond ${COND:?set COND} ;;
  post) post ;;
  all) pre; for C in $CONDS; do cond $C; done; post ;;
  *) echo "unknown PHASE $PHASE"; exit 1 ;;
esac
