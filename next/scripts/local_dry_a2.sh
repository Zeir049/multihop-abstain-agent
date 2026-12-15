#!/usr/bin/env bash
# Local dry check of the A2 T4 session path on an EMPTY tree (bundle only), as in docs/session_rules_2026-11-30.md §11.
# In a private mount namespace /root/vtool is covered by a tmpfs and only next/colab_a2/a2_t4_bundle.zip is unzipped
# there; a missing file fails here. The venv is bind-mounted in (Colab installs packages instead). Each dry session gets a
# fresh `ollama serve` with its own log (= a fresh runtime), the probe loop of notebook cell 7, then
# run_a2_session.sh MODE=dry (dev3 first pair, 2 items per condition). Then a stop-path test: MODE=conf1 PHASE=pre on
# this RTX 3060 must stop at the environment check before the session check. The model is not pulled or re-created.
# Results are copied to next/colab_a2/dry_local/ (the only place written in the real tree).
# The system ollama service is stopped for the run (it cannot see qwen2.5-7b-pinned) and started again at the end.
set -u
if [ "${INNER:-0}" != "1" ]; then
  W=/tmp/a2dry; rm -rf $W; mkdir -p $W
  cp /root/vtool/next/colab_a2/a2_t4_bundle.zip "$0" $W/
  systemctl stop ollama 2>/dev/null; pkill -x ollama 2>/dev/null; sleep 2
  unshare -m env INNER=1 bash $W/$(basename "$0")
  rc=$?
  pkill -x ollama 2>/dev/null; sleep 1
  systemctl start ollama 2>/dev/null
  echo "dry run rc=$rc; system ollama service: $(systemctl is-active ollama)"
  exit $rc
fi
W=/tmp/a2dry
mkdir -p /mnt/vtool_orig
mount --make-rprivate /
mount --bind /root/vtool /mnt/vtool_orig
mount -t tmpfs tmpfs /root/vtool
cd /root/vtool && unzip -q $W/a2_t4_bundle.zip
mkdir -p .venv-port && mount --bind /mnt/vtool_orig/.venv-port /root/vtool/.venv-port
export PATH=/root/vtool/.venv-port/bin:$PATH HF_HUB_OFFLINE=1
mkdir -p logs next/runs_t4 port/runs
echo "empty tree: $(find /root/vtool -path /root/vtool/.venv-port -prune -o -type f -print | wc -l) files; models dir: $(ls -d /root/vtool/models 2>/dev/null || echo none)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
start_server() {
  pkill -x ollama 2>/dev/null; sleep 2
  [ -f logs/ollama_serve.log ] && mv logs/ollama_serve.log logs/ollama_serve_before_$1.log
  OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=8192 nohup ollama serve > logs/ollama_serve.log 2>&1 &
  for i in $(seq 1 30); do curl -s localhost:11434/api/version >/dev/null && break; sleep 2; done
}
for SESSION in 1 2 3; do
  start_server s${SESSION}dry
  for n in 300 430 540 900; do
    (cd port && python ollama_probe.py overflow qwen2.5-7b-pinned $n 2>/dev/null | tee -a /root/vtool/next/runs_t4/overflow_probe_a2s${SESSION}dry.txt | grep -E "counted|truncating")
  done
  (cd next && SESSION=$SESSION MODE=dry PY=python S1DIR=/root/vtool/next/runs_t4 bash colab_a2/run_a2_session.sh 2>&1 | tee -a runs_t4/session_a2s${SESSION}dry.log)
  cp logs/ollama_serve.log next/runs_t4/ollama_serve_a2s${SESSION}dry.log
done
# stop-path test: conf1 mode on a non-T4 GPU must stop before the session check and run nothing
start_server stoptest
(cd port && python ollama_probe.py overflow qwen2.5-7b-pinned 900 2>/dev/null > /root/vtool/next/runs_t4/overflow_probe_a2s1.txt)
(cd next && SESSION=1 MODE=conf1 PHASE=pre PY=python bash colab_a2/run_a2_session.sh > runs_t4/stoptest_conf1_pre.log 2>&1; echo "stop test rc=$?" >> runs_t4/stoptest_conf1_pre.log)
ls next/runs_t4 | grep -E "^(session_check_a2s1_|conf1_)" >> next/runs_t4/stoptest_conf1_pre.log || echo "no session-check or conf1 run file written (as intended)" >> next/runs_t4/stoptest_conf1_pre.log
cat next/runs_t4/stoptest_conf1_pre.log
pkill -x ollama; sleep 1
rm -rf /mnt/vtool_orig/next/colab_a2/dry_local
mkdir -p /mnt/vtool_orig/next/colab_a2/dry_local
cp -r next/runs_t4/. port/runs logs /mnt/vtool_orig/next/colab_a2/dry_local/
echo DRY_DONE
