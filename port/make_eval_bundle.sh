#!/usr/bin/env bash
# Zip the evaluation set for MODE=eval sessions. Prints only the file list and sha256; the content is not read here.
set -e
cd /root/vtool
OUT=/root/vtool/port/colab/vtool_eval_set.zip
rm -f "$OUT"
zip -q "$OUT" eval/eval_set/items.jsonl eval/eval_set/pools.jsonl eval/eval_set/ids.json
unzip -l "$OUT" | awk 'NR>3 && $4 {print $4}' | grep -v '^$'
sha256sum "$OUT"
