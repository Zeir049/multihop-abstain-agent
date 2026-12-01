"""Run agent conditions on one or more splits with one model load.

split: 'design_set' (frozen eval folder) or a directory path; several splits separated by commas.
conds: p1_text_<rule> | m_* (v1) | m2_* | m3_* | m4_*  with suffixes _noearly, _last, _strict, _qent (question entities exempt from the bridge rule), _coarse (bridge granularity repair on rule hit), _fc (final chain check).
Runs go to /root/vtool/agent/runs/<run_name(split)>/<cond>.jsonl
"""

import argparse
import sys
import time

import m_proto
import p1
from common import SearchTool, load_split, make_llm, run_batched, run_name, write_run

ap = argparse.ArgumentParser()
ap.add_argument("split", nargs="?", default="design_set")
ap.add_argument("--conds", default="p1_text_strict,m_none,m_research,m_reextract,m_both")
args = ap.parse_args()

llm, tok, factory = make_llm()


def make_gens(cond, items, tool):
    if cond.startswith("p1_text_"):
        rule = cond.split("_")[-1]
        return {(it["id"], it["answerable"]): p1.agent(it, tool, tok, rule) for it in items}
    cfg = argparse.Namespace(recheck=cond.split("_")[1], early_abstain="noearly" not in cond,
                             reader="last" if cond.endswith("_last") else ("strict" if cond.endswith("_strict") else "kept"),
                             v2=cond.startswith("m2_"), v3=cond.startswith("m3_"), v4=cond.startswith("m4_"), qent="_qent" in cond, coarse="_coarse" in cond, fc="_fc" in cond)
    return {(it["id"], it["answerable"]): m_proto.agent(it, tool, cfg) for it in items}


for split in args.split.split(","):
    items, pools = load_split(split)
    tool = SearchTool(pools)
    for cond in args.conds.split(","):
        t0 = time.time()
        out = run_batched(llm, tok, make_gens(cond, items, tool), factory)
        write_run(f"/root/vtool/agent/runs/{run_name(split)}/{cond}.jsonl", items, out)
        print(f"{run_name(split)} {cond}: done in {time.time() - t0:.0f}s", flush=True)
sys.exit(0)
