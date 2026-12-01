"""Code and analysis-plan freeze: sha256 of every file the evaluation runs and analyses read.
Writes docs/freeze_<date>.json and prints a table. Re-run with --verify to check that nothing changed since the freeze."""
import hashlib
import json
import sys
import time

FILES = [
    # LangGraph harness (what runs on Colab)
    "port/run_port.py", "port/m_graph.py", "port/p1_graph.py", "port/p0_graph.py", "port/signature.py", "port/backend.py",
    "port/Modelfile", "port/ollama_setup_model.sh", "port/run_dev3_full_seq.sh",
    # Colab session runner, cross-session check, eval-order builder (added to the freeze the same day, before any run)
    "port/run_session.sh", "port/session_check.py", "port/trunc_rule.py", "port/build_orders.py", "dev2/build_dev2.py",
    # frozen research code the graphs import prompts, parsers and checks from
    "agent/m_proto.py", "agent/p1.py", "agent/common.py", "agent/fullread_probe.py", "react/pilot.py",
    # scoring
    "eval/scoring.py", "eval/scoring_v2.py",
    # analysis plan
    "docs/eval_analysis_plan.md",
]
ROOT = "/root/vtool/"


def digest(p):
    return hashlib.sha256(open(ROOT + p, "rb").read()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--verify"]:
        ref = json.load(open(sys.argv[2]))
        bad = [p for p, h in ref["sha256"].items() if digest(p) != h]
        print("unchanged since freeze" if not bad else f"CHANGED since freeze: {bad}")
        sys.exit(1 if bad else 0)
    date = time.strftime("%Y-%m-%d")
    out = {"frozen_at": time.strftime("%Y-%m-%d %H:%M %Z"), "sha256": {p: digest(p) for p in FILES}}
    path = f"{ROOT}docs/freeze_{date}.json"
    json.dump(out, open(path, "w"), indent=1)
    for p, h in out["sha256"].items():
        print(f"| `{p}` | `{h}` |")
    print("wrote", path)
