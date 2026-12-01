"""Q4_K_M (Ollama) vs frozen AWQ on the same dev3 items: agreement rates and where the two first diverge. Report only."""
import json
import sys
from collections import Counter

sys.path.insert(0, "/root/vtool/eval")
from scoring import is_abstain, load_jsonl  # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "local"
R = "/root/vtool/port/runs"
F = "/root/vtool/agent/runs/dev3"


def load(p):
    return {(r["id"], r["answerable"]): r for r in load_jsonl(p)}


for cond, frozen in (("P1", "p1_text_strict"), ("D", "m3_research_qent_fc")):
    P, Fz = load(f"{R}/dev3_p20_{TAG}_{cond}_trace.jsonl"), load(f"{F}/{frozen}_trace.jsonl")
    keys = list(P)
    n = len(keys)
    same_pred = sum(P[k]["pred"] == Fz[k]["pred"] for k in keys)
    same_calls = sum(P[k]["calls"] == Fz[k]["calls"] for k in keys)
    same_abst = sum(is_abstain(P[k]["pred"]) == is_abstain(Fz[k]["pred"]) for k in keys)
    empty = (sum(P[k]["pred"].strip() == "" for k in keys), sum(Fz[k]["pred"].strip() == "" for k in keys))
    if cond == "P1":
        # first LLM output visible in the trace = first search query (or none if it answered at once)
        first = sum((P[k]["trace"][:1] and P[k]["trace"][0]["query"]) == (Fz[k]["trace"][:1] and Fz[k]["trace"][0]["query"]) for k in keys)
        print(f"P1: n={n} same pred {same_pred}, same abstain decision {same_abst}, same calls {same_calls}, "
              f"same first action (1st LLM call) {first}, empty pred port/frozen {empty}")
    else:
        same_plan = sum(P[k]["trace"]["plan"] == Fz[k]["trace"]["plan"] for k in keys)
        nsteps = Counter((len(P[k]["trace"]["plan"]), len(Fz[k]["trace"]["plan"])) for k in keys)
        early = (sum("early_abstain_at" in P[k]["trace"] for k in keys), sum("early_abstain_at" in Fz[k]["trace"] for k in keys))
        fc_fail = (sum(P[k]["trace"].get("final_check", {}).get("passed") is False for k in keys),
                   sum(Fz[k]["trace"].get("final_check", {}).get("passed") is False for k in keys))
        retries = sum(1 for k in keys for s in P[k]["trace"]["steps"] if s.get("format_ok") is False)
        retries_f = sum(1 for k in keys for s in Fz[k]["trace"]["steps"] if s.get("format_ok") is False)
        print(f"D: n={n} same pred {same_pred}, same abstain decision {same_abst}, same calls {same_calls}, "
              f"same plan (1st LLM call) {same_plan}, empty pred port/frozen {empty}")
        print(f"   early abstain (bridge rule) port/frozen {early}; final check failed port/frozen {fc_fail}; "
              f"extract steps with format_ok=False port/frozen {retries}/{retries_f}")
        print(f"   plan length (port, frozen) counts: {dict(nsteps)}")
