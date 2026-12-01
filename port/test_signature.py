"""Negative tests for signature.py: a wrong variant must be caught. Uses the 20-pair runs made with the signed code
(runs/dev3_p20_sig_<COND>_trace.jsonl). Each test feeds one condition's records to another condition's checks."""
import json
import sys

sys.path.insert(0, "/root/vtool/port")
from signature import EXPECTED, check_item, check_signature  # noqa: E402

R = "/root/vtool/port/runs/dev3_p20_sig_{}_trace.jsonl"
L = lambda c: [json.loads(l) for l in open(R.format(c), encoding="utf-8")]  # noqa: E731


def caught(cond, recs):
    n = 0
    for r in recs:
        try:
            check_item(cond, r)
        except AssertionError:
            n += 1
    return n


ok = True
print("== positive: every record passes its own condition's checks")
for c in ("D", "DNOQENT", "DNOEARLY", "A", "P1", "P1FIX", "SOFTFIX", "P0", "ABSTAIN"):
    recs = L(c)
    bad = caught(c, recs)
    ok &= bad == 0
    print(f"   {c:9s} {len(recs)} records, failed {bad}, signature ids {sorted({r.get('sig') for r in recs})}")

print("== negative: records of variant X checked as condition Y (must be caught on the items where they differ)")
for run, as_cond, why in [("DNOEARLY", "D", "continued after a broken chain"),
                          ("D", "DNOEARLY", "abstained early"),
                          ("D", "DNOQENT", "question-entity exclusion fired"),
                          ("A", "D", "CoT reader instead of D's reader"),
                          ("D", "A", "D's reader instead of the CoT reader"),
                          ("P1FIX", "P1", "fix used in frozen P1")]:
    recs = L(run)
    n = caught(as_cond, recs)
    ok &= n > 0
    print(f"   {run} records checked as {as_cond} ({why}): caught {n}/{len(recs)}")

print("== negative: build-time signature mismatch")
for got, exp in [("DNOEARLY", "D"), ("A", "D"), ("DNOQENT", "D"), ("SOFTFIX", "P1FIX"), ("P1", "P1FIX")]:
    try:
        check_signature(exp, EXPECTED[got])
        print(f"   {got} built, run as {exp}: NOT caught")
        ok = False
    except AssertionError:
        print(f"   {got} built, run as {exp}: caught")
print("ALL TESTS PASSED" if ok else "SOME TEST FAILED")
