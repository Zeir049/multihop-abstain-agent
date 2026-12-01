"""Signed code vs earlier runs on the same 40 items (dev3 first 20 pairs, Ollama sequential): behaviour unchanged?"""
import json

R = "/root/vtool/port/runs/"
L = lambda p: {(r["id"], r["answerable"]): r for r in map(json.loads, open(R + p, encoding="utf-8"))}  # noqa: E731
for c, old in [("D", "dev3full_local_D.jsonl"), ("P1", "dev3full_local_P1.jsonl"), ("P1FIX", "dev3full_local_P1FIX.jsonl"),
               ("SOFTFIX", "dev3_p20_seq_SOFTFIX.jsonl"), ("P0", "dev3_p20_seq_P0.jsonl"), ("DNOQENT", "dev3_p20_seq_DNOQENT.jsonl"),
               ("DNOEARLY", "dev3_p20_seq_DNOEARLY.jsonl"), ("A", "dev3_p20_seq_A.jsonl")]:
    new, o = L(f"dev3_p20_sig_{c}.jsonl"), L(old)
    ks = list(new)
    print(f"{c:9s} signed vs {old}: same pred {sum(new[k]['pred'] == o[k]['pred'] for k in ks)}/{len(ks)}, "
          f"same calls {sum(new[k]['calls'] == o[k]['calls'] for k in ks)}/{len(ks)}")
