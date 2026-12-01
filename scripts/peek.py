import json
import sys

for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    n = r["native"]
    print(r["doc_id"], "size", r["image_size_model"], "gt", [[round(v) for v in b] for b in r["gt_boxes_model"]])
    print("  native", n["status"], n["judge_source"], repr(n["answer_text"][:60]), "ptok", n["prompt_tokens"], "gtok", n["gen_tokens"])
    for t in n["turns"]:
        print("   turn:", repr(t["response"][:300]))
    d = r["direct"]
    print("  direct", d["pred"], {k: round(v, 3) for k, v in d["probs"].items()}, "mass", round(d["covered_mass"], 3), repr(d["text"]))
    for c in r["crop_only"]:
        print("  crop", c["bbox"], c["pred"], {k: round(v, 3) for k, v in c["probs"].items()}, "mass", round(c["covered_mass"], 3), repr(c["text"]))
