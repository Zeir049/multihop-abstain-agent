import json
import sys

ids = sys.argv[2:]
base = {json.loads(l)["doc_id"]: json.loads(l) for l in open(sys.argv[1], encoding="utf-8")}
orc = {json.loads(l)["doc_id"]: json.loads(l) for l in open(sys.argv[1].replace("vstar_deepeyes_bnb4", "oracle_wrong"), encoding="utf-8")}
ra = {json.loads(l)["doc_id"]: json.loads(l) for l in open(sys.argv[1].replace("vstar_deepeyes_bnb4", "reanswer"), encoding="utf-8")}
for d in ids:
    r = base[d]
    print("==", d, r["problem"].replace("\n", " | "), "gt", r["gt"], "size", r["image_size_model"], "gtbox", [[round(v) for v in b] for b in r["gt_boxes_model"]])
    for t in r["native"]["turns"]:
        print("  native turn:", t["response"][:400].replace("\n", " "))
    print("  direct", r["direct"]["pred"], {k: round(v, 2) for k, v in r["direct"]["probs"].items()})
    for c in r["crop_only"]:
        print("  crop", c["bbox"], c["pred"], {k: round(v, 2) for k, v in c["probs"].items()})
    if d in orc:
        v = orc[d]["variants"][0]
        print("  oracle box", v["box"], "in-context", v["pred"], "|", v["final_response"][:200].replace("\n", " "))
    if d in ra:
        for n, c in ra[d]["conds"].items():
            if "error" not in c:
                print("  reanswer", n, "2img", c["two_image"]["pred"], "strip", c["strip"]["pred"], "|", c["strip"]["response"][:200].replace("\n", " "))
