import collections
import json
import os
import sys

from PIL import Image

root = sys.argv[1]
qs = [json.loads(l) for l in open(os.path.join(root, "test_questions.jsonl"))]
sz = [Image.open(os.path.join(root, q["image"])).size for q in qs]
px = sorted(w * h for w, h in sz)
print(len(qs), "min", px[0], "med", px[len(px) // 2], "max", px[-1], "n>4M", sum(p > 4e6 for p in px))
print(collections.Counter(q["category"] for q in qs))
print(collections.Counter(q["label"] for q in qs))
rel = [q for q in qs if q["category"] == "relative_position"][0]
print(rel["text"])
print(open(os.path.join(root, rel["image"].rsplit(".", 1)[0] + ".json")).read())
missing = [q["image"] for q in qs if not os.path.exists(os.path.join(root, q["image"].rsplit(".", 1)[0] + ".json"))]
print("missing annotations:", len(missing))
