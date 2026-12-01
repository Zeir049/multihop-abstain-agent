"""Figure for the team proposal: full image with target box + the zoomed crop."""

import json
import sys

from PIL import Image, ImageDraw

val, doc_id, box, out = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")], sys.argv[4]
item = {i["doc_id"]: i for i in json.load(open(val, encoding="utf-8"))}[doc_id]
img = Image.open(item["images"][0]).convert("RGB").resize((2240, 1512))

crop = img.crop(box)
H = 520
full = img.copy()
d = ImageDraw.Draw(full)
d.rectangle(box, outline=(230, 40, 40), width=10)
full = full.resize((int(full.width * H / full.height), H))
crop = crop.resize((int(crop.width * H / crop.height), H), Image.Resampling.BICUBIC)

gap = 24
canvas = Image.new("RGB", (full.width + gap + crop.width, H), "white")
canvas.paste(full, (0, 0))
canvas.paste(crop, (full.width + gap, 0))
ImageDraw.Draw(canvas).rectangle([full.width + gap, 0, canvas.width - 1, H - 1], outline=(230, 40, 40), width=4)
canvas.save(out)
print(canvas.size)
