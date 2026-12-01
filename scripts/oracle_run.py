"""Oracle check for the bad-crop (C) cell.

For each selected item, replay DeepEyes' own first turn but rewrite its tool call to a
ground-truth box (union of target boxes, padded) and return that crop as the observation.
The model then continues its own loop. If the right crop, seen in context, fixes the
answer, a label-free re-crop for those items has headroom; if not, C is not fixable by
crop choice alone.
"""

import argparse
import json
import os
import sys
import time

from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import headroom_run as hr  # noqa: E402
from headroom_analyze import coverage  # noqa: E402

TOOL_RESPONSE = lambda crop: [  # noqa: E731
    {"type": "text", "text": "<tool_response>"},
    {"type": "image", "image": crop},
    {"type": "text", "text": hr.USER_PROMPT},
    {"type": "text", "text": "</tool_response>"},
]


def oracle_box(gt_boxes, size, pad, min_side=56):
    w, h = size
    x1, y1 = min(b[0] for b in gt_boxes), min(b[1] for b in gt_boxes)
    x2, y2 = max(b[2] for b in gt_boxes), max(b[3] for b in gt_boxes)
    bw, bh = max(x2 - x1, min_side), max(y2 - y1, min_side)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = bw * (0.5 + pad), bh * (0.5 + pad)
    return [int(max(0, cx - hw)), int(max(0, cy - hh)), int(min(w, cx + hw)), int(min(h, cy + hh))]


def rewrite_call(text, box):
    head, rest = text.split(hr.START_TOKEN, 1)
    raw, tail = rest.split(hr.END_TOKEN, 1)
    payload = json.loads(raw.strip())
    payload["arguments"]["bbox_2d"] = box
    return f"{head}{hr.START_TOKEN}\n{json.dumps(payload)}\n{hr.END_TOKEN}{tail}"


def resize_crop(img, box):
    crop = img.crop(tuple(box))
    ch, cw, _ = hr.smart_resize_with_label(crop.height, crop.width, hr.IMAGE_FACTOR, hr.MIN_PIXELS, hr.args.max_pixels)
    return crop.resize((cw, ch), resample=Image.Resampling.BICUBIC)


def continue_loop(llm, processor, pil_img, messages, params, max_turns):
    response, status, calls = "", "success", 0
    for _ in range(max_turns):
        em, tmp = hr.convert_openai_messages_to_vllm(messages)
        try:
            out = llm.generate([hr.build_prompt_inputs(processor, em)], [params], use_tqdm=False)[0]
        finally:
            hr.cleanup_temp_paths(tmp)
        response = out.outputs[0].text
        if response.count(hr.START_TOKEN) == response.count(hr.END_TOKEN) + 1:
            response += hr.END_TOKEN
        if "<answer>" in response and "</answer>" in response:
            break
        bbox = (hr.parse_tool_payload(response) or {}).get("arguments", {}).get("bbox_2d")
        if not isinstance(bbox, list) or len(bbox) != 4:
            status = "no_valid_call"
            break
        try:
            crop = resize_crop(pil_img, bbox)
        except Exception:
            status = "error"
            break
        calls += 1
        messages += [{"role": "assistant", "content": response}, {"role": "user", "content": TOOL_RESPONSE(crop)}]
    else:
        status = "max_turns"
    return response, status, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pads", default="0.25,1.0")
    ap.add_argument("--select", default="wrong", choices=["wrong", "correct", "all"])
    ap.add_argument("--max_pixels", type=int, default=8400000)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--max_turns", type=int, default=5)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    hr.args = args = ap.parse_args()
    pads = [float(p) for p in args.pads.split(",")]

    recs = [json.loads(l) for l in open(args.results, encoding="utf-8") if l.strip()]
    sel = [
        r for r in recs
        if r["native"]["turns"] and r["native"]["turns"][0]["bbox"] is not None
        and (args.select == "all" or (args.select == "wrong") != r["native"]["correct"])
    ]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["doc_id"] for l in open(args.out, encoding="utf-8") if l.strip()}
    items = {i["doc_id"]: i for i in json.load(open(os.path.join(hr.CAU, "data/vstar/val.json"), encoding="utf-8"))}

    llm = LLM(
        model=args.model_path, enable_prefix_caching=True, disable_log_stats=True,
        gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len, max_num_seqs=1,
        limit_mm_per_prompt={"image": args.max_turns + 1},
        mm_processor_kwargs={"max_pixels": args.max_pixels, "min_pixels": hr.MIN_PIXELS},
        seed=42, enforce_eager=True, quantization="bitsandbytes", load_format="bitsandbytes",
    )
    processor = AutoProcessor.from_pretrained(args.model_path)
    gen = SamplingParams(temperature=0.0, max_tokens=2048, seed=42)
    letter = SamplingParams(temperature=0.0, max_tokens=8, logprobs=20, seed=42)

    with open(args.out, "a", encoding="utf-8") as fout:
        for k, r in enumerate(sel):
            if r["doc_id"] in done:
                continue
            t0 = time.time()
            rw, rh = r["image_size_model"]
            pil_img = Image.open(items[r["doc_id"]]["images"][0]).convert("RGB").resize((rw, rh))
            orig_cov = max(
                (min(coverage(g, c["bbox"], (rw, rh)) for g in r["gt_boxes_model"]) for c in r["crop_only"]), default=0.0
            )
            rec = {"doc_id": r["doc_id"], "category": r["category"], "gt": r["gt"], "native_pred": r["native"]["pred"],
                   "native_correct": r["native"]["correct"], "orig_max_cov": orig_cov, "variants": []}
            for pad in pads:
                box = oracle_box(r["gt_boxes_model"], (rw, rh), pad)
                crop = resize_crop(pil_img, box)
                turn1 = rewrite_call(r["native"]["turns"][0]["response"], box)
                messages = [
                    {"role": "system", "content": hr.SYSTEM_PROMPT},
                    {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": r["problem"] + hr.USER_PROMPT}]},
                    {"role": "assistant", "content": turn1},
                    {"role": "user", "content": TOOL_RESPONSE(crop)},
                ]
                response, status, calls = continue_loop(llm, processor, pil_img, messages, gen, args.max_turns - 1)
                answer = hr.extract_answer_tag(response) or response
                pred, src = hr.judge_letter(answer, r["options"])
                co = hr.letter_query(llm, processor, crop, r["problem"], r["options"], letter)
                rec["variants"].append({
                    "pad": pad, "box": box, "pred": pred, "judge_source": src, "correct": pred == r["gt"],
                    "status": status, "extra_calls": calls, "final_response": response,
                    "crop_only_pred": co["pred"], "crop_only_correct": co["pred"] == r["gt"], "crop_only_margin": co["margin"],
                })
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            v = rec["variants"]
            print(f"[{k + 1}/{len(sel)}] {r['doc_id']} gt={r['gt']} native={r['native']['pred']} cov={orig_cov:.2f} "
                  + " ".join(f"pad{x['pad']}:{x['pred']}/{x['crop_only_pred']}" for x in v) + f" {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
