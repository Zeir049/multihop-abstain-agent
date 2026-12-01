"""Go/no-go headroom run for DeepEyes on V*.

Per item it records:
  1. Native tool-use trajectory (CauAudit's DeepEyes loop, 4-bit, letter-based scoring)
  2. Direct answer on the full image (letter prompt, option probabilities)
  3. Crop-only answer for every crop the model requested (same letter prompt)
plus the V* ground-truth boxes rescaled into the model's image frame, so the
analysis step can ask "did the crop contain the target, and could the model
answer from the crop alone?"
"""

import argparse
import json
import math
import os
import re
import sys
import time
import traceback

from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams

CAU = os.environ.get("CAUAUDIT", os.path.expanduser("~/vtool/ext/CauAudit"))
sys.path.insert(0, CAU)

from eval.core.image_utils import smart_resize_with_label  # noqa: E402
from eval.core.judge import extract_answer_tag  # noqa: E402
from eval.core.vllm_utils import build_prompt_inputs, cleanup_temp_paths, convert_openai_messages_to_vllm  # noqa: E402
from eval.deepeyes_eval_tool import END_TOKEN, START_TOKEN, SYSTEM_PROMPT, USER_PROMPT, parse_tool_payload  # noqa: E402

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
LETTER_PROMPT = "\nAnswer with the option's letter from the given choices directly."
LETTERS = "ABCDEFGH"


def parse_options(problem: str) -> dict[str, str]:
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"\(([A-H])\)\s*([^\n]+)", problem)}


def judge_letter(pred: str, options: dict[str, str]) -> tuple[str, str]:
    """Map a free-form answer to an option letter without an LLM judge."""
    text = (pred or "").strip()
    if not text:
        return "", "empty"
    m = re.match(r"^\s*\(?([A-H])\)?(?:[\.\s:,]|$)", text)
    if m and m.group(1) in options:
        return m.group(1), "letter"
    m = re.search(r"\(([A-H])\)", text)
    if m and m.group(1) in options:
        return m.group(1), "letter_paren"
    low = text.lower()
    hits = [k for k, v in options.items() if re.search(r"\b" + re.escape(v.lower()) + r"\b", low)]
    if len(hits) == 1:
        return hits[0], "option_text"
    return "", "unresolved"


def option_probs(logprob_dict, options: dict[str, str]) -> dict[str, float]:
    """Sum first-token probability mass for 'A' / ' A' / '(A' variants, renormalise over options."""
    mass = {k: 0.0 for k in options}
    for lp in logprob_dict.values():
        tok = (lp.decoded_token or "").strip().lstrip("(").rstrip(").")
        if tok in mass:
            mass[tok] += math.exp(lp.logprob)
    total = sum(mass.values())
    covered = total
    if total > 0:
        mass = {k: v / total for k, v in mass.items()}
    return {"probs": mass, "covered_mass": covered}


def load_gt(raw_root: str, image_rel: str):
    with open(os.path.join(raw_root, os.path.splitext(image_rel)[0] + ".json"), encoding="utf-8") as f:
        ann = json.load(f)
    return ann["target_object"], ann["bbox"]


def letter_query(llm, processor, image, problem, options, params):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": problem + LETTER_PROMPT}]},
    ]
    eval_messages, temp_paths = convert_openai_messages_to_vllm(messages)
    try:
        out = llm.generate([build_prompt_inputs(processor, eval_messages)], [params], use_tqdm=False)[0]
    finally:
        cleanup_temp_paths(temp_paths)
    o = out.outputs[0]
    op = option_probs(o.logprobs[0], options) if o.logprobs else {"probs": {}, "covered_mass": 0.0}
    ranked = sorted(op["probs"].items(), key=lambda kv: -kv[1])
    letter, src = judge_letter(o.text, options)
    return {
        "text": o.text,
        "pred": letter,
        "judge_source": src,
        "probs": op["probs"],
        "covered_mass": op["covered_mass"],
        "argmax": ranked[0][0] if ranked else "",
        "margin": (ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else 0.0,
        "prompt_tokens": len(out.prompt_token_ids),
    }


def run_native(llm, processor, pil_img, problem, params, max_turns):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": problem + USER_PROMPT}]},
    ]
    turns, crops = [], []
    response = ""
    status = "success"
    prompt_tokens = gen_tokens = 0
    try:
        for _ in range(max_turns):
            eval_messages, temp_paths = convert_openai_messages_to_vllm(messages)
            try:
                out = llm.generate([build_prompt_inputs(processor, eval_messages)], [params], use_tqdm=False)[0]
            finally:
                cleanup_temp_paths(temp_paths)
            response = out.outputs[0].text
            prompt_tokens += len(out.prompt_token_ids)
            gen_tokens += len(out.outputs[0].token_ids)
            if response.count(START_TOKEN) == response.count(END_TOKEN) + 1:
                response += END_TOKEN
            turn = {"response": response, "bbox": None}
            turns.append(turn)
            if "<answer>" in response and "</answer>" in response:
                break
            payload = parse_tool_payload(response)
            bbox = (payload or {}).get("arguments", {}).get("bbox_2d")
            if not isinstance(bbox, list) or len(bbox) != 4:
                # CauAudit retries the identical prompt here; at temperature 0 that
                # reproduces the same text, so stopping gives the same outcome faster.
                status = "no_valid_call"
                break
            turn["bbox"] = bbox
            crop = pil_img.crop(tuple(bbox))
            ch, cw, _ = smart_resize_with_label(crop.height, crop.width, IMAGE_FACTOR, MIN_PIXELS, args.max_pixels)
            crop = crop.resize((cw, ch), resample=Image.Resampling.BICUBIC)
            crops.append((bbox, crop))
            messages.extend(
                [
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "<tool_response>"},
                            {"type": "image", "image": crop},
                            {"type": "text", "text": USER_PROMPT},
                            {"type": "text", "text": "</tool_response>"},
                        ],
                    },
                ]
            )
        else:
            status = "max_turns"
    except Exception:
        traceback.print_exc()
        status = "error"
    return turns, crops, response, status, prompt_tokens, gen_tokens


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--val_json", default=os.path.join(CAU, "data/vstar/val.json"))
    ap.add_argument("--raw_root", default=os.path.join(CAU, "data/raw/vstar_bench"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_pixels", type=int, default=16384 * 28 * 28)
    ap.add_argument("--max_model_len", type=int, default=24576)
    ap.add_argument("--max_images", type=int, default=6)
    ap.add_argument("--max_turns", type=int, default=6)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.78)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quant", default="bitsandbytes")
    ap.add_argument("--enforce_eager", action="store_true")
    args = ap.parse_args()

    items = json.load(open(args.val_json, encoding="utf-8"))
    if args.limit:
        items = items[: args.limit]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["doc_id"] for l in open(args.out, encoding="utf-8") if l.strip()}

    llm_kwargs = dict(
        model=args.model_path,
        enable_prefix_caching=True,
        disable_log_stats=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": args.max_images},
        mm_processor_kwargs={"max_pixels": args.max_pixels, "min_pixels": MIN_PIXELS},
        seed=42,
        enforce_eager=args.enforce_eager,
    )
    if args.quant != "none":
        llm_kwargs.update(quantization=args.quant, load_format=args.quant)
    llm = LLM(**llm_kwargs)
    processor = AutoProcessor.from_pretrained(args.model_path)
    gen_params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=42)
    letter_params = SamplingParams(temperature=0.0, max_tokens=8, logprobs=20, seed=42)

    raw_rows = [json.loads(l) for l in open(os.path.join(args.raw_root, "test_questions.jsonl"), encoding="utf-8")]
    rel_by_id = {f"{r['category']}_{r['question_id']}": r["image"] for r in raw_rows}

    with open(args.out, "a", encoding="utf-8") as fout:
        for idx, item in enumerate(items):
            doc_id = item["doc_id"]
            if doc_id in done:
                continue
            t0 = time.time()
            problem = item["problem"].split("\n", 1)[-1]
            options = parse_options(problem)
            orig = Image.open(item["images"][0]).convert("RGB")
            rh, rw, _ = smart_resize_with_label(orig.height, orig.width, IMAGE_FACTOR, MIN_PIXELS, args.max_pixels)
            pil_img = orig.resize((rw, rh))
            sx, sy = rw / orig.width, rh / orig.height
            names, gt_xywh = load_gt(args.raw_root, rel_by_id[doc_id])
            gt_boxes = [[x * sx, y * sy, (x + w) * sx, (y + h) * sy] for x, y, w, h in gt_xywh]

            turns, crops, response, status, ptok, gtok = run_native(llm, processor, pil_img, problem, gen_params, args.max_turns)
            answer = extract_answer_tag(response) or response
            pred, src = judge_letter(answer, options)

            direct = letter_query(llm, processor, pil_img, problem, options, letter_params)
            crop_only = []
            for bbox, crop in crops:
                r = letter_query(llm, processor, crop, problem, options, letter_params)
                r["bbox"] = bbox
                crop_only.append(r)

            rec = {
                "doc_id": doc_id,
                "category": item["category"],
                "problem": problem,
                "options": options,
                "gt": item["solution"],
                "image_size_model": [rw, rh],
                "image_size_orig": [orig.width, orig.height],
                "gt_objects": names,
                "gt_boxes_model": gt_boxes,
                "native": {
                    "pred": pred,
                    "judge_source": src,
                    "answer_text": answer,
                    "correct": pred == item["solution"],
                    "status": status,
                    "n_calls": len(crops),
                    "turns": turns,
                    "prompt_tokens": ptok,
                    "gen_tokens": gtok,
                },
                "direct": direct,
                "crop_only": crop_only,
                "seconds": round(time.time() - t0, 1),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            print(
                f"[{idx + 1}/{len(items)}] {doc_id} native={pred}/{item['solution']} calls={len(crops)} "
                f"direct={direct['pred']} crop_only={[c['pred'] for c in crop_only]} {rec['seconds']}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
