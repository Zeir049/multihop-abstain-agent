"""Evidence-first re-answer: does dropping the pre-committed reasoning let DeepEyes use its crop?

For every item where Native made a tool call, using the model's own first crop:
  two_image : fresh letter query on [full image, crop] + question, no prior reasoning
  strip     : Native's first turn with the <think> removed (tool call kept), crop returned
              as usual, model continues its own loop
For Native-wrong items the same two conditions are also run with the ground-truth crop
(pad 0.25) as an upper bound.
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
from oracle_run import TOOL_RESPONSE, continue_loop, oracle_box, resize_crop  # noqa: E402


def two_image_query(llm, processor, full, crop, problem, options, params):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Full image:"},
                {"type": "image", "image": full},
                {"type": "text", "text": "Zoomed-in view of a region of the same image:"},
                {"type": "image", "image": crop},
                {"type": "text", "text": problem + hr.LETTER_PROMPT},
            ],
        },
    ]
    em, tmp = hr.convert_openai_messages_to_vllm(messages)
    try:
        out = llm.generate([hr.build_prompt_inputs(processor, em)], [params], use_tqdm=False)[0]
    finally:
        hr.cleanup_temp_paths(tmp)
    o = out.outputs[0]
    op = hr.option_probs(o.logprobs[0], options) if o.logprobs else {"probs": {}, "covered_mass": 0.0}
    ranked = sorted(op["probs"].items(), key=lambda kv: -kv[1])
    pred, _ = hr.judge_letter(o.text, options)
    return {"pred": pred, "probs": op["probs"], "margin": (ranked[0][1] - ranked[1][1]) if len(ranked) > 1 else 0.0,
            "prompt_tokens": len(out.prompt_token_ids)}


def strip_run(llm, processor, pil_img, problem, payload, crop, params, max_turns):
    call_only = f"{hr.START_TOKEN}\n{json.dumps(payload)}\n{hr.END_TOKEN}"
    messages = [
        {"role": "system", "content": hr.SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": problem + hr.USER_PROMPT}]},
        {"role": "assistant", "content": call_only},
        {"role": "user", "content": TOOL_RESPONSE(crop)},
    ]
    response, status, calls = continue_loop(llm, processor, pil_img, messages, params, max_turns)
    return response, status, calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_pixels", type=int, default=8400000)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--max_turns", type=int, default=4)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    hr.args = args = ap.parse_args()

    recs = [json.loads(l) for l in open(args.results, encoding="utf-8") if l.strip()]
    sel = [r for r in recs if r["native"]["turns"] and r["native"]["turns"][0]["bbox"] is not None]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["doc_id"] for l in open(args.out, encoding="utf-8") if l.strip()}
    items = {i["doc_id"]: i for i in json.load(open(os.path.join(hr.CAU, "data/vstar/val.json"), encoding="utf-8"))}

    llm = hr.LLM(
        model=args.model_path, enable_prefix_caching=True, disable_log_stats=True,
        gpu_memory_utilization=args.gpu_memory_utilization, max_model_len=args.max_model_len, max_num_seqs=1,
        limit_mm_per_prompt={"image": args.max_turns + 2},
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
            turn1 = r["native"]["turns"][0]["response"]
            payload = hr.parse_tool_payload(turn1)
            sources = [("own", payload["arguments"]["bbox_2d"])]
            if not r["native"]["correct"]:
                sources.append(("oracle", oracle_box(r["gt_boxes_model"], (rw, rh), 0.25)))
            rec = {"doc_id": r["doc_id"], "category": r["category"], "gt": r["gt"], "native_pred": r["native"]["pred"],
                   "native_correct": r["native"]["correct"], "direct_pred": r["direct"]["pred"],
                   "direct_margin": r["direct"]["margin"], "conds": {}}
            for name, box in sources:
                try:
                    crop = resize_crop(pil_img, box)
                except Exception:
                    rec["conds"][name] = {"error": True}
                    continue
                ti = two_image_query(llm, processor, pil_img, crop, r["problem"], r["options"], letter)
                p = dict(payload, arguments=dict(payload["arguments"], bbox_2d=box))
                resp, status, calls = strip_run(llm, processor, pil_img, r["problem"], p, crop, gen, args.max_turns)
                spred, _ = hr.judge_letter(hr.extract_answer_tag(resp) or resp, r["options"])
                rec["conds"][name] = {
                    "box": box,
                    "two_image": ti,
                    "strip": {"pred": spred, "status": status, "extra_calls": calls, "response": resp},
                }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            c = rec["conds"]
            print(f"[{k + 1}/{len(sel)}] {r['doc_id']} gt={r['gt']} native={r['native']['pred']} "
                  + " ".join(f"{n}:2img={v['two_image']['pred']},strip={v['strip']['pred']}" for n, v in c.items() if "error" not in v)
                  + f" {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
