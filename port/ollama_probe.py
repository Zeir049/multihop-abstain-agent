"""Ollama checks for the Colab pre-run (also run locally):
  speed     one generation, timing fields from the response
  overflow  a deliberately over-long raw prompt (> num_ctx): what Ollama reports when it truncates
"""
import json
import subprocess
import sys

import requests

sys.path.insert(0, "/root/vtool/port")
from backend import TokenCounter  # noqa: E402

HOST = "http://localhost:11434"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "qwen2.5-7b-pinned"
OPTS = {"temperature": 0, "seed": 0, "num_ctx": 8192, "repeat_penalty": 1.0, "top_k": 1, "top_p": 1.0}


def gen(prompt, n, raw=True):
    j = requests.post(f"{HOST}/api/generate", json={"model": MODEL, "prompt": prompt, "raw": raw, "stream": False,
                                                    "options": {**OPTS, "num_predict": n}}, timeout=900).json()
    return j


def timing(j):
    return {k: (round(v / 1e9, 2) if k.endswith("duration") else v) for k, v in j.items() if k.endswith(("duration", "count"))}


mode = sys.argv[1]
if mode == "speed":
    print(subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout)
    j = gen("<|im_start|>user\nCount from 1 to 60, comma separated.<|im_end|>\n<|im_start|>assistant\n", 200)
    t = timing(j)
    print(t, "gen tok/s =", round(j["eval_count"] / (j["eval_duration"] / 1e9), 1))
elif mode == "overflow":
    import os
    tok_path = "/root/vtool/models/Qwen2.5-7B-Instruct-AWQ"
    counter = TokenCounter(tok_path if os.path.isdir(tok_path) else "Qwen/Qwen2.5-7B-Instruct")
    secret = "The secret code word is PELICAN-42."
    n_sent = int(sys.argv[3]) if len(sys.argv) > 3 else 900
    filler = " ".join(f"Sentence number {i} is filler text about nothing in particular." for i in range(n_sent))
    prompt = (f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{secret}\n{filler}\n"
              f"What is the secret code word stated at the very beginning? Answer with the code word only.<|im_end|>\n<|im_start|>assistant\n")
    counted = counter.raw(prompt)
    j = gen(prompt, 32)
    out = {"counted_input_tokens": counted, "num_ctx": 8192, "num_predict": 32,
           "reported_prompt_eval_count": j.get("prompt_eval_count"), "response": j.get("response"),
           "done_reason": j.get("done_reason"), "timing": timing(j)}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    log = subprocess.run(["bash", "-c", "grep -i -E 'truncat|exceed|context' /root/vtool/logs/ollama_serve.log | tail -5"],
                         capture_output=True, text=True).stdout
    print("server log lines mentioning truncation:\n" + log)
