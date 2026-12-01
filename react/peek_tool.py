import json
import os
import sys

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pilot import SEARCH_TOOL, TOOL_SYSTEM  # noqa: E402

tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/vtool/models/Qwen2.5-7B-Instruct-AWQ"))
print(tok.apply_chat_template([{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": "Q?"}],
                              tools=[SEARCH_TOOL], tokenize=False, add_generation_prompt=True))
R = [json.loads(l) for l in open(os.path.expanduser("~/vtool/react/results/tool.jsonl"))]
print("ids unique:", len({r["id"] for r in R}), "of", len(R), "| id+answerable unique:", len({(r["id"], r["answerable"]) for r in R}))
for r in R[:4]:
    print(repr(r["final"]), "| first:", repr(r["first_content"][:120]))
T = [json.loads(l) for l in open(os.path.expanduser("~/vtool/react/results/text.jsonl"))]
for r in T[:6]:
    print("TEXT", r["answerable"], repr(r["answer"]), "->", repr(r["final"]), "| searches", [s["query"] for s in r["searches"]])
