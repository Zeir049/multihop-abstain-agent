"""Replay P1 on one item through Ollama, printing every raw generation (to see where an empty pred comes from)."""
import sys

sys.path.insert(0, "/root/vtool/agent")
sys.path.insert(0, "/root/vtool/port")
from backend import OllamaBackend, TokenCounter  # noqa: E402
from common import SearchTool, load_split  # noqa: E402
from p1_graph import build, run_item  # noqa: E402

iid, ans = sys.argv[1], sys.argv[2] == "True"
items, pools = load_split("/root/vtool/dev3")
it = next(i for i in items if i["id"] == iid and i["answerable"] == ans)


class Show(OllamaBackend):
    def complete(self, prompt, max_tokens, stop=None):
        out = super().complete(prompt, max_tokens, stop)
        print("---- generation (repr):", repr(out[0])[:600], "| gen tokens", out[2])
        return out


g = build(Show("qwen2.5-7b-pinned"), SearchTool(pools), TokenCounter("/root/vtool/models/Qwen2.5-7B-Instruct-AWQ"))
print("PRED:", repr(run_item(g, it)["pred"]))
