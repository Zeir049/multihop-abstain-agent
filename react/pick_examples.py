import json
import os

D = os.path.expanduser("~/vtool/react/results")
L = lambda c: {(r["id"], r["answerable"]): r for r in map(json.loads, open(os.path.join(D, c + ".jsonl"), encoding="utf-8"))}
tool, noabs, text = L("tool"), L("text_noabs"), L("text")
for (i, ans), r in text.items():
    if not ans:
        continue
    u = noabs[(i, False)]
    if r["correct"] and not u["abstained"] and not tool[(i, True)]["searches"]:
        print("Q:", r["question"])
        print("  gold:", r["answer"])
        print("  tool strict (answerable):", repr(tool[(i, True)]["final"]), "searches", len(tool[(i, True)]["searches"]))
        print("  text strict (answerable):", repr(r["final"]), [s["query"] for s in r["searches"]])
        print("  text noabs (unanswerable twin):", repr(u["final"]), [s["query"] for s in u["searches"]])
        print("  text strict (unanswerable twin):", repr(text[(i, False)]["final"]))
