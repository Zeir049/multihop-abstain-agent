"""Pool leak check of agent/check_pool_leaks.py (same definition), run on dev4 and conf1 only (eval/design sets not touched).
Prints counts only (no predictions involved). Also the builder's title/text leak count (build_eval.pool_leaks)."""
import json, re, sys
sys.path.insert(0, "/root/vtool/eval")
from build_eval import load_pairs, missing_paras, pool_leaks  # noqa: E402
from scoring import normalize  # noqa: E402

def has(text, ans):
    a = normalize(ans)
    return bool(a) and re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", normalize(text)) is not None

pairs = load_pairs("/root/vtool/ext/musique/musique_full_v1.0_train.jsonl")[0]
out = {}
for name in ("dev4", "conf1"):
    d = f"/root/vtool/next/{name}"
    items = [json.loads(l) for l in open(f"{d}/items.jsonl", encoding="utf-8")]
    pools = {p["pool_id"]: p for p in map(json.loads, open(f"{d}/pools.jsonl", encoding="utf-8"))}
    n = own = pool = pool_only = final_hop = 0
    for it in items:
        if it["answerable"]:
            continue
        r = pairs[it["id"]]
        miss_idx = {p["idx"] for p in missing_paras(r)}
        hops = [s for s in r[True]["question_decomposition"] if s.get("paragraph_support_idx") in miss_idx]
        if not hops:
            continue
        n += 1
        ans = [s["answer"] for s in hops]
        own_txt = " ".join(p["title"] + " " + p["paragraph_text"] for p in r[False]["paragraphs"])
        pool_txt = " ".join(p["title"] + " " + p["paragraph_text"] for p in pools[it["pool_id"]]["paragraphs"])
        o, q = any(has(own_txt, a) for a in ans), any(has(pool_txt, a) for a in ans)
        own += o; pool += q
        if q and not o:
            pool_only += 1
            final_hop += hops[-1] is r[True]["question_decomposition"][-1]
    title_text = sum(len(pool_leaks(p["members"], pairs)) for p in pools.values() if not p["answerable"])
    out[name] = {"unanswerable_checked": n, "removed_hop_answer_in_own_paragraphs": own, "in_pool": pool,
                 "pool_only_new_from_pooling": pool_only, "pool_only_final_hop": final_hop,
                 "builder_title_or_text_leaks": title_text}
print(json.dumps(out, indent=1))
json.dump(out, open("/root/vtool/next/docs/leak_check.json", "w"), indent=1)
