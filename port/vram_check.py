"""Where do the per-run VRAM peaks differ? Per-item peak (whole device, nvidia-smi poll) vs input length, per run."""
import json

R = "/root/vtool/port/runs/dev3full_local_"
for c in ("D", "P1FIX", "P1", "P0", "SOFTFIX", "DNOQENT", "DNOEARLY", "A"):
    try:
        rs = [json.loads(l) for l in open(f"{R}{c}.jsonl", encoding="utf-8")]
    except FileNotFoundError:
        continue
    v = [float(r.get("peak_vram_gb") or 0) for r in rs]
    if not any(v):
        print(c, "no per-item vram"); continue
    first = v[:20]
    lo = [x for r, x in zip(rs, v) if r["ctx_need_max"] <= 2000]
    hi = [x for r, x in zip(rs, v) if r["ctx_need_max"] > 2000]
    print(f"{c:9s} min {min(v):.2f} median {sorted(v)[len(v)//2]:.2f} max {max(v):.2f} | first 20 max {max(first):.2f} "
          f"| items ctx<=2000 max {max(lo) if lo else 0:.2f} (n={len(lo)}) ctx>2000 max {max(hi) if hi else 0:.2f} (n={len(hi)})")
