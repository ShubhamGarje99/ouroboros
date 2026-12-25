"""Summarise the first-version (memorising) runs: for each run, the last and best self-print
accuracy in its log, the share of the most common weight value, and how many rows are all zeros.

Reads runs.noindex/r*/{log.json,ckpt.pt} (the author's checkpoints) and writes
results/runs/v0_summary.json.  Run from the repository root:
    .venv/bin/python scripts/v0_summary.py
"""
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ouroboros.model import GPT, Config  # noqa: E402

out = []
for d in sorted(glob.glob("runs.noindex/r*/"), key=lambda p: int("".join(c for c in os.path.basename(p[:-1]).split("_")[0] if c.isdigit()))):
    name = os.path.basename(d[:-1])
    log = json.load(open(d + "log.json"))
    ck = torch.load(d + "ckpt.pt", map_location="cpu")
    rec = {"run": name, "levels": 2 * ck["cfg"]["k"] + 1, "sparsity": ck["cfg"].get("sparsity", 0.0),
           "frozen_target": bool(ck["args"].get("frozen_target", False)), "evals": len(log), "last_step": log[-1]["step"],
           "acc_last": round(log[-1]["val_acc"], 4), "acc_best": round(max(r["val_acc"] for r in log), 4),
           "rows_exact_best": round(max(r["row_exact"] for r in log), 4), "lm_val_last": round(log[-1]["lm_val"], 4)}
    try:
        m = GPT(Config(**ck["cfg"]))
        m.load_state_dict(ck["model"])
        counts, rows, zero_rows = {}, 0, 0
        for _, mat in m.matrices():
            q = mat.q()
            for v, c in zip(*[t.tolist() for t in torch.unique(q, return_counts=True)]):
                counts[v] = counts.get(v, 0) + c
            rows += q.shape[0]
            zero_rows += int((q == 0).all(1).sum())
        n = sum(counts.values())
        rec.update({"weights": n, "share_most_common_value": round(max(counts.values()) / n, 4),
                    "share_zero": round(counts.get(0, 0) / n, 4), "all_zero_rows": round(zero_rows / rows, 4)})
    except Exception as e:  # the earliest checkpoints predate the final layout
        rec["checkpoint"] = f"not loadable with the current model.py ({type(e).__name__})"
        rec["share_zero"] = round(log[-1]["frac_zero"], 4)
    out.append(rec)
    print(rec)
json.dump(out, open("results/runs/v0_summary.json", "w"), indent=1)
