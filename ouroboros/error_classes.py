"""Self-print accuracy of a checkpoint split by the true value of the weight (-1, 0, +1).

Prints every weight greedily (as verify_tm does) and reports, for each true code, the fraction
printed correctly; writes error_classes.json next to the checkpoint."""
from __future__ import annotations

import argparse
import json
import os

import torch

from .verify_tm import load, self_print


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    model, _ = load(a.ckpt)
    printed, _, _ = self_print(model)
    true = model.codes().cpu()
    out = {"exact": float((printed == true).float().mean()), "n": true.numel(), "by_true_value": {}}
    for v in range(-model.cfg.k, model.cfg.k + 1):
        m = true == v
        if m.any():
            out["by_true_value"][str(v)] = {"n": int(m.sum()), "correct": float((printed[m] == v).float().mean())}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(os.path.dirname(a.ckpt), "error_classes.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
