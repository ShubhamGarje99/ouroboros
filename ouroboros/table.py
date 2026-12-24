"""Print the README results rows from checkpoints and their verify.json files.

For each run: parameter count, layers, scales, LM val loss on the same 64 validation batches,
and (if verify.json exists) the self-print result of every generation."""
from __future__ import annotations

import argparse
import json
import os

import torch

from .data import load_text
from .train_tm import eval_lm
from .verify_tm import load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="label=runs.noindex/<run>")
    p.add_argument("--data", default="data.noindex/shakespeare.txt")
    p.add_argument("--eval_n", type=int, default=64)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--decimals", type=int, default=2)
    p.add_argument("--bad", action="store_true", help="add a column: share of prompts whose most likely token over "
                   "the whole vocabulary is not a value token (bad_tokens in verify.json)")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    _, val_text, _ = load_text(a.data)
    print("| model | weights | layers × d | scales | self-print exact | child bit-identical | LM val loss |"
          + (" top token is not a value token |" if a.bad else ""))
    print("|---|---|---|---|---|---|---|" + ("---|" if a.bad else ""))
    groups: dict[str, list[float]] = {}
    for spec in a.runs:
        label, run = spec.split("=", 1)
        model, ck = load(os.path.join(run, "ckpt.pt"))
        loss = eval_lm(model, model.encode_corpus(val_text), ck["args"]["seq"], 32, a.eval_n)
        scales = " / ".join(f"{float(s):.3g}" for s in model.scale_values())
        vp = os.path.join(run, "verify.json")
        bad = "–"
        if os.path.exists(vp):
            gens = json.load(open(vp))["generations"]
            n = gens[0].get("n_exact", round(gens[0]["exact_weights"] * model.n_params()))
            exact = f"{n:,} / {model.n_params():,}"
            if "bad_tokens" in gens[0]:
                bad = f"{100 * gens[0]['bad_tokens'] / gens[0]['n_weights']:.1f} %"
            ident = f"yes ({len(gens)} generation{'s' if len(gens) > 1 else ''})" if all(g["bit_identical"] for g in gens) else "no"
        elif not ck["args"].get("init_circuit"):
            exact, ident = "– (no self-print training)" if ck["args"].get("lam", 1.0) == 0 else "not verified", "–"
        else:
            exact, ident = "not verified", "–"
        print(f"| {label} | {model.n_params():,} | {model.cfg.n_layer} × {model.cfg.d} | {scales} | {exact} | {ident} | {loss:.{a.decimals}f} |"
              + (f" {bad} |" if a.bad else ""))
        groups.setdefault(label.split(", seed")[0], []).append(loss)
    for name, v in groups.items():
        if len(v) > 1:
            print(f"\n{name}: mean {sum(v) / len(v):.3f}, min {min(v):.3f}, max {max(v):.3f} over {len(v)} seeds")
    means = {k: sum(v) / len(v) for k, v in groups.items() if len(v) > 1}
    if len(means) == 2:
        (k1, m1), (k2, m2) = means.items()
        print(f"difference of means ({k1} minus {k2}): {m1 - m2:.3f}")


if __name__ == "__main__":
    main()
