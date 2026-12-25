"""Print the README results rows from checkpoints and their verify.json files.

For each run: parameter count, layers, scales, LM val loss on the same 64 validation batches,
and (if verify.json exists) the self-print result of every generation."""
from __future__ import annotations

import argparse
import json
import os
import re

import torch

from .data import load_text
from .train_tm import eval_lm
from .verify_tm import load, model_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="label=runs.noindex/<run>")
    p.add_argument("--data", default="data.noindex/shakespeare.txt")
    p.add_argument("--eval_n", type=int, default=64)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--decimals", type=int, default=2)
    p.add_argument("--bad", action="store_true", help="add a column: share of prompts for which some non-value token is "
                   "strictly more likely than every value token (bad_tokens in verify.json)")
    p.add_argument("--full_vocab", action="store_true", help="add a column: the same loss with the softmax over every row of "
                   "the tied head, not only the character tokens")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    _, val_text, _ = load_text(a.data)
    print("| model | weights | layers × d | scales | self-print exact | child bit-identical | LM val loss |"
          + (" top token is not a value token |" if a.bad else "") + (" LM val loss over the whole vocabulary |" if a.full_vocab else ""))
    print("|---|---|---|---|---|---|---|" + ("---|" if a.bad else "") + ("---|" if a.full_vocab else ""))
    groups: dict[str, list[float]] = {}
    seqs = set()
    for spec in a.runs:
        label, run = spec.split("=", 1)
        model, ck = load(os.path.join(run, "ckpt.pt"))
        seqs.add(ck["args"]["seq"])
        assert len(seqs) == 1, "the runs of one table must share a context length, or their batches differ"
        val_ids = model.encode_corpus(val_text)
        loss = eval_lm(model, val_ids, ck["args"]["seq"], 32, a.eval_n)
        full = f" {eval_lm(model, val_ids, ck['args']['seq'], 32, a.eval_n, full_vocab=True):.{a.decimals}f} |" if a.full_vocab else ""
        scales = " / ".join(f"{float(s):.3g}" for s in model.scale_values())
        vp = os.path.join(run, "verify.json")
        bad = "–"
        rep = json.load(open(vp)) if os.path.exists(vp) else None
        if rep is not None and rep.get("model_sha256", model_hash(model)) != model_hash(model):
            exact, ident = "not verified (verify.json is for another checkpoint)", "–"
        elif rep is not None:  # files written before the hash existed are taken on trust
            gens = rep["generations"]
            n = gens[0].get("n_exact", round(gens[0]["exact_weights"] * model.n_params()))
            exact = f"{n:,} / {model.n_params():,}"
            if "bad_tokens" in gens[0]:
                bad = f"{100 * gens[0]['bad_tokens'] / gens[0].get('n_weights', model.n_params()):.1f} %"
            ident = f"yes ({len(gens)} generation{'s' if len(gens) > 1 else ''})" if all(g["bit_identical"] for g in gens) else "no"
        elif not ck["args"].get("init_circuit"):
            exact, ident = "– (no self-print training)" if ck["args"].get("lam", 1.0) == 0 else "not verified", "–"
        else:
            exact, ident = "not verified", "–"
        print(f"| {label} | {model.n_params():,} | {model.cfg.n_layer} × {model.cfg.d} | {scales} | {exact} | {ident} | {loss:.{a.decimals}f} |"
              + (f" {bad} |" if a.bad else "") + full)
        groups.setdefault(re.sub(r", seed \d+", "", label), []).append(loss)  # rows that differ only in the seed
    for name, v in groups.items():
        if len(v) > 1:
            print(f"\n{name}: mean {sum(v) / len(v):.3f}, min {min(v):.3f}, max {max(v):.3f} over {len(v)} seeds")
    means = {k: sum(v) / len(v) for k, v in groups.items() if len(v) > 1}
    if len(means) == 2:
        (k1, m1), (k2, m2) = means.items()
        print(f"difference of means ({k1} minus {k2}): {m1 - m2:.3f}")


if __name__ == "__main__":
    main()
