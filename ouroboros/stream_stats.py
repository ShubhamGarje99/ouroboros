"""Per-layer statistics of the residual stream on ordinary text, for a checkpoint or a freshly
installed circuit.

Why this exists.  The 6 x 192 self-printer trains badly (PAPER Section 4.5).  Two suspects:

1. The copy circuit's identity units are damped on text, not switched off: each subtracts the two
   text markers before its GELU.  GELU of a negative number is small but not zero, and all but one
   circuit unit write to the readout coordinate A (the last writes Z), so the leaks add up there.
   No free weight can read A, but every later RMSNorm divides by a norm that includes it.
2. The MLP is gated by the attention output, hid = GELU(W1 h) * (1 + G a), so a block's output is a
   product of several weight matrices; with ternary weights at a fixed scale s each matrix has gain
   about s * sqrt(p * d), with p the fraction of non-zero weights (one third in a freshly installed
   circuit model at the default --free_density 0.5, about 0.62 in a fresh plain model with its scale
   pinned), which grows
   with the width.

For the residual before layer 0 and after each layer, over text positions >= 3, this prints the
mean of x[A], the RMS of the free coordinates, the share of the squared norm in the 7 reserved
coordinates, the RMS of the attention output, of the gate G a and of the MLP output, and the
entropy of the attention weights as a fraction of uniform attention's (1.0 = uniform).
The attention and MLP output RMS are over all d coordinates, so for a circuit model layer 0's MLP
column includes the circuit's write to A.  The entropy is averaged over query positions >= 16, so
every query has at least 16 positions to attend to; for a circuit model layer 0's entropy is 1.0 by
construction (its queries read only the marker J, which is zero on text).  Everything is measured
on one batch.  For a model without the circuit the two reserved-coordinate columns mean nothing.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from .circuit import install_copy_circuit
from .data import load_text
from .tm import TableGPT, TConfig
from .train_tm import text_batch
from .verify_tm import load


@torch.no_grad()
def stream_stats(model: TableGPT, ids, seq: int, batch: int, seed: int = 0) -> list[dict]:
    was, dev = model.training, model.T.device
    model.eval()
    d = model.cfg.d
    A = d - 6
    x, _ = text_batch(ids, seq, batch, torch.Generator().manual_seed(seed), dev)
    trace: list = []
    model(x, head=slice(0, model.C), trace=trace)
    model.train(was)
    rms = lambda t: float(t[:, 3:].pow(2).mean().sqrt())   # positions 0-2 carry no text marker
    out = []
    for i, st in enumerate(trace):
        r = st["x"][:, 3:]
        free, res = r[..., : d - 7], r[..., d - 7:]
        h_free = free * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6)
        rec = {"after": "embedding" if i == 0 else f"layer {i - 1}",
               "A_mean": float(r[..., A].mean()), "A_std": float(r[..., A].std()),
               "free_rms": float(free.pow(2).mean().sqrt()),
               "reserved_share": float((res.pow(2).sum(-1) / r.pow(2).sum(-1)).mean()),
               "free_rms_after_norm": float(h_free.pow(2).mean().sqrt())}
        if i > 0:
            # attention sharpness: entropy of each head's weights over the positions it may attend to,
            # as a fraction of the entropy of uniform attention (1.0 = uniform, 0.0 = one position)
            q, k = st["q"], st["k"]
            Tn = q.shape[2]
            att = (q @ k.transpose(-1, -2)) / q.shape[-1] ** 0.5
            mask = torch.ones(Tn, Tn, dtype=torch.bool, device=dev).tril(-1 if model.cfg.strict_causal else 0)
            mask[0, 0] = True
            p = att.masked_fill(~mask, float("-inf")).softmax(-1)
            skip = min(16, Tn // 2)  # leave out the first positions, which have few positions to attend to
            ent = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)[..., max(skip, 2):]
            n = mask.sum(-1)[max(skip, 2):].float()
            rec.update({"attn_rms": rms(st["a"]), "gate_rms": rms(st["gate"]), "mlp_rms": rms(st["mlp"]),
                        "attn_entropy": float((ent / n.log()).mean())})
        out.append(rec)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt", nargs="?", help="checkpoint or .npz; omit to measure a freshly installed circuit")
    p.add_argument("--data", default="data.noindex/tinystories.txt")
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=8)
    p.add_argument("--block", type=int, default=256)
    p.add_argument("--free_scale", type=float, default=0.15)
    p.add_argument("--free_density", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0, help="seed of the batch of text windows")
    p.add_argument("--out", default=None, help="write the rows as JSON here")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    train_text, val_text, chars = load_text(a.data)
    del train_text
    if a.ckpt:
        model, ck = load(a.ckpt, "cpu")
        seq = ck["args"]["seq"]
        name = a.ckpt
        assert chars == model.cfg.chars, "pass the corpus the model was trained on with --data"
        setup = {"checkpoint": a.ckpt}
    else:
        cfg = TConfig(chars=chars, d=a.d, n_layer=a.n_layer, n_head=a.n_head, block_size=a.block,
                      strict_causal=True, n_scale=2)
        model = TableGPT(cfg)
        install_copy_circuit(model, seed=0, scale=1.0, free_density=a.free_density, free_scale=a.free_scale)
        seq = a.block
        name = f"installed circuit, {a.n_layer} x {a.d}, free scale {float(model.scale_values()[1]):.3f}"
        setup = {"n_head": a.n_head, "free_density": a.free_density, "install_seed": 0}
    setup.update({"data": os.path.basename(a.data), "d": model.cfg.d, "n_layer": model.cfg.n_layer,
                  "block": model.cfg.block_size, "seq": seq, "batch": a.batch, "batch_seed": a.seed,
                  "scales": [round(float(v), 4) for v in model.scale_values()]})
    rows = stream_stats(model, model.encode_corpus(val_text), seq, a.batch, a.seed)
    print(f"{name}: {model.n_params():,} weights")
    print("| residual after | x[A] mean | free-coordinate RMS | share of norm in reserved | attention out RMS | gate RMS | MLP out RMS | attention entropy / uniform |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        extra = (f"{r['attn_rms']:.2f} | {r['gate_rms']:.2f} | {r['mlp_rms']:.2f} | {r['attn_entropy']:.2f}"
                 if "attn_rms" in r else "– | – | – | –")
        print(f"| {r['after']} | {r['A_mean']:.2f} | {r['free_rms']:.3f} | {100 * r['reserved_share']:.1f} % | {extra} |")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"model": name, "weights": model.n_params(), **setup, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
