from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from .data import load_text
from .tm import TableGPT, TConfig


def text_batch(ids, seq, batch, gen, device=None):
    ix = torch.randint(0, len(ids) - seq - 1, (batch,), generator=gen)
    x = torch.stack([ids[i:i + seq] for i in ix]).long()
    y = torch.stack([ids[i + 1:i + 1 + seq] for i in ix]).long()
    return x.to(device), y.to(device)


def quine_batch(model: TableGPT, rows: torch.Tensor, cols: torch.Tensor):
    """<Q> <row r> <col c>  ->  value token at the last position."""
    dev = model.T.device
    rows, cols = rows.to(dev), cols.to(dev)
    q = model.codes()[rows, cols]
    x = torch.stack([torch.full_like(rows, model.Q), rows, model.COORD0 + cols], dim=1)
    y = (q + model.VAL0 + model.cfg.k)[:, None]
    return x, y


def scale_batch(model: TableGPT, g: int = 0):
    """<Q> <SCALE_g> -> the scale token of group g; the loss is over that group's scale tokens only
    (what the printer decodes among)."""
    x = torch.tensor([model.scale_prompt(g)], device=model.T.device)
    y = torch.tensor([int(model.scale_idx[g])], device=model.T.device)
    return x, y


def scale_loss(model: TableGPT):
    tot = 0.0
    for g in range(model.cfg.n_scale):
        x, y = scale_batch(model, g)
        tot = tot + F.cross_entropy(model(x, head=model.scale_tokens(g), last=True), y)
    return tot


def scale_ok(model: TableGPT) -> bool:
    for g in range(model.cfg.n_scale):
        x, y = scale_batch(model, g)
        if int(model(x, head=model.scale_tokens(g), last=True).argmax(-1)) != int(y):
            return False
    return True


@torch.no_grad()
def eval_lm(model, ids, seq, batch, n=8, full_vocab=False):
    """Next-character loss on n fixed validation batches.  Text is scored over the C character tokens
    only, in training and here; `full_vocab` scores it over every row of the tied head instead."""
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(1)
    tot = 0.0
    for _ in range(n):
        x, y = text_batch(ids, seq, batch, g, model.T.device)
        logits = model(x) if full_vocab else model(x, head=slice(0, model.C))
        tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()
    model.train(was)
    return tot / n


@torch.no_grad()
def eval_quine(model, n=4096, gen=None):
    """Accuracy of the value answer (argmax restricted to value tokens) on random (row, col) pairs,
    plus the fraction of whole rows that are exactly right on a sample of 32 rows, and whether the
    scale token is right (argmax restricted to that group's scale tokens).  This is a spot check on a
    sample; `verify_tm` checks every weight."""
    was = model.training
    model.eval()
    d = model.cfg.d
    rows = torch.randint(0, model.R, (n,), generator=gen)
    cols = torch.randint(0, d, (n,), generator=gen)
    x, y = quine_batch(model, rows, cols)
    v0, v1 = model.VAL0, model.VAL0 + 2 * model.cfg.k + 1
    pred = model(x, head=slice(v0, v1), last=True).argmax(-1) + v0
    out = {"val_acc": float((pred == y[:, 0]).float().mean())}
    rows = torch.randint(0, model.R, (32,), generator=gen).repeat_interleave(d)
    cols = torch.arange(d).repeat(32)
    x, y = quine_batch(model, rows, cols)
    pred = model(x, head=slice(v0, v1), last=True).argmax(-1) + v0
    out["row_exact"] = float((pred == y[:, 0]).view(32, -1).all(1).float().mean())
    out["scale_ok"] = scale_ok(model)
    model.train(was)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.noindex/shakespeare.txt")
    p.add_argument("--out", default="runs.noindex/tm")
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--n_layer", type=int, default=2)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--seq", type=int, default=None, help="training window (default 128, or the checkpoint's on --resume)")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--qbatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--lam_start", type=int, default=0)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_n", type=int, default=8, help="validation batches per eval")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", default=None)
    p.add_argument("--init_circuit", action="store_true", help="start from the hand-installed copy circuit (frozen scale)")
    p.add_argument("--free_density", type=float, default=0.5, help="keep-probability of a uniform {-1, 0, +1} draw in the free rows "
                   "of the circuit model at init (the non-zero fraction is 2/3 of this)")
    p.add_argument("--protect", type=float, default=None, help="multiply updates to the circuit's entries by this factor "
                   "(0.0 freezes them, which is what keeps the model exact; default 1.0, or the checkpoint's value on --resume)")
    p.add_argument("--clip_free", action="store_true", help="with --protect 0.0: leave the frozen entries out of the gradient-clipping "
                   "norm (off by default; the reported runs clip over the whole table)")
    p.add_argument("--binary", action="store_true", help="binary codes (+1/-1), no zeros")
    p.add_argument("--strict_causal", action="store_true", help="no self-attention (needed by the constructed circuit)")
    p.add_argument("--scale", type=float, default=0.0, help="pin and freeze the global scale at this value (0 = BitNet rule; with --init_circuit 0 = 1.0)")
    p.add_argument("--n_scale", type=int, default=1, help="2 = separate scales for the circuit rows and the free rows")
    p.add_argument("--stream_stats", action="store_true", help="log per-layer residual-stream statistics at every eval (see stream_stats.py)")
    p.add_argument("--free_scale", type=float, default=0.0, help="with --init_circuit --n_scale 2: the free rows' scale, pinned (0 = 0.15)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    gen = torch.Generator().manual_seed(args.seed)

    train_text, val_text, chars = load_text(args.data)
    ck = torch.load(args.resume, map_location="cpu") if args.resume else None
    if ck is not None:
        cfg = TConfig(**ck["cfg"])  # a resumed model keeps its own architecture, whatever the flags say
        assert cfg.chars == chars, "the checkpoint was trained on a corpus with a different character set"
        old_args = ck.get("args", {})
        # args.json and the new checkpoint must describe the model that is trained, not the flags' defaults
        args.d, args.n_layer, args.n_head, args.block = cfg.d, cfg.n_layer, cfg.n_head, cfg.block_size
        args.n_scale, args.binary, args.strict_causal = cfg.n_scale, cfg.binary, cfg.strict_causal
        args.seq = min(args.seq if args.seq is not None else old_args.get("seq", 128), cfg.block_size)
        if old_args.get("init_circuit"):  # the checkpoint holds the hand-installed circuit
            if args.scale > 0:
                p.error("--scale cannot re-pin a circuit model on --resume: its scale tokens are part of the circuit")
            args.init_circuit = True
            if args.protect is None:
                if "protect" not in old_args:  # e.g. a checkpoint written by construct
                    p.error("this circuit checkpoint does not record --protect: pass --protect 0.0 to keep its circuit frozen")
                args.protect = old_args["protect"]
                print(f"--protect {args.protect} taken from the checkpoint", flush=True)
        elif args.init_circuit:
            p.error("--init_circuit cannot be combined with --resume of a checkpoint that was not built with it")
    if args.seq is None:
        args.seq = 128
    if args.protect is None:
        args.protect = 1.0
    if args.clip_free and args.protect != 0.0:
        p.error("--clip_free needs --protect 0.0")
    if ck is None:
        cfg = TConfig(chars=chars, d=args.d, n_layer=args.n_layer, n_head=args.n_head, block_size=args.block, binary=args.binary,
                      strict_causal=args.strict_causal or args.init_circuit, n_scale=args.n_scale)
    model = TableGPT(cfg)
    if ck is not None:
        model.load_state_dict(ck["model"])
        model.frozen = list(ck.get("frozen", [bool(ck.get("frozen_scale", False))] * cfg.n_scale))
    elif args.init_circuit:
        from .circuit import install_copy_circuit
        install_copy_circuit(model, seed=args.seed, scale=args.scale or 1.0, free_density=args.free_density,
                             free_scale=(args.free_scale or 0.15) if args.n_scale == 2 else None)
    if args.scale > 0 and not args.init_circuit:
        if cfg.n_scale == 2:
            p.error("--scale without --init_circuit pins one global scale; it cannot be used with a two-scale model")
        # Pin the global scale.  On resume the shadow table is rescaled so that every code is preserved.  A fresh
        # table is drawn as N(0, 0.02^2) and multiplied by scale / 0.02, i.e. N(0, scale^2): its codes are a new
        # draw at the pinned scale (about 38 % zeros), not the codes the BitNet rule would have given.
        with torch.no_grad():
            old = float(model.scale_value()) if ck is not None else 0.02
            model.scale_idx.fill_(int(torch.argmin((model.grid - args.scale).abs())))
            model.T.mul_(float(model.scale_value()) / old)
        model.frozen_scale = True
        print(f"scale pinned at {float(model.scale_value()):.3f} "
              + (f"(was {old:.3f})" if ck is not None else f"(fresh table, std {float(model.scale_value()):.3f})"), flush=True)
    if args.init_circuit and args.protect < 1.0:  # the circuit is frozen (0.0, the case with a guarantee) or damped
        from .circuit import dense_row_ok
        assert dense_row_ok(float(model.scale_value()), cfg.d), \
            "circuit scale too small: a dense free row would misprint its +-1 entries (install at --scale 1.0 or more)"
        if cfg.d < 32 and ck is None:  # narrow models can fail for another reason, and printing all of one is cheap
            from .verify_tm import self_print
            printed, s_idx, _ = self_print(model)
            model.train()  # self_print leaves the model in eval mode
            assert bool((printed == model.codes().cpu()).all()) and s_idx == model.scale_idx.tolist(), \
                "the installed circuit is not exact at this width and scale (try a larger --scale)"
    # every check that can stop the run has passed: only now touch the output folder
    os.makedirs(args.out, exist_ok=True)
    if ck is not None:  # record the resumed model's own settings where the flags were left at their defaults
        for k in ("free_scale", "free_density") + (("scale",) if args.scale == 0 else ()):
            if k in old_args:
                setattr(args, k, old_args[k])
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
    model.to(args.device)
    train_ids = model.encode_corpus(train_text)
    val_ids = model.encode_corpus(val_text)
    del train_text, val_text
    print(f"rows/tokens={model.R} params={model.n_params():,} device={args.device}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))

    def lr_at(step):
        if step < args.warmup:
            return args.lr * step / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t)))

    protected = None
    if args.protect < 1.0:
        from .circuit import circuit_mask
        protected = circuit_mask(model).to(args.device)
        print(f"protected entries: {int(protected.sum()):,} of {model.n_params():,}", flush=True)
    v0, v1 = model.VAL0, model.VAL0 + 2 * model.cfg.k + 1
    log, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        lam = args.lam if step >= args.lam_start else 0.0
        x, y = text_batch(train_ids, args.seq, args.batch, gen, args.device)
        logits = model(x, head=slice(0, model.C))  # text positions only ever predict characters
        lm_loss = F.cross_entropy(logits.reshape(-1, model.C), y.reshape(-1))
        rows = torch.randint(0, model.R, (args.qbatch,), generator=gen)
        cols = torch.randint(0, model.cfg.d, (args.qbatch,), generator=gen)
        qx, qy = quine_batch(model, rows, cols)
        # the answer is one of the value tokens, so the loss is over those tokens only (as the printer decodes)
        q_loss = F.cross_entropy(model(qx, head=slice(v0, v1), last=True), qy[:, 0] - v0)
        loss = lm_loss + lam * q_loss
        if step % 10 == 0:
            loss = loss + lam * scale_loss(model)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if args.clip_free:
            model.T.grad[protected] = 0.0  # frozen entries: no update (Adam), and no share of the clip norm
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if protected is not None:
            before = model.T.detach().clone()
        opt.step()
        if protected is not None:
            with torch.no_grad():
                model.T[protected] = before[protected] + args.protect * (model.T[protected] - before[protected])
        model.clamp_()
        if step % 50 == 0:
            print(f"step {step} lm {lm_loss.item():.3f} quine {q_loss.item():.3f} lam {lam:.1f} lr {lr_at(step):.1e} {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            codes = model.codes()
            rec = {"step": step, "lm_train": lm_loss.item(), "lm_val": eval_lm(model, val_ids, args.seq, args.batch, args.eval_n),
                   **eval_quine(model, gen=gen), "frac_zero": float((codes == 0).float().mean()),
                   "q_loss": q_loss.item(), "scale_idx": model.scale_idx.tolist(), "scales": [round(float(v), 4) for v in model.scale_values()],
                   "t": time.time() - t0}
            if args.stream_stats:
                from .stream_stats import stream_stats
                rec["stream"] = stream_stats(model, val_ids, args.seq, 8)
            log.append(rec)
            print("EVAL " + json.dumps(rec), flush=True)
            state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = os.path.join(args.out, "verify.json")
            if os.path.exists(stale):  # it describes the checkpoint that is about to be overwritten
                os.replace(stale, os.path.join(args.out, "verify.stale.json"))
                print(f"moved the old {stale} to verify.stale.json", flush=True)
            torch.save({"model": state, "cfg": cfg.__dict__, "args": vars(args), "frozen_scale": model.frozen_scale, "frozen": model.frozen},
                       os.path.join(args.out, "ckpt.pt"))
            json.dump(log, open(os.path.join(args.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
