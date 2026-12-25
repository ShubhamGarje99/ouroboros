"""Checks of the exactness guarantee on a small model (2 layers x 64, 156,160 weights).

Run from the repository root (about a minute on an idle laptop CPU, up to four on a busy one; no corpus needed):
    .venv/bin/python tests/test_guarantee.py [--out results/runs/guarantee_checks.json]

What it checks:
1. A freshly installed circuit prints every weight and both scales, and the child built from the
   printout has the parent's codes (two generations).
2. `circuit_mask` covers every entry the circuit uses.
3. Nothing in the entries training may change can alter an answer: with every unprotected entry
   set to zero, to +1, or to random +-1 (the densest rows possible), every weight still prints.
4. The condition behind 3 is the one `dense_row_ok` states: one grid step below the scale used
   here (0.848 instead of 0.978) the freshly installed model (random free rows, one third of
   their entries non-zero) is still exact, but a fully dense free row misprints, and
   `dense_row_ok` says so.
5. Why 3 holds for every setting, not only the three tried: at the answer position, before the
   final norm, the two readout coordinates A and Z depend on the asked row and the asked column
   alone.  The unprotected entries of half of the weight rows are overwritten, and the readout of
   every prompt on every other row (the other half included) is compared bit for bit, while the
   rest of the residual at those prompts is required to have changed.  (The final norm then scales A and Z by one
   positive number, which the free weights do control: the logits change, the argmax does not.)
6. The copied value depends on the asked row through its number of non-zeros.  The free rows are
   given densities from empty to full (each row one density per setting, all densities across the
   rows), with three sign patterns and two assignments; every weight still prints.
   Also recorded: the smallest margin over the rows training may change, installed and fully dense
   (the overall smallest margin, 0.134, is set by frozen circuit rows and cannot move).
7. Prompts for the marker columns Y and Y2 are the one case where every copy unit leaks into the
   readout.  Recorded: the size of that leak at d = 64 (relative to the "0" level), and that at
   d = 16 and scale 0.978 the installed circuit misprints a few weights, all of them in columns
   Y and Y2, and is exact again at scale 1.5.
8. An exported .npz reloads to the same model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ouroboros.circuit import circuit_mask, dense_row_ok, install_copy_circuit  # noqa: E402
from ouroboros.export import load_npz, save_npz  # noqa: E402
from ouroboros.tm import TableGPT, TConfig  # noqa: E402
from ouroboros.verify_tm import self_print  # noqa: E402

CHARS = "".join(chr(i) for i in range(32, 97))  # 65 characters, like tiny-shakespeare


def build(scale=1.0, free_scale=0.15, free_density=0.5, d=64, n_layer=2, n_head=4, block=128):
    cfg = TConfig(chars=CHARS, d=d, n_layer=n_layer, n_head=n_head, block_size=block, strict_causal=True, n_scale=2)
    model = TableGPT(cfg)
    install_copy_circuit(model, seed=0, scale=scale, free_density=free_density, free_scale=free_scale)
    return model.eval()


def print_all(model, batch=4096):
    margins = {}
    printed, s_idx, bad = self_print(model, batch=batch, margins=margins)
    true = model.codes()
    return {"n_exact": int((printed == true).sum()), "n_weights": true.numel(),
            "scale_ok": s_idx == model.scale_idx.tolist(), "min_rel_margin_value": round(margins["value"], 4),
            "bad_tokens": bad, "unique_top": margins["unique_top"]}, printed, s_idx


@torch.no_grad()
def readout(model, batch=8192):
    """For every prompt <Q> r c: the residual coordinates A and Z at the answer position before the
    final RMSNorm, and the relative margin of the true value token (as verify_tm defines it).
    Also the squared norm of the other coordinates there.  Returns four (R, d) tensors."""
    d = model.cfg.d
    A, Z = d - 6, d - 7
    r = torch.arange(model.R).repeat_interleave(d)
    c = torch.arange(d).repeat(model.R)
    true = model.codes().view(-1) + 1
    xa, xz, mg, rest = [], [], [], []
    for i in range(0, len(r), batch):
        x = torch.stack([torch.full_like(r[i:i + batch], model.Q), r[i:i + batch], model.COORD0 + c[i:i + batch]], 1)
        tr = []
        vt = model(x, head=slice(model.VAL0, model.VAL0 + 3), last=True, trace=tr)
        res = tr[-1]["x"][:, -1]
        xa.append(res[:, A].clone())
        xz.append(res[:, Z].clone())
        rest.append(res.pow(2).sum(-1) - res[:, A].pow(2) - res[:, Z].pow(2))
        t = true[i:i + batch]
        lt = vt.gather(1, t[:, None])[:, 0]
        wrong = vt.scatter(1, t[:, None], float("-inf")).max(-1).values
        mg.append((lt - wrong) / vt.abs().max(-1).values.clamp_min(1e-30))
    return tuple(torch.cat(t).view(model.R, d) for t in (xa, xz, mg, rest))


def row_groups(model):
    """Rows by what training may change in them: 'frozen' (every entry protected), 'embed' (character
    rows and position rows from 3 on), 'weights' (every other row with an unprotected entry)."""
    mask = circuit_mask(model)
    frozen = mask.all(1)
    embed = torch.zeros(model.R, dtype=torch.bool)
    embed[: model.C] = True
    embed[model.POS0 + 3: model.POS0 + model.cfg.block_size] = True
    embed &= ~frozen
    return {"frozen": frozen, "embed": embed, "weights": ~frozen & ~embed}


def overwrite_free(model, how, seed=0):
    """Set every entry training is allowed to change (everything outside circuit_mask)."""
    free = ~circuit_mask(model)
    codes = model.codes().clone()
    if how == "zero":
        codes[free] = 0
    elif how == "plus":
        codes[free] = 1
    else:
        g = torch.Generator().manual_seed(seed)
        codes[free] = (torch.randint(0, 2, codes.shape, generator=g) * 2 - 1)[free]
    model.load_codes(codes, model.scale_idx)
    return int(free.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=None)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--size", default=None, help="e.g. 4x128 or 6x192: run only check 3 (free entries set to +1 and to "
                   "random +-1) on a model of that size with context 256 and 8 heads")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    rep = {}
    if a.size:
        n_layer, d = (int(v) for v in a.size.split("x"))
        rep = {"size": a.size, "free_entries_overwritten": {}}
        for how in ("plus", "random +-1"):
            m = build(d=d, n_layer=n_layer, n_head=8, block=256)
            n_free = overwrite_free(m, how)
            r, _, _ = print_all(m, batch=1024)
            assert r["n_exact"] == r["n_weights"] and r["scale_ok"], (how, r)
            rep["free_entries_overwritten"][how] = {"free_entries": n_free, **r}
            print(f"{a.size}: free entries -> {how}:", r, flush=True)
        if a.out:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(rep, open(a.out, "w"), indent=1)
        return

    # 1. installed circuit, two generations
    parent = build()
    r, printed, s_idx = print_all(parent)
    assert r["n_exact"] == r["n_weights"] == 156_160 and r["scale_ok"], r
    child = TableGPT(parent.cfg)
    child.load_codes(printed, s_idx)
    child.frozen_scale = True
    child.eval()
    assert torch.equal(child.codes(), parent.codes()) and torch.equal(child.scale_idx, parent.scale_idx)
    assert torch.equal(child.T, parent.T), "a child loaded from codes is the same table, bit for bit"
    r2, printed2, _ = print_all(child)
    assert r2["n_exact"] == r2["n_weights"] and torch.equal(printed2, printed)
    rep["installed"] = {"scales": [round(float(v), 4) for v in parent.scale_values()], **r}
    print("1. installed circuit:", rep["installed"], flush=True)

    # 2. the mask covers the circuit: with no random free weights, every non-zero entry is protected
    bare = build(free_density=0.0)
    codes, mask = bare.codes(), circuit_mask(bare)
    chars_pos = torch.zeros(bare.R, dtype=torch.bool)
    chars_pos[: bare.C] = True
    chars_pos[bare.POS0 + 3: bare.POS0 + bare.cfg.block_size] = True
    outside = (codes != 0) & ~mask
    assert int(outside[~chars_pos].sum()) == 0, "a circuit entry is outside circuit_mask"
    assert bool(mask[:, bare.cfg.d - 7:].all()), "a reserved coordinate is outside circuit_mask"
    rep["mask"] = {"protected": int(mask.sum()), "of": mask.numel(), "circuit_entries_outside_mask": 0}
    print("2. mask:", rep["mask"], flush=True)

    # 3. no content of the free entries changes an answer
    rep["free_entries_overwritten"] = {}
    for how in ("zero", "plus", "random +-1"):
        m = build()
        n_free = overwrite_free(m, how)
        r, _, _ = print_all(m)
        assert r["n_exact"] == r["n_weights"] and r["scale_ok"], (how, r)
        rep["free_entries_overwritten"][how] = {"free_entries": n_free, **r}
        print(f"3. free entries -> {how}:", r, flush=True)

    # 4. the dense-row condition is the binding one
    rep["dense_row"] = {}
    for scale in (1.0, 0.85):
        m = build(scale=scale)
        s = float(m.scale_values()[0])
        r_bare, _, _ = print_all(m)
        n_free = overwrite_free(m, "plus")
        r_dense, _, _ = print_all(m)
        ok = dense_row_ok(s, m.cfg.d)
        rep["dense_row"][f"{s:.3f}"] = {"dense_row_ok": ok, "installed_exact": r_bare["n_exact"] == r_bare["n_weights"],
                                        "wrong_with_all_free_entries_plus_one": r_dense["n_weights"] - r_dense["n_exact"],
                                        "min_rel_margin_value": r_dense["min_rel_margin_value"]}
        print(f"4. circuit scale {s:.3f}:", rep["dense_row"][f"{s:.3f}"], flush=True)
        assert ok == (r_dense["n_exact"] == r_dense["n_weights"]), "dense_row_ok disagrees with the measurement"
    assert rep["dense_row"]["0.978"]["dense_row_ok"] and not rep["dense_row"]["0.848"]["dense_row_ok"]
    assert rep["dense_row"]["0.848"]["installed_exact"], "the installed model should still be exact one grid step down"

    # 5. the readout is a function of the asked row and column only
    base = build()
    groups = row_groups(base)
    free = ~circuit_mask(base)
    xa0, xz0, m0, rest0 = readout(base)
    rep["readout_independence"] = []
    widx = torch.nonzero(groups["weights"])[:, 0]
    halves = {}
    for name, idx in (("even weight rows", widx[0::2]), ("odd weight rows", widx[1::2])):
        halves[name] = torch.zeros(base.R, dtype=torch.bool)
        halves[name][idx] = True
    for change, changed in halves.items():
        for how in ("zero", "plus", "minus", "random +-1"):
            m = build()
            codes = m.codes().clone()
            sel = free & changed[:, None]
            if how == "random +-1":
                codes[sel] = (torch.randint(0, 2, codes.shape, generator=torch.Generator().manual_seed(1)) * 2 - 1)[sel]
            else:
                codes[sel] = {"zero": 0, "plus": 1, "minus": -1}[how]
            m.load_codes(codes, m.scale_idx)
            xa, xz, _, rest = readout(m)
            kept = ~changed  # every other row: frozen, character and position rows, and the other half of the weight rows
            same = bool(torch.equal(xa[kept], xa0[kept]) and torch.equal(xz[kept], xz0[kept]))
            assert same, f"readout of untouched rows changed when the free entries of the {change} were set to {how}"
            moved = int((rest[kept] != rest0[kept]).sum())  # the overwrite does reach these prompts, outside A and Z
            assert moved > 0, "the overwrite changed nothing at the compared prompts: the check would be empty"
            rep["readout_independence"].append({"overwritten_rows": change, "entries": int(sel.sum()), "set_to": how,
                                                "prompts_compared": int(kept.sum()) * base.cfg.d, "bit_identical": same,
                                                "prompts_whose_other_coordinates_changed": moved})
    print("5. readout independent of every other row:", len(rep["readout_independence"]), "overwrites,",
          sum(r["prompts_compared"] for r in rep["readout_independence"]), "prompt comparisons, all bit-identical", flush=True)

    # 6. density sweep, and the margin over the rows training may change
    trainable = ~groups["frozen"]
    rep["density_sweep"] = []
    for signs in ("plus", "minus", "random"):
        for shift in (0, 29):
            m = build()
            codes = m.codes().clone()
            g = torch.Generator().manual_seed(7 + shift)
            fr = (~circuit_mask(m))
            for i, row in enumerate(torch.nonzero(trainable)[:, 0].tolist()):
                cols = torch.nonzero(fr[row])[:, 0]
                k = (i + shift) % (len(cols) + 1)  # how many of this row's free entries are non-zero: 0 .. all
                perm = cols[torch.randperm(len(cols), generator=g)]
                codes[row, cols] = 0
                if signs == "random":
                    codes[row, perm[:k]] = torch.randint(0, 2, (k,), generator=g) * 2 - 1
                else:
                    codes[row, perm[:k]] = 1 if signs == "plus" else -1
            m.load_codes(codes, m.scale_idx)
            r, _, _ = print_all(m)
            assert r["n_exact"] == r["n_weights"] and r["scale_ok"], (signs, shift, r)
            rep["density_sweep"].append({"signs": signs, "shift": shift, **r})
    print("6. density sweep:", len(rep["density_sweep"]), "settings, every weight printed", flush=True)
    dense = build()
    overwrite_free(dense, "plus")
    _, _, m1, _ = readout(dense)
    rep["margin_over_trainable_rows"] = {"installed": round(float(m0[trainable].min()), 4),
                                         "all_free_entries_plus_one": round(float(m1[trainable].min()), 4),
                                         "over_frozen_rows_installed": round(float(m0[~trainable].min()), 4)}
    print("   smallest margin over trainable rows:", rep["margin_over_trainable_rows"], flush=True)
    assert rep["margin_over_trainable_rows"]["all_free_entries_plus_one"] > 0

    # 7. the leak at columns Y, Y2, and the narrowest model
    d = base.cfg.d
    Y, Y2 = d - 4, d - 5
    zero_free = (base.codes() == 0) & trainable[:, None]
    leak = max(float((xa0[:, c].abs() / xz0[:, c])[zero_free[:, c]].max()) for c in (Y, Y2))
    narrow = build(d=16)
    r16, printed16, _ = print_all(narrow)
    wrong_cols = sorted(set(torch.nonzero(printed16 != narrow.codes())[:, 1].tolist()))
    assert r16["n_exact"] < r16["n_weights"] and set(wrong_cols) <= {16 - 4, 16 - 5}, wrong_cols
    r16b, _, _ = print_all(build(d=16, scale=1.5))
    assert r16b["n_exact"] == r16b["n_weights"]
    rep["marker_columns"] = {"leak_over_zero_level_d64": round(leak, 5), "d16_scale_0.978_wrong": r16["n_weights"] - r16["n_exact"],
                             "d16_weights": r16["n_weights"], "d16_wrong_columns_are_Y_Y2": True, "d16_scale_1.5_exact": True}
    print("7. marker columns:", rep["marker_columns"], flush=True)
    assert leak < 0.01

    # 8. export round trip
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "m.npz")
        save_npz(parent, path, seq=128)
        back, _ = load_npz(path)
        assert torch.equal(back.codes(), parent.codes()) and torch.equal(back.scale_idx, parent.scale_idx)
    rep["export_round_trip"] = True
    print("8. export round trip: ok", flush=True)

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(rep, open(a.out, "w"), indent=1)
    print("all checks passed")


if __name__ == "__main__":
    main()
