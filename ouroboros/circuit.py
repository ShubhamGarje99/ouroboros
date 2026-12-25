"""Hand-installed copy circuit for TableGPT (layer 0), as a constructive proof.

Prompt <Q> <row r> <col c>.  Seven coordinates of the d-dimensional stream are reserved
(every one of them printable):
  Q0     : <Q> = e_Q0.  Every head's keys read -x[Q0] in four dimensions, so at the answer
           position <Q> has key about -s sqrt(d) in each of them.  Every free row has a zero in
           column Q0 (held there by circuit_mask), so its key is exactly 0 and it beats <Q>; the few
           circuit rows with a Q0 entry either beat <Q> or tie with it while carrying the same vector.
  J, J2  : position 2 = e_J + e_J2; every head's queries read x[J].  Detector units
           x[J] - x[J2] and x[J2] - x[J] print J and J2 themselves.
  Y, Y2  : text marker, +1 in every position row >= 3; positions 0-2, which the prompt uses, carry
           none.  The 3 (d - 4) identity units subtract x[Y] + x[Y2], which damps them at text
           positions >= 3.  It does not switch them off: GELU of a negative input is small, not
           zero, every one of them writes to A, and the leaks add up there (stream_stats.py
           measures it).  A text window also uses positions 0-2, where the identity units are fully
           on.  The other 19 units read x[J], x[J2] or x[Y] - x[Y2], all exactly zero at text
           positions >= 3.
  A, Z   : readout.  value +1 -> +e_A, -1 -> -e_A, 0 -> +e_Z.
Heads copy the attended row (W_v = W_o = I); the MLP gate is the identity on the attention
output, so three identity units for each coordinate other than J, J2, Y, Y2 compute
GELU(s (x[c] - x[Y] - x[Y2])) * (1 + s a[c]), with s the circuit scale and a = s^2 times the
normalised row.  At the answer position this is exactly zero unless c is the asked coordinate,
with one exception: when the asked coordinate is Y or Y2 all 3 (d - 4) units sit at
GELU(-s sqrt(d / 3)) and their sum leaks into A (0.0004 of the "0" level at d = 64; at d = 16 this
leak is what misprints 8 weights at scale 0.98).  Unit counts for the detectors and the offset units are chosen so that, after
RMSNorm, the offset equals the "value 0" level (exactly for an ordinary coordinate, closely for
the reserved ones; the smallest margin over every column is what verify_tm reports).

The scales are printed by construction too, each decoded among the 64 scale tokens of its own
group: <SCALE_0> = e_Z and the one correct scale token of group 0 is e_Z, every other scale row
of that group is zero, so the answer position keeps x[Z] = s > 0 = every wrong scale logit of the
group.  With two scale groups, <SCALE_1> = e_A and the correct group-1 token is e_A (the
identity unit for A only adds a positive amount to x[A] there).

Everything outside the circuit is free for the language model: the character rows and the
position rows from 3 on (outside the 7 reserved columns), the unused hidden units of layer 0,
and every later layer.  None of it can change a printed answer, for two reasons.  (1) The value
and scale tokens are read only from the reserved coordinates A and Z, and no free row may
write there (W_o rows A, Z and the A, Z columns of every W_2 are held at zero by
`circuit_mask`).  So before the final norm, x[A] and x[Z] at the answer position are a function of
the asked row and the asked column alone (tests/test_guarantee.py checks this bit for bit).  The
final norm scales both by one positive number, which the free weights do control: the logits and
the self-print loss change with them, the argmax does not.  (2) The one free quantity an answer
does depend on is the asked row itself: the row is normalised before it is copied, so the copied
+-1 has size about 1.5 s^3 sqrt(d / n) of the "0" level ((4/3) in the weakest column, J2), with
s the circuit scale and n the row's number of non-zeros.  A +-1 entry therefore prints as 0 once
the row's non-zero fraction exceeds (1.5 s^3)^2.  At s = 0.98 even a fully dense row clears the
"0" level; below about 0.9 it does not (`dense_row_ok`, which train_tm asserts).  Every W_1 row of
a later layer, and of the free units of layer 0, holds -1 in columns J and J2 (protected), which
damps those units at the answer position; they are not silent there, and do not need to be.
"""
from __future__ import annotations

import torch

from .tm import N_SCALE_LEVELS, TableGPT, n_circuit_units


@torch.no_grad()
def install_copy_circuit(model: TableGPT, seed: int = 0, scale: float = 1.5, free_density: float = 0.5,
                         free_scale: float | None = None):
    """Install the copy circuit in layer 0 of a fresh table; random ternary everywhere that is free.

    `scale` is the circuit's weight scale (the only scale when the model has one scale group);
    `free_scale` is the scale of the free rows when the model has two groups.  `free_density` sets
    how dense the free rows of layer >= 1 and the free hidden units of layer 0 start: each entry is
    a uniform draw from {-1, 0, +1} that is kept with probability `free_density`, so the non-zero
    fraction is 2/3 of it (one third at the default 0.5).  The character and position rows use 0.4
    and 0.3 in the same way.  Needs strictly causal attention."""
    assert model.cfg.strict_causal, "the construction needs strictly causal attention (no self-attention)"
    assert not model.cfg.binary and model.cfg.k == 1, "the construction is for ternary codes"
    d, H = model.cfg.d, model.cfg.n_head
    hd = d // H
    assert hd >= 4, "each head needs at least 4 dimensions for the marker keys"
    Q0, J, J2, Y, Y2, A, Z = d - 1, d - 2, d - 3, d - 4, d - 5, d - 6, d - 7
    reserved = [Q0, J, J2, Y, Y2, A, Z]
    s = model.slices
    codes = model.codes().clone()
    codes.zero_()
    g = torch.Generator().manual_seed(seed)

    def rows(name):
        a, n = s[name]
        return slice(a, a + n)

    def random_block(n, density):
        blk = torch.randint(-1, 2, (n, d), generator=g)
        blk[torch.rand(blk.shape, generator=g) >= density] = 0
        blk[:, reserved] = 0
        return blk

    codes[rows("chars")] = random_block(s["chars"][1], 0.4)
    q0 = s["ctl"][0]
    codes[q0 + 0, Q0] = 1         # <Q>
    codes[q0 + 1, 0] = 1          # <END>
    codes[q0 + 2, Z] = 1          # <SCALE_0> = e_Z, read only from a reserved coordinate
    if model.cfg.n_scale == 2:
        codes[q0 + 3, A] = 1      # <SCALE_1> = e_A
    v0 = model.VAL0
    codes[v0 + 0, A] = -1
    codes[v0 + 1, Z] = 1
    codes[v0 + 2, A] = 1
    c0 = model.COORD0
    for c in range(d):
        codes[c0 + c, c] = 1
    p0 = model.POS0
    codes[p0 + 2, J] = 1
    codes[p0 + 2, J2] = 1
    pr = random_block(model.cfg.block_size - 3, 0.3)
    pr[:, [Y, Y2]] = 1            # text marker on every ordinary position
    codes[p0 + 3: p0 + model.cfg.block_size] = pr
    Wq, Wk, Wv, Wo = (codes[rows(f"L0.{n}")] for n in ("q", "k", "v", "o"))
    for h in range(H):
        for i in range(4):
            Wq[h * hd + i, J] = 1
            Wk[h * hd + i, Q0] = -1
    Wv.copy_(torch.eye(d, dtype=codes.dtype))
    Wo.copy_(torch.eye(d, dtype=codes.dtype))
    W1, G, W2T = (codes[rows(f"L0.{n}")] for n in ("w1", "g", "w2T"))
    u = 0

    def unit(read: dict, gate: int | None, out: int, sign: int = 1, silence: bool = False):
        nonlocal u
        for cc, v in read.items():
            W1[u, cc] = v
        if silence:  # identity units read x[c], which is nonzero on text: subtract the text markers
            W1[u, Y] = -1
            W1[u, Y2] = -1
        if gate is not None:
            G[u, gate] = 1
        W2T[u, out] = sign
        u += 1

    for c in range(d):
        if c in (J, J2, Y, Y2):
            continue
        for _ in range(3):
            unit({c: 1}, c, A, silence=True)
    for _ in range(5):
        unit({J: 1, J2: -1}, J, A)
    for _ in range(4):
        unit({J2: 1, J: -1}, J2, A)
    for _ in range(3):
        unit({Y: 1, Y2: -1}, Y, A)
        unit({Y2: 1, Y: -1}, Y2, A)
    for _ in range(2):
        unit({J: 1}, None, A, -1)          # offset
    unit({J2: 1}, None, A, -1)             # offset
    unit({J: 1, J2: 1}, None, Z)           # "0" logit: 2*sqrt(d/3) after the norm, above any residual leak
    assert u == n_circuit_units(d) <= 4 * d
    # the remaining hidden units of layer 0 are free: random, damped on the prompt, never writing A or Z
    nfree = 4 * d - u
    for name, blk in (("w1", W1), ("g", G), ("w2T", W2T)):
        b = random_block(nfree, free_density)
        if name == "w1":
            b[:, J] = -1
            b[:, J2] = -1
        blk[u:] = b
    # later layers: random ternary so the language model has a network to train from step 0, but damped on
    # the self-print prompt: their MLP units subtract the query markers (present only at position 2), and they
    # never write the readout coordinates (W_o rows A, Z and every reserved column are zero).
    for l in range(1, model.cfg.n_layer):
        for name in ("q", "k", "v", "o", "w1", "g", "w2T"):
            r = rows(f"L{l}.{name}")
            blk = random_block(r.stop - r.start, free_density)
            if name == "w1":
                blk[:, J] = -1
                blk[:, J2] = -1
            if name == "o":
                blk[[A, Z]] = 0
            codes[r] = blk
    idx = [int(torch.argmin((model.grid - scale).abs()))]
    codes[rows("scale")] = 0
    codes[model.SCALE0 + idx[0], Z] = 1
    if model.cfg.n_scale == 2:
        assert free_scale is not None, "two scale groups need free_scale"
        idx.append(int(torch.argmin((model.grid - free_scale).abs())))
        # the asked row is normalised before it is copied; near the norm's epsilon (1e-6) the copy shrinks
        assert float(model.grid[idx[1]]) >= 0.01, "free scale too close to the RMSNorm epsilon for an exact copy"
        codes[model.SCALE0 + N_SCALE_LEVELS + idx[1], A] = 1
    model.load_codes(codes, idx)
    model.frozen_scale = True
    return model


def circuit_mask(model: TableGPT) -> torch.Tensor:
    """(R, d) boolean mask of entries that must not change during training: every entry of the
    circuit's own rows, the reserved coordinates of every row, and in every later layer the rows of
    W_o that would write to the readout coordinates A and Z."""
    d = model.cfg.d
    m = torch.zeros(model.R, d, dtype=torch.bool)
    for name in ("ctl", "scale", "val", "coord", "L0.q", "L0.k", "L0.v", "L0.o"):
        a, n = model.slices[name]
        m[a:a + n] = True
    u = n_circuit_units(d)
    for name in ("L0.w1", "L0.g", "L0.w2T"):
        a, _ = model.slices[name]
        m[a:a + u] = True
    m[model.POS0: model.POS0 + 3] = True
    m[:, d - 7:] = True
    for l in range(1, model.cfg.n_layer):
        a, n = model.slices[f"L{l}.o"]
        m[[a + d - 6, a + d - 7]] = True  # W_o rows for the readout coordinates A, Z stay zero
    return m


def dense_row_ok(scale: float, d: int) -> bool:
    """True if a fully dense free row (d - 5 non-zeros: a free W_1 row, whose J and J2 entries are
    fixed at -1) still prints its +-1 entries: the copied value, (4/3) s^3 sqrt(d / n) of the "0"
    level in the weakest column (J2), must exceed that level.  With this, no content of the free
    rows can change an answer, provided the installed circuit is itself exact at this width: the
    condition is necessary, not sufficient (at d = 16 and scale 0.978 it holds and the bare circuit
    misprints 8 zeros in columns Y and Y2; see results/runs/d16_constructed_two_scales), so
    train_tm prints every weight of a narrow model before it trains.  The hand-built circuit by
    itself can be exact below this scale, because its own rows are sparse; `construct` does not
    apply the check for that reason."""
    return (4 / 3) * scale ** 3 * (d / (d - 5)) ** 0.5 > 1
