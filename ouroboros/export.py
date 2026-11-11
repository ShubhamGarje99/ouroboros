"""Export a checkpoint as the model itself: its ternary codes, its scale indices and its config.

A TableGPT is fully determined by these (the float shadow weights used during training are not part
of the model), so the exported file is a few hundred KB and `verify_tm` can load it directly:
  python -m ouroboros.export runs.noindex/<run>/ckpt.pt models/<name>.npz
  python -m ouroboros.verify_tm models/<name>.npz --generations 3"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from .tm import TableGPT, TConfig


def save_npz(model: TableGPT, path: str, seq: int):
    np.savez_compressed(path, codes=model.codes().cpu().numpy().astype(np.int8),
                        scale_idx=model.scale_idx.cpu().numpy().astype(np.int64),
                        cfg=np.array(json.dumps(model.cfg.__dict__)), seq=np.array(seq))


def load_npz(path: str) -> tuple[TableGPT, dict]:
    z = np.load(path, allow_pickle=False)
    cfg = TConfig(**json.loads(str(z["cfg"])))
    model = TableGPT(cfg)
    model.load_codes(torch.from_numpy(z["codes"].astype(np.int64)), torch.from_numpy(z["scale_idx"]))
    model.frozen_scale = True
    model.eval()
    return model, {"args": {"seq": int(z["seq"])}, "cfg": cfg.__dict__}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ckpt")
    p.add_argument("out")
    a = p.parse_args()
    from .verify_tm import load
    model, ck = load(a.ckpt)
    save_npz(model, a.out, ck["args"]["seq"])
    back, _ = load_npz(a.out)
    same = torch.equal(back.codes(), model.codes()) and torch.equal(back.scale_idx, model.scale_idx)
    print(f"wrote {a.out}: {model.n_params():,} weights, scales {model.scale_idx.tolist()}, reload identical: {same}")
    assert same


if __name__ == "__main__":
    main()
