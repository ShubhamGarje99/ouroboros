"""Kaggle script kernel: train Ouroboros v2 candidates on the GPU, one after another, and verify each.

Code and corpus come from the private dataset `ouroboros-code` (see kaggle/stage.sh); nothing is
installed.  Outputs land in /kaggle/working/runs/<name>/{ckpt.pt,log.json,verify.json}.
"""
import os
import shutil
import subprocess
import sys
import time

SRC = "/kaggle/input"  # the dataset is mounted somewhere under here; search for the code
W = "/kaggle/working"
for root, dirs, files in os.walk(SRC):
    print("input:", root, sorted(dirs), sorted(files)[:12], file=sys.stderr, flush=True)
cands = [r for r, _, f in os.walk(SRC) if "tm.py" in f and "circuit.py" in f]
if cands:
    shutil.copytree(cands[0], f"{W}/ouroboros", dirs_exist_ok=True)
else:  # the CLI may upload a folder as an archive
    import zipfile
    z = [os.path.join(r, f) for r, _, fs in os.walk(SRC) for f in fs if f.endswith(".zip")][0]
    zipfile.ZipFile(z).extractall(f"{W}/zip")
    src = [r for r, _, f in os.walk(f"{W}/zip") if "tm.py" in f][0]
    shutil.copytree(src, f"{W}/ouroboros", dirs_exist_ok=True)
print("code:", sorted(os.listdir(f"{W}/ouroboros")))
os.makedirs(f"{W}/data.noindex", exist_ok=True)
for name in ("shakespeare.txt", "tinystories.txt"):
    shutil.copy([os.path.join(r, f) for r, _, fs in os.walk(SRC) for f in fs if f == name][0], f"{W}/data.noindex/{name}")
os.chdir(W)
import torch  # noqa: E402
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

import json  # noqa: E402

COMMON = ["--block", "256", "--seq", "256", "--batch", "64", "--qbatch", "1024", "--warmup", "300",
          "--eval_every", "500", "--eval_n", "16", "--threads", "2", "--lr", "3e-3", "--data", "data.noindex/tinystories.txt"]
D128 = ["--d", "128", "--n_layer", "4", "--n_head", "8"]
D192 = ["--d", "192", "--n_layer", "6", "--n_head", "8"]
CIRCUIT = ["--init_circuit", "--protect", "0.0", "--n_scale", "2", "--scale", "1.0", "--free_scale", "0.15"]
PLAIN = ["--strict_causal", "--scale", "0.15", "--lam", "0.0"]
BUDGET_MIN = 190  # wall-clock budget per 6x192 training run (the kernel limit is 12 h)


def train(name, args):
    t0 = time.time()
    print(f"\n===== {name} =====", flush=True)
    subprocess.run([sys.executable, "-m", "ouroboros.train_tm", "--out", f"runs/{name}", *args], check=True)
    if "--init_circuit" in args:
        subprocess.run([sys.executable, "-m", "ouroboros.verify_tm", f"runs/{name}/ckpt.pt", "--generations", "3",
                        "--data", "data.noindex/tinystories.txt", "--device", "cuda", "--eval_n", "16", "--threads", "2"],
                       check=False)
    print(f"===== {name} done in {time.time() - t0:.0f}s", flush=True)


# v7: the 6x192 circuit run at lr 3e-3 (v6) was unstable (val loss spiked to 4.6 at step 5000, ended at 2.14
# against 0.66 for the plain model).  Re-run it at two lower learning rates; same steps as v6 (20k, 3.3 steps/s).
for lr in ("1e-3", "2e-3"):
    args = COMMON + D192 + CIRCUIT + ["--steps", "20000"]
    args[args.index("--lr") + 1] = lr
    train(f"ts_d192_c2_lr{lr}", args)
