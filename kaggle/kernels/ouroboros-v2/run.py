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

COMMON = ["--block", "256", "--seq", "256", "--batch", "64", "--qbatch", "1024", "--warmup", "300", "--steps", "20000",
          "--eval_every", "500", "--eval_n", "16", "--threads", "2", "--lr", "3e-3", "--stream_stats",
          "--data", "data.noindex/tinystories.txt"]
D128 = ["--d", "128", "--n_layer", "4", "--n_head", "8"]
D192 = ["--d", "192", "--n_layer", "6", "--n_head", "8"]
FS = "0.10"  # free-row scale to try at 6 x 192; 0.15 was the value used at d = 64 and 128 (see PAPER Section 4.6)


def circuit(free_scale, lam):
    return ["--init_circuit", "--protect", "0.0", "--n_scale", "2", "--scale", "1.0", "--free_scale", free_scale, "--lam", lam]


def plain(scale):
    return ["--strict_causal", "--scale", scale, "--lam", "0.0"]


def train(name, args):
    t0 = time.time()
    print(f"\n===== {name} =====", flush=True)
    subprocess.run([sys.executable, "-m", "ouroboros.train_tm", "--out", f"runs/{name}", *args], check=True)
    if "--init_circuit" in args:
        subprocess.run([sys.executable, "-m", "ouroboros.verify_tm", f"runs/{name}/ckpt.pt", "--generations", "3",
                        "--data", "data.noindex/tinystories.txt", "--device", "cuda", "--eval_n", "16", "--threads", "2"],
                       check=False)
    print(f"===== {name} done in {time.time() - t0:.0f}s", flush=True)


# v8.  v6/v7: the 6 x 192 circuit model stalls (2.14 at lr 3e-3; 1.04 at lr 1e-3; plain 0.66).  Local 6 x 64 runs
# show a slowdown, not the stall, when the free-row scale is raised from 0.15 to 0.27, and show that the self-print
# loss is not needed for exactness (in one pair of runs at 0.27 the model was better without it).  Test a lower
# free-row scale and training without the loss at 6 x 192, at the learning rate the plain model uses, most
# important first.
train("ts_d192_c2_fs_lam0", COMMON + D192 + circuit(FS, "0.0"))       # both fixes
train("ts_d192_plain_fs", COMMON + D192 + plain(FS))                  # the baseline at the new scale
train("ts_d192_c2_fs_lam1", COMMON + D192 + circuit(FS, "1.0"))       # lower scale only
train("ts_d192_c2_fs015_lam0", COMMON + D192 + circuit("0.15", "0.0"))  # no self-print loss only
train("ts_d128_c2_lam0_20k", COMMON + D128 + circuit("0.15", "0.0"))  # does the loss cost anything at 1.1M weights?
train("ts_d192_c2_fs0086_lam0", COMMON + D192 + circuit("0.086", "0.0"))  # one grid step lower, in case 0.10 is still too high
