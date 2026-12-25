#!/bin/sh
# Redraw every figure from the JSON files in results/runs/.
set -e
cd "$(dirname "$0")/.."
R=results/runs
P="nice -n 15 .venv/bin/python -m ouroboros.plots"
$P --logs "v1: circuit, one scale 1.5 (tm18, before the tm19 fine-tune)=$R/v1_tm18_circuit/log.json" \
          "v2: circuit, scales 0.98 / 0.15=$R/d64_circuit_two_scales/log.json" \
          "plain, no circuit, scale 0.15=$R/d64_plain/log.json" \
   --verify $R/d64_circuit_two_scales/verify.json
$P --suffix _d128 --logs "circuit, scales 0.98 / 0.15, lr 3e-3=$R/d128_circuit_seed0/log.json" \
          "circuit, scales 0.98 / 0.15, lr 1e-3=$R/d128_c2_fs015_lr1e-3/log.json" \
          "circuit, scales 0.98 / 0.23, lr 3e-3=$R/d128_c2_fs025_lr3e-3/log.json" \
          "plain, no circuit, scale 0.15=$R/d128_plain_seed0/log.json"
$P --suffix _tinystories --logs "circuit, scales 0.98 / 0.15=$R/ts_d128_circuit/log.json" \
          "plain, no circuit, scale 0.15=$R/ts_d128_plain/log.json"
if [ -f $R/ts_d192_circuit_lr1e-3/log.json ]; then
  $P --suffix _d192 --legend_loc "upper right" --logs "6x192 circuit, lr 1e-3=$R/ts_d192_circuit_lr1e-3/log.json" \
          "6x192 circuit, lr 2e-3=$R/ts_d192_circuit_lr2e-3/log.json" \
          "6x192 circuit, lr 3e-3=$R/ts_d192_circuit_lr3e-3/log.json" "6x192 plain=$R/ts_d192_plain/log.json" \
          "4x128 circuit, 20k steps=$R/ts_d128_circuit_20k/log.json" "4x128 plain, 20k steps=$R/ts_d128_plain_20k/log.json"
fi
if [ -f $R/ts_d192_circuit_fs0086_loss_off/log.json ]; then
  $P --suffix _d192_loss --legend_loc "upper right" \
     --logs "self-print loss on, free scale 0.15=$R/ts_d192_circuit_lr3e-3/log.json" \
          "self-print loss on, free scale 0.10=$R/ts_d192_circuit_fs010_loss_on/log.json" \
          "loss off, free scale 0.15=$R/ts_d192_circuit_fs015_loss_off/log.json" \
          "loss off, free scale 0.10=$R/ts_d192_circuit_fs010_loss_off/log.json" \
          "loss off, free scale 0.086=$R/ts_d192_circuit_fs0086_loss_off/log.json" \
          "plain, scale 0.10=$R/ts_d192_plain_s010/log.json"
fi
ls -la figures
