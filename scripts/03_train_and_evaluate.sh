#!/bin/bash
# 7 arms x 3 seeds of YOLOv8m, each evaluated on the NODE21 test set and on NIH-Det.
set -e
for s in 0 1 2; do
  python det/train_det.py --name B0_baseline_s$s --seed $s
  python det/eval_det.py --run det_runs/B0_baseline_s$s
  for arm in targeted random copypaste poisson targeted_rect4 random_rect4; do
    python det/train_det.py --name A_${arm}_s$s --seed $s --extra det_synth/$arm
    python det/eval_det.py --run det_runs/A_${arm}_s$s
  done
done
