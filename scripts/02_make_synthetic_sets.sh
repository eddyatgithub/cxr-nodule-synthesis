#!/bin/bash
# The augmentation sets of the paper: 1,020 synthetic nodules per arm, one per nodule-free NODE21 training radiograph.
set -e
QC="--n 1020 --seed 0 --unique-bases 1 --best-of 4 --qc-max 30 --qc-hf-max 1.5 --qc-contrast-min=-1.5 --qc-sat-max 0.10"
# primary setting: polygon mask, ramp D/8, rim threshold 1.10
python synth/synthesize.py $QC --qc-edge-max 1.10 --zone-dist 1,1,1     --out det_synth/targeted   # zone-balanced
python synth/synthesize.py $QC --qc-edge-max 1.10 --zone-dist empirical --out det_synth/random     # random placement
python synth/paste_real.py --locations det_synth/targeted/manifest.csv --mode copy    --out det_synth/copypaste
python synth/paste_real.py --locations det_synth/targeted/manifest.csv --mode poisson --out det_synth/poisson
# alternative setting (sensitivity analysis): rectangular mask, ramp D/4, rim threshold 1.05
ALT="--mask rect --ramp-div 4 --qc-edge-max 1.05"
python synth/synthesize.py $QC $ALT --zone-dist 1,1,1     --out det_synth/targeted_rect4
python synth/synthesize.py $QC $ALT --zone-dist empirical --out det_synth/random_rect4
