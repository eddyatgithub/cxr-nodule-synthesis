#!/bin/bash
# Tables, figures and exploratory analyses; needs the outputs of 03_train_and_evaluate.sh.
set -e
python det/paired_boot.py --set node21
python det/paired_boot.py --set nihdet
python det/paired_boot.py --set nihdet --exclude overlap       # Supplementary Table S7
python det/paired_boot.py --set nihdet --exclude overlap --resample patient
python det/make_figs45.py
python det/fp_zone.py
python det/gain_by_size.py
python det/synth_difficulty.py
python det/kid_zone.py targeted targeted_rect4
