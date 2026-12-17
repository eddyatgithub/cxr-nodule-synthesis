# Zone-balanced synthesis of lung nodules on chest radiographs

Code and radiologist annotations for the article *Zone-balanced GAN synthesis of lung nodules improves detection on chest radiographs: a controlled comparison of placement strategies and synthesis methods*.

The code divides the chest into three zones (unobscured lung, mediastinum-overlapped lung and diaphragm-overlapped lung), inpaints synthetic nodules into chosen zones with a modified pix2pixHD generator, and compares the resulting training sets for a YOLOv8 nodule detector.

For research only. Not a medical device.

## Contents

| Folder | Content |
| :--- | :--- |
| `annotations/` | **Radiologist annotations of NIH ChestX-ray14**: suspicion grades of 24,453 radiographs and 804 nodule boxes on 136 radiographs. See `annotations/README.md`. |
| `prepare/` | Conversion of NODE21, OpenCXR standardisation, training patches of the generator |
| `pix2pixhd/` | Changes to pix2pixHD and the training command |
| `synth/` | Lung zones (Algorithm 1), region-targeted synthesis (Algorithm 2), copy-paste and Poisson blending |
| `det/` | Detector data, training, evaluation, statistics and figures |
| `analysis/` | Reader-study statistics, calibration of the generation-failure check, overlap of NIH-Det with NODE21 |
| `splits/` | Our NODE21 split, the zone of each NODE21 nodule, and the position of every synthetic nodule |
| `predictions/` | Outputs of the 21 detectors on both test sets |
| `results/paper/` | Statistics reported in the article |
| `scripts/` | The steps in order |

Images and generator weights are not included. See `THIRD_PARTY_NOTICES.md` and `weights/README.md`.

## Installation

Tested on Ubuntu with Python 3.11 and one NVIDIA RTX 3090 (24 GB, driver 595, CUDA 13).

```bash
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # or requirements-lock.txt for the exact versions of every dependency
```

OpenCXR, used only to standardise the NIH-Det radiographs, needs its own Python 3.8 environment:

```bash
python3.8 -m venv venv_opencxr && venv_opencxr/bin/pip install -r requirements-opencxr.txt
```

## Reproducing the statistics without images or a GPU

```bash
pip install numpy pandas scipy
python det/unpack_predictions.py
python det/paired_boot.py --set nihdet                      # detection results on NIH-Det
python det/paired_boot.py --set nihdet --exclude overlap    # without the 10 patients shared with NODE21
python analysis/reader_study.py                             # visual Turing test
python analysis/qc_agreement.py                             # generation-failure check against human labels
```

The JSON files written to `results/` are identical to those in `results/paper/`. The NODE21 statistics (`--set node21`) also need the
NODE21 reference boxes: run step 1 below first, then `det/unpack_predictions.py` again. `scripts/04_statistics.sh` additionally needs
the synthetic sets (step 3) and, for `det/synth_difficulty.py`, the trained detectors.

## Full pipeline

Run everything from the repository root, in the environment of the installation section.

```bash
bash scripts/00_get_lung_unet.sh

# 1. Data. Download NODE21 and ChestX-ray14 first. OpenCXR needs its own Python 3.8 environment.
NODE21_DIR=/path/to/cxr_images NIH_DIR=/path/to/chestxray14 OPENCXR_PY=venv_opencxr/bin/python bash scripts/01_prepare_data.sh

# 2. Generator
python prepare/make_generator_patches.py
bash pix2pixhd/train.sh

# 3. Synthetic sets, detectors, statistics
bash scripts/02_make_synthetic_sets.sh
bash scripts/03_train_and_evaluate.sh
bash scripts/04_statistics.sh
```

`analysis/check_splits.py`, the last command of step 1, reports whether your split and zones agree with ours.
`pix2pixhd/train.sh` does not overwrite an existing `weights/generator.pth`; it then saves the new generator as
`weights/generator_retrained.pth`, which `synth/synthesize.py` uses with `--gen weights/generator_retrained.pth`.

## What was tested

The repository was run from a clean copy, in new environments installed from the requirements files (December 2026).

| Step | Result |
| :--- | :--- |
| Statistics from `predictions/` (`det/unpack_predictions.py`, `det/paired_boot.py`) | `stats_node21.json` and the three `stats_nihdet*.json` identical to `results/paper/` |
| `analysis/reader_study.py`, `analysis/qc_agreement.py` | the values of the article (mean reader accuracy 47.9%, P = 0.625; κ = 0.60) |
| `prepare/prepare_node21.py` on 30 NODE21 images | images identical, pixel for pixel, to the copy used for the article; boxes identical |
| `det/make_det_data.py`, `det/make_test_set.py`, `analysis/check_splits.py` | NODE21 split 4,881 of 4,881 images, zones 1,473 of 1,473 nodules, NIH-Det zones 804 of 804 nodules agree |
| `prepare/standardise_nih.py` (from 1,152-px copies) | at most 1 grey level of difference, in 0.02% of the pixels |
| `scripts/02_make_synthetic_sets.sh` with the generator of the article | all 6 × 1,020 synthetic images identical, pixel for pixel, to those used for the article |
| `scripts/04_statistics.sh` with the detectors of the article | Figures 4 and 5 pixel-identical; `fp_zone.csv`, `kid_zone.csv` and `synth_difficulty_summary.csv` identical; in `gain_by_size.csv` the median diameter and median contrast of NIH-Det differ after the 6th significant digit (rounding of the published boxes and the OpenCXR difference above), all other values are identical |
| `det/train_det.py`, `det/eval_det.py` | run (2 epochs on 10% of the data) |
| `pix2pixhd/train.sh` | runs (5 + 5 epochs per round); the result loads in `synth/synthesize.py` |

Training the 21 detectors and the generator in full was not repeated, so the step from `scripts/03_train_and_evaluate.sh` to the
published predictions was not re-run.

## Names of the training sets

| Name in the code | Name in the article |
| :--- | :--- |
| `B0_baseline` | Baseline |
| `A_targeted` | Zone-balanced synthesis |
| `A_random` | Random placement |
| `A_copypaste` | Copy-paste |
| `A_poisson` | Poisson blending |
| `A_targeted_rect4`, `A_random_rect4` | Zone-balanced synthesis and random placement in the sensitivity analysis (rectangular masks, wider blending ramp) |

`_s0`, `_s1` and `_s2` are the three training seeds.

## Known limitations

- NIH-Det shares 10 of its 55 patients with the NODE21 training data. Use `--exclude overlap` to leave them out.
- The generator was trained on all NODE21 nodule images, including those of the NODE21 test set.
- OpenCXR crops blank borders, so some standardised NIH-Det images are shifted by up to 4% relative to the reference boxes. The article uses the boxes without this correction. With it (`--box-frame standardised`), the CPM of every arm on NIH-Det rises by 0.003–0.008 and the differences from the baseline keep their size and significance.
- A retrained generator or detector will not give exactly the same numbers.
- The web interface and the images of the visual Turing test are not included, and neither is the code for Figures 1–3 and Supplementary Figures S1 and S2.

## Licence

Code: AGPL-3.0 (`LICENSE`). Annotations in `annotations/`: CC BY 4.0. Third-party parts keep their own licences (`THIRD_PARTY_NOTICES.md`).

Please cite the article (`CITATION.cff`). If you use the annotations, please also cite ChestX-ray14.
