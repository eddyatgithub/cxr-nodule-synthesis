#!/bin/bash
# NODE21_DIR = .../cxr_images of the NODE21 release; NIH_DIR = folder with the ChestX-ray14 PNG files.
# OPENCXR_PY = python of the separate OpenCXR environment (see prepare/standardise_nih.py).
set -e
python prepare/prepare_node21.py --src "$NODE21_DIR"
"${OPENCXR_PY:-python}" prepare/standardise_nih.py --src "$NIH_DIR"
python det/make_det_data.py            # zones and the patient-level split of NODE21 -> det_data/node21
python det/make_test_set.py            # NIH-Det -> det_data/nihdet
python analysis/check_splits.py        # compares the result with splits/ and annotations/
