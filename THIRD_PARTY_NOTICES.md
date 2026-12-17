# Third-party components

| Component | Use in this repository | Licence |
| :--- | :--- | :--- |
| [NVIDIA/pix2pixHD](https://github.com/NVIDIA/pix2pixHD) | `synth/nets.py` (`GlobalGenerator`) is adapted from it; `pix2pixhd/*.patch` modify it | BSD, `licenses/pix2pixHD_LICENSE.txt` |
| [IlliaOvcharenko/lung-segmentation](https://github.com/IlliaOvcharenko/lung-segmentation) | `synth/nets.py` (`PretrainedUNet`) is adapted from it; its published weights are downloaded by `scripts/00_get_lung_unet.sh` | MIT, `licenses/lung-segmentation_LICENSE.md` |
| [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) | Imported by the scripts in `det/` | AGPL-3.0 |
| [OpenCXR](https://github.com/DIAGNijmegen/opencxr) | Imported by `prepare/standardise_nih.py` | Apache-2.0 |

No images are distributed here.

- **NODE21** (https://zenodo.org/records/5548363, CC BY-NC-ND 4.0) must be downloaded from its source. This repository only lists image identifiers with our split, the zone of each nodule, and the positions at which synthetic nodules were placed.
- **NIH ChestX-ray14** must be downloaded from https://nihcc.app.box.com/v/ChestXray-NIHCC. The NIH Clinical Center is the data provider. Please cite Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*, IEEE CVPR 2017, pp. 3462–3471.
