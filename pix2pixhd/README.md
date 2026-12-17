# Generator training

`grayscale_and_resize_conv.patch` applies to [NVIDIA/pix2pixHD](https://github.com/NVIDIA/pix2pixHD) at commit `14b3b3c`. It makes three changes:

| File | Change |
| :--- | :--- |
| `models/networks.py` | In the global generator, every transposed convolution of the upsampling path is replaced by ×2 bilinear upsampling and a 3 × 3 convolution. This removes checkerboard artefacts. |
| `data/base_dataset.py`, `data/aligned_dataset.py` | Single-channel input and output images. |
| `models/pix2pixHD_model.py` | Single-channel support for the VGG loss. It is not used here, because the model is trained with `--no_vgg_loss`. |

`train.sh` clones pix2pixHD, applies the patch and trains with the settings of the paper. All options that are not listed there keep the pix2pixHD defaults.

`python_compat.patch` only replaces `fractions.gcd`, which was removed in Python 3.9. `train.sh` needs the package `dominate` (see `requirements.txt`).
