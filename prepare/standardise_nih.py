"""Standardise ChestX-ray14 radiographs with OpenCXR (energy-based normalisation, no lung cropping, 768 x 768 output).

Needs its own environment, because OpenCXR 1.3.14 pins old packages:
    python3.8 -m venv venv_opencxr && venv_opencxr/bin/pip install -r requirements-opencxr.txt
OpenCXR crops homogeneous borders, so the output can be shifted relative to the input. The mapping is written to <out>/frames.csv as
fractions of the image size: x_original = std_sx * x_standardised + std_tx (same for y).

Our copies of the NIH-Det radiographs were 1,152 x 1,152 pixels, whereas the images distributed by the NIH are 1,024 x 1,024. With the
1,152-px copies this script reproduces the images of the paper up to rounding (at most 1 grey level, in 0.02% of the pixels on average).
Other input sizes are first resized to 1,152 x 1,152 (bilinear; --input-size 0 disables this), so small differences are expected.
"""
import argparse, glob, os
import numpy as np, opencxr, pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True, help='folder searched recursively for the ChestX-ray14 PNG files')
ap.add_argument('--list', default='annotations/nih_det_images.csv', help='CSV with a column "image"')
ap.add_argument('--out', default='data/nih_det_std')
ap.add_argument('--input-size', type=int, default=1152)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
paths = {os.path.basename(p): p for p in glob.glob(f'{a.src}/**/*.png', recursive=True)}
alg = opencxr.load(opencxr.algorithms.cxr_standardize)
rows = []
for name in pd.read_csv(a.list).image:
    im = Image.open(paths[name]).convert('L')
    if a.input_size and im.size != (a.input_size, a.input_size): im = im.resize((a.input_size, a.input_size), Image.BILINEAR)
    x = np.uint32(np.asarray(im).T / 255 * 4096)                       # OpenCXR arrays are ordered (x, y)
    s, _, changes = alg.run(x, (1, 1), do_crop_to_lung_box=False, final_square_size=768)
    Image.fromarray(np.uint8(s / (s.max() - s.min()) * 255).T).save(f'{a.out}/{name}')
    # output pixel -> input pixel: undo padding, resizing and cropping in reverse order
    scale, shift = [1.0, 1.0], [0.0, 0.0]
    for op, p in reversed(changes):
        if op == 'sc_pad_axis_with_total': shift[p[0]] -= p[1] // 2
        elif op == 'sc_resize_to_x_y':
            for k in (0, 1): f = p[k] / p[k + 2]; scale[k] *= f; shift[k] *= f
        elif op == 'sc_crop_with_params': shift[0] += p[2]; shift[1] += p[4]
        else: raise ValueError(op)
    n_in = x.shape
    rows.append((name, scale[0] * 768 / n_in[0], shift[0] / n_in[0], scale[1] * 768 / n_in[1], shift[1] / n_in[1]))
pd.DataFrame(rows, columns=['image', 'std_sx', 'std_tx', 'std_sy', 'std_ty']).to_csv(f'{a.out}/frames.csv', index=False)
print(f'standardised {len(rows)} images')
