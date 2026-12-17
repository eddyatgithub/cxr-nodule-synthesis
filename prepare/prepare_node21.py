"""Convert the NODE21 release (https://zenodo.org/records/5548363) to 8-bit PNG images and YOLO label files.

Input : cxr_images/proccessed_data/{images/*.mha, metadata.csv} (folder names as spelled in the release)
        and cxr_images/original_data/filenames_orig_and_new.csv (original file names, used for the patient-level split)
Output: <out>/images/*.png (1,024 x 1,024), <out>/labels/*.txt ("0 xc yc w h", fractions of the image size)
Image n1059 (three nodules) was absent from the copy used in the paper and is skipped by default (--skip "" keeps it).
"""
import argparse, glob, os, shutil
import cv2, numpy as np, pandas as pd, SimpleITK as sitk

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True, help='.../cxr_images')
ap.add_argument('--out', default='data/node21')
ap.add_argument('--skip', nargs='*', default=['n1059'])
a = ap.parse_args()
for d in ('images', 'labels'): os.makedirs(f'{a.out}/{d}', exist_ok=True)
size = {}
for p in sorted(glob.glob(f'{a.src}/proccessed_data/images/*.mha')):
    iid = os.path.splitext(os.path.basename(p))[0]
    if iid in a.skip: continue
    x = np.squeeze(sitk.GetArrayFromImage(sitk.ReadImage(p))).astype(np.float64)
    size[iid] = x.shape
    cv2.imwrite(f'{a.out}/images/{iid}.png', (x / x.max() * 255).astype(np.uint8))
shutil.copy(f'{a.src}/original_data/filenames_orig_and_new.csv', a.out)
m = pd.read_csv(f'{a.src}/proccessed_data/metadata.csv')
m['iid'] = m.img_name.str.replace('.mha', '', regex=False)
m = m[(m.label == 1) & m.iid.isin(size)]
for iid, g in m.groupby('iid', sort=False):
    H, W = size[iid]
    with open(f'{a.out}/labels/{iid}.txt', 'w') as fh:
        for r in g.itertuples():
            fh.write(f'0 {(r.x + r.width / 2) / W} {(r.y + r.height / 2) / H} {r.width / W} {r.height / H}\n')
print(f'{len(size)} images, {m.iid.nunique()} with {len(m)} nodules')
