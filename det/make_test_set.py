"""Build the NIH-Det test set in the layout of make_det_data.py (images/test, labels/test, boxes.csv, images.csv).

Input: the OpenCXR-standardised 768-px radiographs written by prepare/standardise_nih.py and annotations/nih_det_boxes.csv.
The images are resized to --long (1024) and the zone of each box is recomputed with Algorithm 1.

--box-frame original (default, as in the paper): the boxes are used in the frame of the original ChestX-ray14 image. OpenCXR crops
  homogeneous borders, so in 14 of the 136 images the standardised image is shifted by 0.5-4% relative to that frame.
--box-frame standardised: the boxes are mapped through the recorded shift (std_* columns of nih_det_images.csv). The CPM of every arm
  rises by 0.003-0.008 and the differences from the baseline keep their size and significance.
"""
import argparse, glob, os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'synth'))
from nets import load_unet
from lung_zones import segment, zones, zone_of

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap.add_argument('--images', default='data/nih_det_std', help='folder with the standardised images, <image>.png')
ap.add_argument('--annotations', default='annotations')
ap.add_argument('--box-frame', choices=['original', 'standardised'], default='original')
ap.add_argument('--unet', default='weights/unet-6v.pt')
ap.add_argument('--out', default='det_data/nihdet')
ap.add_argument('--long', type=int, default=1024)
ap.add_argument('--limit', type=int, default=0, help='debug: only the first N images')
a = ap.parse_args()
R = lambda p: p if os.path.isabs(p) else os.path.join(a.root, p)
out = R(a.out)
for d in ('images/test', 'labels/test'): os.makedirs(f'{out}/{d}', exist_ok=True)
unet = load_unet(R(a.unet))


items = []   # (image_id, loader, [(x1, y1, x2, y2) as fractions of the image])
A = pd.read_csv(R(a.annotations) + '/nih_det_images.csv', dtype={'patient_id': str}); B = pd.read_csv(R(a.annotations) + '/nih_det_boxes.csv')
for r in A.itertuples():
    iid = r.image[:-4]; bb = B[B.image == r.image][['x1', 'y1', 'x2', 'y2']].values / 1024
    if a.box_frame == 'standardised':
        bb = (bb - [r.std_tx, r.std_ty] * 2) / ([r.std_sx, r.std_sy] * 2)
    items.append((iid, lambda p=f'{R(a.images)}/{iid}.png': cv2.imread(p, cv2.IMREAD_GRAYSCALE), bb))
if a.limit: items = items[:a.limit]

imgs, boxes = [], []
for iid, load, bb in items:
    im = load()
    if im is None: raise SystemExit(f'missing image {iid}.png in {a.images}')
    H, W = im.shape; s = a.long / max(H, W)
    if s != 1:
        im = cv2.resize(im, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)
    h, w = im.shape
    cv2.imwrite(f'{out}/images/test/{iid}.png', im)
    zd = zones(segment(unet, im, 1024)) if len(bb) else None
    with open(f'{out}/labels/test/{iid}.txt', 'w') as fh:
        for x1, y1, x2, y2 in bb:
            x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            pt = (cx * 1024 / w, cy * 1024 / h)
            z, zr = (zone_of(pt, zd, True), zone_of(pt, zd)) if zd is not None else (-1, -1)
            boxes.append(dict(image=iid, zone=z, zone_strict=zr, x1=x1, y1=y1, x2=x2, y2=y2, w=x2 - x1, h=y2 - y1, diameter=((x2 - x1) + (y2 - y1)) / 2))
            fh.write(f'0 {cx / w:.6f} {cy / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
    imgs.append(dict(image=iid, patient=iid[:8], W=w, H=h, scale=s, n_boxes=len(bb), split='test'))

imgs, boxes = pd.DataFrame(imgs), pd.DataFrame(boxes)
boxes['split'] = 'test'
imgs.to_csv(f'{out}/images.csv', index=False); boxes.to_csv(f'{out}/boxes.csv', index=False)
open(f'{out}/data.yaml', 'w').write(f'path: {out}\ntrain: images/test\nval: images/test\ntest: images/test\nnames:\n  0: nodule\n')
print(f'images {len(imgs)} (positive {(imgs.n_boxes > 0).sum()}), boxes {len(boxes)}')
if len(boxes): print('boxes by zone:', boxes.zone.value_counts().sort_index().to_dict())
