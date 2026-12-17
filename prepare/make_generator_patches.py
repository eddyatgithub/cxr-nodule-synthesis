"""Build the 256 x 256 training pairs of the nodule generator from NODE21 (pix2pixHD layout: train_A = masked input, train_B = target).

One patch per nodule image (the last annotated nodule of the image), centred on the nodule and shifted inwards at the image
border. In the input, the nodule bounding box enlarged by a factor of 1.2 in width and height is filled with black.
"""
import argparse, glob, os
import cv2

ap = argparse.ArgumentParser()
ap.add_argument('--node21', default='data/node21', help='folder with images/*.png (1024 px) and labels/*.txt (YOLO)')
ap.add_argument('--out', default='data/generator_patches')
ap.add_argument('--enlarge', type=float, default=1.2)
a = ap.parse_args()
for d in ('train_A', 'train_B'): os.makedirs(f'{a.out}/{d}', exist_ok=True)
n = 0
for lab in sorted(glob.glob(f'{a.node21}/labels/*.txt')):
    rows = [[float(t) for t in l.replace(',', ' ').split()] for l in open(lab)]
    rows = [r for r in rows if len(r) == 5]
    if not rows: continue
    iid = os.path.splitext(os.path.basename(lab))[0]
    im = cv2.imread(f'{a.node21}/images/{iid}.png', cv2.IMREAD_GRAYSCALE)
    if im is None: continue
    H, W = im.shape
    _, xc, yc, w, h = rows[-1]
    w, h = w * W * a.enlarge / 2, h * H * a.enlarge / 2
    masked = im.copy()
    masked[int(yc * H - h):int(yc * H + h), int(xc * W - w):int(xc * W + w)] = 0
    cx, cy = min(max(int(xc * W), 128), W - 128), min(max(int(yc * H), 128), H - 128)
    for d, x in (('train_A', masked), ('train_B', im)):
        cv2.imwrite(f'{a.out}/{d}/{iid}_0.png', x[cy - 128:cy + 128, cx - 128:cx + 128])
    n += 1
print(f'wrote {n} pairs to {a.out}')
