"""Copy-paste and Poisson-blending controls (no generator).

For every row of a synthesize.py manifest (normally the zone-targeted arm), take the SAME base radiograph and the SAME
nodule centre, and insert a REAL nodule cut from a training-split NODE21 radiograph instead of a generated one:
  * source nodule: a training-split box FROM THE SAME ZONE (so the background brightness is similar; a lung-field
    nodule pasted onto the mediastinum would appear darker than its surroundings), drawn at random among the --knn
    boxes of that zone whose diameter is closest to the manifest diameter; never from a test/val patient;
  * the source patch is the source bounding box; the paste mask is the ellipse inscribed in that box;
  * --mode copy    : alpha-blend the patch with the ellipse mask, eroded by 2*sigma and feathered by a Gaussian
                     (sigma = max(1, D/16)), so the alpha is ~0 at the box edge;
  * --mode poisson : cv2.seamlessClone (normal clone) of the patch with the same ellipse mask;
  * the new annotation is the source box size centred on the manifest centre.
Outputs: <out>/images/*.png and <out>/manifest.csv with the same columns as synthesize.py (+ src_image).
"""
import argparse, os, random
import cv2, numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap.add_argument('--locations', required=True, help='manifest.csv of the arm whose bases/centres are reused')
ap.add_argument('--data', default='det_data/node21', help='images.csv / boxes.csv of the detection set')
ap.add_argument('--mode', choices=['copy', 'poisson'], required=True)
ap.add_argument('--knn', type=int, default=10)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', required=True)
a = ap.parse_args()
R = lambda p: p if os.path.isabs(p) else os.path.join(a.root, p)
rng = random.Random(a.seed)
os.makedirs(R(a.out) + '/images', exist_ok=True)

imgs = pd.read_csv(R(a.data) + '/images.csv', dtype={'patient': str}).set_index('image')
boxes = pd.read_csv(R(a.data) + '/boxes.csv', dtype={'patient': str})
src = boxes[(boxes.split == 'train') & (boxes.w >= 4) & (boxes.h >= 4)].reset_index(drop=True)
loc = pd.read_csv(R(a.locations), dtype={'patient': str})
cache = {}
def load(path):
    if path not in cache:
        if len(cache) > 64: cache.clear()
        cache[path] = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cache[path]

rows = []
for k, r in enumerate(loc.itertuples()):
    base = load(R(imgs.loc[r.base, 'path'])).copy(); H, W = base.shape
    pool = src[src.zone == r.zone] if (src.zone == r.zone).sum() >= a.knn else src
    sc = W / 1024.0                                         # NODE21 sources are 1024 px
    order = np.argsort(np.abs(pool.diameter.values * sc - r.diameter))[:a.knn]
    s = pool.iloc[int(rng.choice(list(order)))]
    simg = load(R(imgs.loc[s.image, 'path']))
    x1, y1 = int(round(s.x1)), int(round(s.y1)); w, h = int(round(s.w)), int(round(s.h))
    x1, y1 = max(0, x1), max(0, y1); w, h = min(w, simg.shape[1] - x1), min(h, simg.shape[0] - y1)
    patch = simg[y1:y1 + h, x1:x1 + w]
    if sc != 1.0:
        patch = cv2.resize(patch, (max(4, round(w * sc)), max(4, round(h * sc))), interpolation=cv2.INTER_AREA); h, w = patch.shape
    mask = np.zeros((h, w), np.uint8); cv2.ellipse(mask, (w // 2, h // 2), (max(1, w // 2 - 1), max(1, h // 2 - 1)), 0, 0, 360, 255, -1)
    # keep the whole patch inside the base image (shift the centre inwards if needed)
    cx = int(np.clip(round(r.cx), w // 2 + 2, W - (w - w // 2) - 2)); cy = int(np.clip(round(r.cy), h // 2 + 2, H - (h - h // 2) - 2))
    bx1, by1 = cx - w // 2, cy - h // 2
    if a.mode == 'copy':
        D = (w + h) / 2
        sig = max(1.0, D / 16); e = max(1, int(round(2 * sig)))
        # erode first so that the feathered alpha has decayed to ~0 at the box edge (no visible rectangle)
        alpha = cv2.GaussianBlur(cv2.erode(mask, np.ones((2 * e + 1, 2 * e + 1), np.uint8)).astype(np.float32) / 255, (0, 0), sig)
        yy, xx = np.mgrid[0:h, 0:w]; edge = np.minimum.reduce([xx, yy, w - 1 - xx, h - 1 - yy]).astype(np.float32)
        alpha *= np.clip(edge / e, 0, 1)   # force alpha to 0 on the box boundary (small or clipped boxes)
        roi = base[by1:by1 + h, bx1:bx1 + w].astype(np.float32)
        base[by1:by1 + h, bx1:bx1 + w] = np.clip(np.round(alpha * patch + (1 - alpha) * roi), 0, 255).astype(np.uint8)
    else:
        out = cv2.seamlessClone(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR), cv2.cvtColor(base, cv2.COLOR_GRAY2BGR), mask,
                                (bx1 + w // 2, by1 + h // 2), cv2.NORMAL_CLONE)
        base = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    name = f'{a.mode}_{a.seed}_{k:05d}.png'
    cv2.imwrite(R(a.out) + '/images/' + name, base)
    rows.append(dict(path=os.path.join(a.out, 'images', name), base=r.base, patient=r.patient, W=W, H=H, zone=r.zone,
                     cx=cx, cy=cy, x1=bx1, y1=by1, x2=bx1 + w, y2=by1 + h, diameter=round((w + h) / 2, 1), label=1,
                     src_image=s.image, src_zone=s.zone))
pd.DataFrame(rows).to_csv(R(a.out) + '/manifest.csv', index=False)
print(f'{a.mode}: wrote {len(rows)} images to {a.out}')
