"""Build the detection dataset from NODE21 (1024 px, YOLO boxes).

* Patient id: NIH patient (first 8 chars of the original ChestX-ray14 name) for chestxray14-derived positives;
  every other image is its own patient (PadChest / JSRT / Open-I ids and NODE21 negatives carry no patient id).
* Patient-level split train/val/test = 70/10/20 (seed fixed), stratified by "has nodule" and by the hardest zone
  of the patient's nodules (3 > 2 > 1), so each test zone gets enough positives.
* Patients that also appear in the NIH-Det test set are forced into test.
* Zone of every box = zone of its centre, from lung_zones.zones() on the 1024-px image (same code as synthesis).
* Output (under --out): images/<split>/*.png (symlinks), labels/<split>/*.txt (YOLO, space separated),
  boxes.csv (one row per box: image, patient, split, source, zone, x1..y2 in px, w, h, diameter),
  images.csv (one row per image), data.yaml.
"""
import argparse, os, sys, glob
import cv2, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'synth'))
from nets import load_unet
from lung_zones import segment, zones, zone_of

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap.add_argument('--node21', default='data/node21')
ap.add_argument('--names', default='data/node21/filenames_orig_and_new.csv', help='from cxr_images/original_data of the NODE21 release')
ap.add_argument('--unet', default='weights/unet-6v.pt')
ap.add_argument('--out', default='det_data/node21')
ap.add_argument('--seed', type=int, default=2026)
ap.add_argument('--frac', default='0.7,0.1,0.2')
ap.add_argument('--force-test', default='annotations/nih_det_images.csv',
                help='patients of the NIH-Det test set (column patient_id) are forced into test, so the detector never trains on them')
a = ap.parse_args()
R = lambda p: os.path.join(a.root, p)

names = pd.read_csv(R(a.names))
src = dict(zip(names.node21_img_id, names.orig_dataset))
orig = dict(zip(names.node21_img_id, names.original_image_name))
unet = load_unet(R(a.unet))

imgs, boxes = [], []
for p in sorted(glob.glob(R(a.node21) + '/images/*.png')):
    iid = os.path.splitext(os.path.basename(p))[0]
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE); H, W = im.shape
    s = src.get(iid, 'negative' if iid.startswith('c') else 'unknown')
    pat = orig[iid][:8] if s == 'chestxray14' else iid
    lab = R(a.node21) + f'/labels/{iid}.txt'
    rows = []
    if os.path.exists(lab):
        for line in open(lab):
            v = [float(t) for t in line.replace(',', ' ').split()]
            if len(v) == 5: rows.append(v)
    zd = zones(segment(unet, im, 1024)) if rows else None
    for c, xc, yc, w, h in rows:
        cx, cy = xc * W, yc * H
        pt = (cx * 1024 / W, cy * 1024 / H)
        z, zr = (zone_of(pt, zd, True), zone_of(pt, zd)) if zd is not None else (-1, -1)
        boxes.append(dict(image=iid, patient=pat, source=s, zone=z, zone_strict=zr, x1=cx - w * W / 2, y1=cy - h * H / 2,
                          x2=cx + w * W / 2, y2=cy + h * H / 2, w=w * W, h=h * H, diameter=(w * W + h * H) / 2))
    imgs.append(dict(image=iid, patient=pat, source=s, path=p, W=W, H=H, n_boxes=len(rows), seg_ok=zd is not None if rows else None))
imgs, boxes = pd.DataFrame(imgs), pd.DataFrame(boxes)

# ---- patient-level stratified split ----
pz = boxes.assign(zr=boxes.zone.map({1: 1, 2: 2, 3: 3, 0: 0, -1: 0})).groupby('patient').zr.max()
pat = imgs.groupby('patient').n_boxes.sum().gt(0).rename('pos').to_frame().join(pz).fillna({'zr': -1})
pat['stratum'] = np.where(pat.pos, 'pos_z' + pat.zr.astype(int).astype(str), 'neg')
rng = np.random.default_rng(a.seed); f = [float(v) for v in a.frac.split(',')]
assign = {}
for _, g in pat.groupby('stratum'):
    ids = rng.permutation(g.index.values); n = len(ids)
    n_tr, n_va = int(round(n * f[0])), int(round(n * f[1]))
    for i, pid in enumerate(ids):
        assign[pid] = 'train' if i < n_tr else 'val' if i < n_tr + n_va else 'test'
forced = set(pd.read_csv(R(a.force_test), dtype={'patient_id': str}).patient_id) if a.force_test else set()
for pid in forced & set(assign): assign[pid] = 'test'
print('patients forced into test (shared with NIH-Det):', len(forced & set(assign)))
imgs['split'] = imgs.patient.map(assign); boxes['split'] = boxes.patient.map(assign)

# ---- write YOLO layout ----
out = R(a.out)
for sp in ('train', 'val', 'test'):
    os.makedirs(f'{out}/images/{sp}', exist_ok=True); os.makedirs(f'{out}/labels/{sp}', exist_ok=True)
for r in imgs.itertuples():
    dst = f'{out}/images/{r.split}/{r.image}.png'
    if not os.path.lexists(dst): os.symlink(os.path.abspath(r.path), dst)
    with open(f'{out}/labels/{r.split}/{r.image}.txt', 'w') as fh:
        for b in boxes[boxes.image == r.image].itertuples():
            fh.write(f'0 {(b.x1 + b.x2) / 2 / r.W:.6f} {(b.y1 + b.y2) / 2 / r.H:.6f} {b.w / r.W:.6f} {b.h / r.H:.6f}\n')
imgs.to_csv(f'{out}/images.csv', index=False); boxes.to_csv(f'{out}/boxes.csv', index=False)
open(f'{out}/data.yaml', 'w').write(f'path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: nodule\n')

print('images by split / positive:\n', imgs.assign(pos=imgs.n_boxes > 0).groupby(['split', 'pos']).size().unstack())
print('boxes by split / zone:\n', boxes.groupby(['split', 'zone']).size().unstack(fill_value=0))
print('boxes by source / zone:\n', boxes.groupby(['source', 'zone']).size().unstack(fill_value=0))
print('patients:', imgs.patient.nunique(), '| segmentation failures on positive images:', int((imgs.seg_ok == False).sum()))
