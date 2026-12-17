"""Where do the false positives of each arm fall, and how do real lesion scores shift by zone?

For every test image of NODE21 and NIH-Det, zones are recomputed (same U-Net + lung_zones as make_det_data). For each
run, predictions are matched as in eval_det; at the run's own 1-FP/image threshold, false positives are assigned to the
zone of their box centre (0 = outside all zones). Also reports the median score of real lesions per zone.
Output: printed table (mean over seeds) + results/fp_zone.csv.
"""
import os, sys, cv2, numpy as np, pandas as pd
root = os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(root); sys.path.insert(0, 'synth')
from nets import load_unet
from lung_zones import segment, zones, zone_of

ARMS = ['B0_baseline', 'A_targeted', 'A_random', 'A_copypaste', 'A_poisson']
unet = load_unet('weights/unet-6v.pt')


def iou(b, B):
    ix = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i)


out = []
for sn in ['node21', 'nihdet']:
    d = f'det_data/{sn}'
    imgs = pd.read_csv(f'{d}/images.csv', dtype={'patient': str}); imgs = imgs[imgs.split == 'test'].reset_index(drop=True)
    gts = pd.read_csv(f'{d}/boxes.csv'); gts = gts[gts.split == 'test'].reset_index(drop=True)
    zd, fr = {}, {}
    for r in imgs.itertuples():
        im = cv2.imread(f'{d}/images/test/{r.image}.png', cv2.IMREAD_GRAYSCALE)
        zd[r.image] = zones(segment(unet, im, 1024)); fr[r.image] = (r.W, r.H)
    n = len(imgs)
    for a in ARMS:
        for s in range(3):
            run = f'det_runs/{a}_s{s}/eval_{sn}'
            P = pd.read_csv(f'{run}/preds.csv'); thr = float(pd.read_csv(f'{run}/froc.csv').set_index('fp_per_image').loc[1, 'threshold'])
            les = pd.read_csv(f'{run}/lesions.csv')
            gp = {k: g for k, g in gts.groupby('image')}
            fpz = {0: 0, 1: 0, 2: 0, 3: 0}
            for img, p in P[P.score > thr].groupby('image'):
                g = gp.get(img); used = set()
                G = g[['x1', 'y1', 'x2', 'y2']].values if g is not None else np.zeros((0, 4))
                W, H = fr[img]
                for r in p.sort_values('score', ascending=False).itertuples():
                    if len(G):
                        ov = iou(np.array([r.x1, r.y1, r.x2, r.y2]), G); ov[list(used)] = -1; j = int(np.argmax(ov))
                        if ov[j] >= 0.2: used.add(j); continue
                    pt = ((r.x1 + r.x2) / 2 * 1024 / W, (r.y1 + r.y2) / 2 * 1024 / H)
                    fpz[zone_of(pt, zd[img], True)] += 1
            row = dict(set=sn, arm=a, seed=s, thr=thr, **{f'fp_z{k}': v / n for k, v in fpz.items()})
            for z in (1, 2, 3):
                row[f'medscore_z{z}'] = float(les[les.zone == z].score.clip(lower=0).median())
            out.append(row)
    print(sn, 'done', flush=True)
df = pd.DataFrame(out); df.to_csv('results/fp_zone.csv', index=False)
pd.set_option('display.width', 200)
print(df.groupby(['set', 'arm'], sort=False).mean(numeric_only=True).drop(columns='seed').round(3).to_string())
