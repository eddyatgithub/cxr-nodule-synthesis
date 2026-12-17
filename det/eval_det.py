"""Detector evaluation: zone-wise lesion sensitivity, FROC and image-level AUC on one or more test sets.

For each test set (det_data/<set>, built by make_det_data.py / make_test_set.py):
  1. predict every test image (conf >= 0.001, imgsz 1024) -> preds.csv (image, score, x1..y2 in native px);
  2. lesion matching per image, predictions in descending score: a prediction hits the first still-unmatched GT box
     with IoU >= --iou (default 0.2); otherwise it is a false positive (duplicates on a matched lesion count as FP);
  3. FROC: lesion sensitivity at 0.125/0.25/0.5/1/2/4/8 mean FP per image (all test images, incl. negatives);
     CPM = mean of those 7 values; the same operating thresholds are applied to each zone (zone of the GT box);
  4. image-level AUC (image score = max box score; label = image has >= 1 box);
  5. 95% CIs by bootstrap over images (--boot, default 1000), stratified by positive/negative.
Outputs: <run>/eval_<set>/{preds.csv, lesions.csv, froc.csv, summary.json}.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_metrics import match as _match, froc

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap.add_argument('--run', required=True, help='det_runs/<name>')
ap.add_argument('--sets', nargs='+', default=['det_data/node21', 'det_data/nihdet'])
ap.add_argument('--iou', type=float, default=0.2)
ap.add_argument('--boot', type=int, default=1000)
ap.add_argument('--batch', type=int, default=16)
a = ap.parse_args()
R = lambda p: p if os.path.isabs(p) else os.path.join(a.root, p)
match = lambda preds, gts: _match(preds, gts, a.iou)
def auc(y, s):
    y = np.asarray(y); s = np.asarray(s); pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    # Mann-Whitney U with average ranks for ties
    allv = np.concatenate([pos, neg]); _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    csum = np.cumsum(cnt); avg = csum - (cnt - 1) / 2; ranks = avg[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def metrics(les, fp_df, imgs):
    n = len(imgs); fr = froc(les, fp_df.score.values, n)
    m = {'n_images': n, 'n_lesions': len(les), 'cpm': float(np.nanmean([v[1] for v in fr.values()]))}
    for f, (thr, se) in fr.items():
        m[f'sens@{f}'] = se
        for z in (1, 2, 3):
            lz = les[les.zone == z]; m[f'z{z}_sens@{f}'] = float((lz.score > thr).mean()) if len(lz) else np.nan
    m['auc_image'] = auc((imgs.n_boxes > 0).astype(int), imgs.img_score)
    return m


from ultralytics import YOLO
model = YOLO(os.path.join(R(a.run), 'weights', 'best.pt'))
for st in a.sets:
    d = R(st); od = os.path.join(R(a.run), 'eval_' + os.path.basename(d)); os.makedirs(od, exist_ok=True)
    imgs = pd.read_csv(f'{d}/images.csv', dtype={'patient': str}); imgs = imgs[imgs.split == 'test'].reset_index(drop=True)
    gts = pd.read_csv(f'{d}/boxes.csv'); gts = gts[gts.split == 'test'].reset_index(drop=True)
    rows = []
    paths = [f'{d}/images/test/{i}.png' for i in imgs.image]
    for k in range(0, len(paths), a.batch):
        for res in model.predict(paths[k:k + a.batch], imgsz=1024, conf=0.001, iou=0.6, max_det=100, verbose=False, stream=True):
            iid = os.path.splitext(os.path.basename(res.path))[0]
            for (x1, y1, x2, y2), sc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                rows.append((iid, float(sc), x1, y1, x2, y2))
    preds = pd.DataFrame(rows, columns=['image', 'score', 'x1', 'y1', 'x2', 'y2']); preds.to_csv(f'{od}/preds.csv', index=False)
    imgs['img_score'] = imgs.image.map(preds.groupby('image').score.max()).fillna(0.0)

    # matching is per image, so do it once per image and reuse it for the point estimate and the bootstrap
    fp_by_img = {}
    for img, p in preds.groupby('image', sort=False):
        fp_by_img[img] = match(p, gts[gts.image == img])[1]
    les = match(preds, gts)[0]; les.to_csv(f'{od}/lesions.csv', index=False)
    fp = np.concatenate(list(fp_by_img.values())) if fp_by_img else np.array([])
    point = metrics(les, pd.DataFrame({'score': fp}), imgs)

    rng = np.random.default_rng(0); boots = []
    pos = imgs[imgs.n_boxes > 0].image.values; neg = imgs[imgs.n_boxes == 0].image.values
    lz = {k: g for k, g in les.groupby('image')}; I0 = imgs.set_index('image')
    for _ in range(a.boot):
        s = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg)) if len(neg) else np.array([], dtype=object)])
        L = pd.concat([lz[i] for i in s if i in lz], ignore_index=True)
        F = pd.DataFrame({'score': np.concatenate([fp_by_img.get(i, np.array([])) for i in s])})
        boots.append(metrics(L, F, I0.loc[s].reset_index()))
    B = pd.DataFrame(boots)
    summary = {k: {'est': v, 'lo': float(B[k].quantile(0.025)), 'hi': float(B[k].quantile(0.975))} if k in B else v
               for k, v in point.items()}
    summary['iou'] = a.iou
    summary['n_lesions_by_zone'] = les.zone.value_counts().sort_index().to_dict()
    json.dump(summary, open(f'{od}/summary.json', 'w'), indent=1, default=float)
    fr = froc(les, fp, len(imgs))
    pd.DataFrame([dict(fp_per_image=f, threshold=t, sensitivity=se) for f, (t, se) in fr.items()]).to_csv(f'{od}/froc.csv', index=False)
    print(f"[{os.path.basename(d)}] images {len(imgs)} lesions {len(les)} | CPM {point['cpm']:.3f} | sens@0.25 {point['sens@0.25']:.3f} "
          f"sens@1 {point['sens@1']:.3f} | zone sens@1: " + ' '.join(f"z{z}={point[f'z{z}_sens@1']:.3f}" for z in (1, 2, 3))
          + f" | image AUC {point['auc_image']:.3f}")
