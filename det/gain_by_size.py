"""Exploratory: where does augmentation help? Lesion sensitivity at each run's 1-FP/image threshold, stratified by
nodule size (diameter tertiles of each test set) and local contrast (tertiles), mean over 3 seeds, per arm.
Contrast = (mean inside the inscribed ellipse - mean of a ring 0.25 D wide outside the box) / ring s.d., on the test image.
Paired bootstrap over images (1,000) for zone-targeted / random vs baseline within each stratum.
Output: results/gain_by_size.csv + printed tables.
"""
import os, cv2, numpy as np, pandas as pd
root = os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(root)
ARMS = ['B0_baseline', 'A_targeted', 'A_random', 'A_copypaste', 'A_poisson']
rows = []
for sn in ['node21', 'nihdet']:
    d = f'det_data/{sn}'
    gts = pd.read_csv(f'{d}/boxes.csv'); gts = gts[gts.split == 'test'].reset_index(drop=True)
    FR = pd.read_csv(f'{d}/images.csv').set_index('image')
    con = []
    for r in gts.itertuples():
        im = cv2.imread(f'{d}/images/test/{r.image}.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)
        H, W = im.shape
        k = W / FR.loc[r.image, 'W']          # boxes are in the images.csv frame; rescale to the stored image
        x1, y1, x2, y2 = r.x1 * k, r.y1 * k, r.x2 * k, r.y2 * k
        cx, cy, a, b = (x1 + x2) / 2, (y1 + y2) / 2, max((x2 - x1) / 2, 2), max((y2 - y1) / 2, 2)
        m = 0.25 * (a + b)
        yy, xx = np.mgrid[0:H, 0:W]
        ins = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 <= 1
        box = (xx >= x1 - m) & (xx <= x2 + m) & (yy >= y1 - m) & (yy <= y2 + m)
        ring = box & ~((xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2))
        con.append((im[ins].mean() - im[ring].mean()) / (im[ring].std() + 1e-6) if ring.any() else np.nan)
    gts['contrast'] = con
    gts['size_t'] = pd.qcut(gts.diameter, 3, labels=['small', 'medium', 'large'])
    gts['con_t'] = pd.qcut(gts.contrast, 3, labels=['low', 'mid', 'high'])
    det = {}
    for a in ARMS:
        D = []
        for s in range(3):
            run = f'det_runs/{a}_s{s}/eval_{sn}'
            thr = float(pd.read_csv(f'{run}/froc.csv').set_index('fp_per_image').loc[1, 'threshold'])
            les = pd.read_csv(f'{run}/lesions.csv')
            D.append((les.score.values > thr).astype(float))
        det[a] = np.mean(D, axis=0)
    imgs = gts.image.unique(); idx = gts.image.map({k: i for i, k in enumerate(imgs)}).values
    rng = np.random.default_rng(0); W = []
    for _ in range(1000):
        W.append(np.bincount(rng.integers(0, len(imgs), len(imgs)), minlength=len(imgs))[idx])
    W = np.array(W, float)
    for col in ['size_t', 'con_t']:
        for lev in gts[col].cat.categories:
            m = (gts[col] == lev).values
            row = dict(set=sn, strat=col, level=lev, n=int(m.sum()), diam_med=float(gts.diameter[m].median()),
                       con_med=float(gts.contrast[m].median()))
            for a in ARMS: row[a] = det[a][m].mean()
            for a in ['A_targeted', 'A_random']:
                dd = (W[:, m] * (det[a][m] - det['B0_baseline'][m])).sum(1) / W[:, m].sum(1)
                row[f'{a}_diff'] = det[a][m].mean() - det['B0_baseline'][m].mean()
                row[f'{a}_p'] = max(2 * min((dd <= 0).mean(), (dd >= 0).mean()), 0.001)
            rows.append(row)
    print(sn, 'done', flush=True)
df = pd.DataFrame(rows); df.to_csv('results/gain_by_size.csv', index=False)
pd.set_option('display.width', 250)
print(df.round(3).to_string(index=False))
