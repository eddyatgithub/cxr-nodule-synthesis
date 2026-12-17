"""Detection statistics: seed-averaged metrics, bootstrap CIs and paired-bootstrap tests between arms.

Uses the predictions written by eval_det.py (det_runs/<arm>_s<seed>/eval_<set>/preds.csv). Each bootstrap resample draws test images
with replacement, stratified by nodule presence; the same resample is applied to every run, each run's metrics are computed on it and
averaged over the seeds of an arm, and arm differences are taken on these seed means. Two-sided P = 2 * min(P(diff <= 0), P(diff >= 0)),
floored at 1/2000. Metrics: CPM; lesion sensitivity at 1 FP/image overall and per zone; zone-wise CPM.

  --set node21 | nihdet
  --exclude none      all images (primary analysis)
            overlap   NIH-Det only: without the 10 patients who also have images in the NODE21 training data (Supplementary Table S7)
  --resample image | patient   patient = resample NIH-Det patients instead of images
Output: results/stats_<set>[_<exclude>][_patient].json and printed tables.
"""
import argparse, json, os, numpy as np, pandas as pd

root = os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(root)
ARMS = ['B0_baseline', 'A_targeted', 'A_random', 'A_copypaste', 'A_poisson', 'A_targeted_rect4', 'A_random_rect4']
ap = argparse.ArgumentParser()
ap.add_argument('--set', choices=['node21', 'nihdet'], required=True)
ap.add_argument('--exclude', choices=['none', 'overlap'], default='none')
ap.add_argument('--resample', choices=['image', 'patient'], default='image')
ap.add_argument('--out', default='results')
opt = ap.parse_args()
if opt.set == 'node21' and (opt.exclude != 'none' or opt.resample != 'image'): ap.error('--exclude and --resample patient apply to nihdet only')
SETS = {opt.set: f'det_data/{opt.set}'}
FPS = [0.125, 0.25, 0.5, 1, 2, 4, 8]
COMP = [('A_targeted', 'B0_baseline'), ('A_random', 'B0_baseline'), ('A_copypaste', 'B0_baseline'),
        ('A_poisson', 'B0_baseline'), ('A_targeted', 'A_random'), ('A_targeted', 'A_copypaste'),
        ('A_targeted', 'A_poisson'), ('A_targeted_rect4', 'B0_baseline'), ('A_random_rect4', 'B0_baseline'),
        ('A_targeted_rect4', 'A_random_rect4'), ('A_targeted_rect4', 'A_targeted'), ('A_random_rect4', 'A_random')]
NB = 2000


def iou(b, B):
    ix = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i)


def prep(preds, gts, img_idx):
    """-> fp (score, image index) arrays, lesion (score, image index, zone) arrays; same rule as eval_det.match."""
    fs, fi, ls = [], [], {}
    gp = {k: g for k, g in gts.groupby('image')}
    for img, p in preds.groupby('image'):
        g = gp.get(img); used = set()
        G = g[['x1', 'y1', 'x2', 'y2']].values if g is not None else np.zeros((0, 4))
        for r in p.sort_values('score', ascending=False).itertuples():
            if len(G):
                ov = iou(np.array([r.x1, r.y1, r.x2, r.y2]), G)
                ov[list(used)] = -1
                j = int(np.argmax(ov))
                if ov[j] >= 0.2:
                    used.add(j); ls[g.index[j]] = r.score; continue
            fs.append(r.score); fi.append(img_idx[img])
    lsc = np.array([ls.get(i, -np.inf) for i in gts.index])
    return (np.array(fs), np.array(fi, dtype=int)), (lsc, gts.image.map(img_idx).values, gts.zone.values)


def metrics(fp, les, w, n):
    fs, fi = fp; lsc, li, lz = les
    o = np.argsort(-fs); s = fs[o]; cw = np.cumsum(w[fi[o]]); lw = w[li]
    out = {}
    thr = []
    for f in FPS:
        k = np.floor(f * n + 1e-9); j = np.searchsorted(cw, k, side='right')
        thr.append(s[j] if j < len(s) else -np.inf)
    def sens(t, m): return float((lw[m] * (lsc[m] > t)).sum() / lw[m].sum()) if lw[m].sum() > 0 else np.nan
    allm = np.ones(len(lsc), bool)
    out['cpm'] = float(np.mean([sens(t, allm) for t in thr]))
    out['sens@1'] = sens(thr[3], allm)
    for z in (1, 2, 3):
        m = lz == z
        out[f'z{z}@1'] = sens(thr[3], m)
        out[f'z{z}_cpm'] = float(np.mean([sens(t, m) for t in thr]))
    return out


res = {}
for sn, d in SETS.items():
    imgs = pd.read_csv(f'{d}/images.csv', dtype={'patient': str}); imgs = imgs[imgs.split == 'test'].reset_index(drop=True)
    gts = pd.read_csv(f'{d}/boxes.csv'); gts = gts[gts.split == 'test'].reset_index(drop=True)
    if opt.exclude == 'overlap':
        A = pd.read_csv('annotations/nih_det_images.csv', dtype={'patient_id': str})
        drop = set(A[A.patient_in_node21_generator_training | A.patient_in_node21_detector_training].patient_id)
        imgs = imgs[~imgs.patient.isin(drop)].reset_index(drop=True); gts = gts[gts.image.isin(imgs.image)].reset_index(drop=True)
    idx = {k: i for i, k in enumerate(imgs.image)}; n = len(imgs)
    runs = {}
    for a in ARMS:
        runs[a] = []
        for s in range(3):
            p = f'det_runs/{a}_s{s}/eval_{sn}/preds.csv'
            if not os.path.exists(p): raise SystemExit(f'missing {p}')
            P = pd.read_csv(p); runs[a].append(prep(P[P.image.isin(idx)], gts, idx))
    pos = np.where(imgs.n_boxes.values > 0)[0]; neg = np.where(imgs.n_boxes.values == 0)[0]
    one = np.ones(n)
    point = {a: pd.DataFrame([metrics(fp, les, one, n) for fp, les in runs[a]]).mean().to_dict() for a in ARMS}
    rng = np.random.default_rng(0); B = {a: [] for a in ARMS}
    for b in range(NB):
        if opt.resample == 'patient':
            pi = imgs.groupby('patient').indices; ks = list(pi); smp = np.concatenate([pi[ks[j]] for j in rng.integers(0, len(ks), len(ks))])
        else:
            smp = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg)) if len(neg) else np.array([], int)])
        w = np.bincount(smp, minlength=n).astype(float)
        for a in ARMS:
            B[a].append(pd.DataFrame([metrics(fp, les, w, w.sum()) for fp, les in runs[a]]).mean().to_dict())
    B = {a: pd.DataFrame(v) for a, v in B.items()}
    keys = list(point['B0_baseline'].keys())
    arm = {a: {k: dict(est=point[a][k], lo=float(B[a][k].quantile(.025)), hi=float(B[a][k].quantile(.975)))
               for k in keys} | {'n_seeds': len(runs[a])} for a in ARMS}
    cmp = {}
    for x, y in COMP:
        dd = B[x] - B[y]; cmp[f'{x} - {y}'] = {}
        for k in keys:
            dk = dd[k].dropna()
            pv = max(2 * min((dk <= 0).mean(), (dk >= 0).mean()), 1 / NB)
            cmp[f'{x} - {y}'][k] = dict(diff=point[x][k] - point[y][k], lo=float(dk.quantile(.025)),
                                        hi=float(dk.quantile(.975)), p=float(min(pv, 1)))
    res[sn] = dict(n_images=n, n_lesions=int(len(gts)), n_lesions_zone=gts.zone.value_counts().sort_index().to_dict(),
                   arms=arm, comparisons=cmp)
    print(f'\n## {sn}: {n} images, {len(gts)} lesions, by zone {res[sn]["n_lesions_zone"]}')
    for a in ARMS:
        print(f'{a:12s} ' + ' '.join(f"{k} {arm[a][k]['est']:.3f} [{arm[a][k]['lo']:.3f},{arm[a][k]['hi']:.3f}]" for k in keys))
    for c, v in cmp.items():
        print(f'{c:28s} ' + ' '.join(f"{k} {v[k]['diff']:+.3f} [{v[k]['lo']:+.3f},{v[k]['hi']:+.3f}] p={v[k]['p']:.3f}" for k in keys))
os.makedirs(opt.out, exist_ok=True)
tag = opt.set + ('' if opt.exclude == 'none' else '_' + opt.exclude) + ('' if opt.resample == 'image' else '_patient')
json.dump(res, open(f'{opt.out}/stats_{tag}.json', 'w'), indent=1, default=float)
