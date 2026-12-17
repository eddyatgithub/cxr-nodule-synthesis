"""Find ChestX-ray14 radiographs of NIH-Det patients among the NODE21 images by image content.

NODE21 gives the original file name only for images with nodules, so the nodule-free images cannot be matched by name. Every
ChestX-ray14 image of the 55 NIH-Det patients is compared with all NODE21 images: SIFT features, ratio test, and a RANSAC similarity
transform that tolerates cropping. Recall is measured on the pairs known from the file names. Pairs with at least 40 inliers are printed.
Usage: python analysis/overlap_check.py <folder with the ChestX-ray14 PNG files>   (needs a GPU and det_data/node21)
Output: results/overlap_matches.csv
"""
import os, cv2, glob, numpy as np, pandas as pd, torch, sys
from concurrent.futures import ThreadPoolExecutor
src = os.path.abspath(sys.argv[1]); os.chdir(os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); cv2.setNumThreads(1)
K = 300
N = pd.read_csv('det_data/node21/images.csv', dtype={'patient': str}); D = pd.read_csv('annotations/nih_det_images.csv', dtype={'patient_id': str}).rename(columns={'patient_id': 'patient'}); D['key'] = D.image.str[:12]
nm = pd.read_csv('data/node21/filenames_orig_and_new.csv'); nm = nm[nm.orig_dataset == 'chestxray14']; truth = dict(zip(nm.original_image_name.astype(str).str[:12], nm.node21_img_id))
seen = {}
for p in sorted(glob.glob(src + '/**/*.png', recursive=True)):
    if os.path.basename(p)[:8] in set(D.patient): seen.setdefault(os.path.basename(p)[:12], p)   # every ChestX-ray14 image of the 55 NIH-Det patients
Q = pd.DataFrame([('nih55', k, p) for k, p in seen.items()], columns=['set', 'key', 'path'])
def feat(p):
    g = cv2.imread(p, 0); d = np.zeros((K, 128), np.float16); x = np.full((K, 2), -1, np.float32)
    if g is None: return d, x
    g = cv2.resize(g, (512, 512), interpolation=cv2.INTER_AREA); g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    kp, ds = cv2.SIFT_create(K, contrastThreshold=0.01).detectAndCompute(g, None)
    if ds is None: return d, x
    n = min(K, len(kp)); ds = np.sqrt(ds[:n] / (ds[:n].sum(1, keepdims=True) + 1e-6)); d[:n] = ds; x[:n] = [k.pt for k in kp[:n]]
    return d, x
def feats(ps):
    with ThreadPoolExecutor(14) as ex: r = list(ex.map(feat, ps))
    return np.stack([a for a, _ in r]), np.stack([b for _, b in r])
dn, xn = feats(N.path); dq, xq = feats(Q.path); print('features done', dn.shape, dq.shape, flush=True)
T = torch.tensor(dn).cuda().half(); rows = []
for qi in range(len(Q)):
    q = torch.tensor(dq[qi]).cuda().half(); cnt = []; keep = []
    for s in range(0, len(T), 500):
        sim = torch.einsum('kd,nld->nkl', q, T[s:s + 500]); v, i = sim.topk(2, 2)
        dist = (2 - 2 * v.float()).clamp(min=0).sqrt(); ok = (dist[..., 0] < 0.8 * dist[..., 1]) & (v[..., 0] > 0.5)
        cnt.append(ok.sum(1)); keep.append((ok.cpu(), i[..., 0].cpu()))
    cnt = torch.cat(cnt); vv, ii = cnt.topk(5); best = (0, -1)
    OK = torch.cat([a for a, _ in keep]); IX = torch.cat([b for _, b in keep])
    for j in ii.tolist():
        o = OK[j].numpy(); a, b = xq[qi][o], xn[j][IX[j].numpy()[o]]; g = (a[:, 0] >= 0) & (b[:, 0] >= 0); a, b = a[g], b[g]
        if len(a) < 6: continue
        M, inl = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=4)
        if M is None: continue
        sc = np.hypot(M[0, 0], M[1, 0]); n = int(inl.sum()) if 0.5 < sc < 2 and abs(M[1, 0]) < 0.1 * sc else 0
        if n > best[0]: best = (n, j)
    rows.append((best[0], N.image[best[1]] if best[1] >= 0 else '', N.split[best[1]] if best[1] >= 0 else '', int(N.n_boxes[best[1]]) if best[1] >= 0 else -1))
    if qi % 500 == 0: print(qi, flush=True)
Q[['inliers', 'n21', 'n21_split', 'n21_boxes']] = rows; Q['truth'] = Q.key.map(truth); Q.to_csv('results/overlap_matches.csv', index=False)
for s, g in Q.groupby('set'):
    k = g[g.truth.notna()]; print(s, len(g), '| known pairs', len(k), 'found', int((k.truth == k.n21).sum()), '| inlier hist (not the true pair):', np.histogram(g[g.truth != g.n21].inliers, bins=[0, 6, 8, 10, 12, 15, 20, 30, 50, 400])[0], '| true pair:', np.histogram(k[k.truth == k.n21].inliers, bins=[0, 6, 8, 10, 12, 15, 20, 30, 50, 400])[0])
print('DONE')

x = Q[Q.inliers >= 40].copy(); x['nihdet_image'] = x.key.isin(D.key); pd.set_option('display.width', 200)
print(x[['key', 'n21', 'n21_split', 'n21_boxes', 'inliers', 'truth', 'nihdet_image']].to_string())
print('highest inliers below 40:', sorted(Q[Q.inliers < 40].inliers)[-5:])
tr = set(x[x.n21_split != 'test'].key.str[:8]); ge = set(k[:8] for k in truth if k[:8] in set(D.patient))
print('patients in detector train/val:', sorted(tr), '| patients in generator training:', sorted(ge))
