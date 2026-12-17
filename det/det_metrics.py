"""Lesion matching and FROC, shared by eval_det.py (after prediction) and unpack_predictions.py (from the published predictions)."""
import numpy as np

FPS = [0.125, 0.25, 0.5, 1, 2, 4, 8]


def iou(b, B):
    ix = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i)


def match(preds, gts, iou_thr=0.2):
    """-> lesions (gt rows + hit score, -inf if missed), fp scores array.
    Per image, predictions in descending score: a prediction hits the first still-unmatched GT box with IoU >= iou_thr;
    otherwise it is a false positive (duplicates on a matched lesion count as FP)."""
    hit = {}; fp = []
    gp = {k: g for k, g in gts.groupby('image')}
    for img, p in preds.sort_values('score', ascending=False).groupby('image', sort=False):
        g = gp.get(img); used = set()
        G = g[['x1', 'y1', 'x2', 'y2']].values if g is not None else np.zeros((0, 4))
        for r in p.sort_values('score', ascending=False).itertuples():
            if len(G):
                ov = iou(np.array([r.x1, r.y1, r.x2, r.y2]), G)
                ov[[i for i in range(len(G)) if i in used]] = -1
                j = int(np.argmax(ov))
                if ov[j] >= iou_thr:
                    used.add(j); hit[g.index[j]] = r.score; continue
            fp.append(r.score)
    les = gts.copy(); les['score'] = [hit.get(i, -np.inf) for i in gts.index]
    return les, np.array(fp)


def froc(les, fp, n_img):
    """-> {FP per image: (score threshold, lesion sensitivity)}; predictions scoring > threshold are kept."""
    fp = np.sort(fp)[::-1]; out = {}
    for f in FPS:
        k = int(np.floor(f * n_img))                       # allowed number of FPs
        thr = fp[k] if k < len(fp) else -np.inf
        out[f] = (thr, float((les.score > thr).mean()) if len(les) else np.nan)
    return out
