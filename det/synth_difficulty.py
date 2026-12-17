"""How hard are the synthetic nodules for a detector that never saw them?

Runs each baseline detector (B0_baseline_s*, trained on real images only) on the synthetic training images of
the targeted / copypaste / poisson arms (same base images, 1:1:1 zones) and records, for every pasted nodule,
the best score of a prediction with IoU >= 0.2. Detection rate = score above the baseline's own 1-FP/image
threshold on the NODE21 test set; the same threshold applied to real NODE21 / NIH-Det test lesions gives the
comparison. Output: results/synth_difficulty.csv (per nodule and baseline seed), results/synth_difficulty_summary.csv
(per arm and zone, pooled over the 3 baseline seeds; the table of the paper) and a printed zone table.
"""
import os, numpy as np, pandas as pd
from ultralytics import YOLO

root = os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(root)
ARMS = ['targeted', 'copypaste', 'poisson']


def iou(b, B):
    ix = np.clip(np.minimum(b[2], B[:, 2]) - np.maximum(b[0], B[:, 0]), 0, None)
    iy = np.clip(np.minimum(b[3], B[:, 3]) - np.maximum(b[1], B[:, 1]), 0, None)
    i = ix * iy
    return i / ((b[2] - b[0]) * (b[3] - b[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - i)


rows, real = [], []
for s in range(3):
    run = f'det_runs/B0_baseline_s{s}'
    fr = pd.read_csv(f'{run}/eval_node21/froc.csv')
    thr = float(fr.loc[fr.fp_per_image == 1, 'threshold'].iloc[0])
    for ds in ['node21', 'nihdet']:
        les = pd.read_csv(f'{run}/eval_{ds}/lesions.csv')
        for z, g in les.groupby('zone'):
            real.append((s, ds, int(z), len(g), float((g.score > thr).mean()), float(g.score.clip(lower=0).median()),
                         float(g.diameter.median())))
    model = YOLO(f'{run}/weights/best.pt')
    for arm in ARMS:
        man = pd.read_csv(f'det_synth/{arm}/manifest.csv')
        paths = man.path.tolist()
        best = {}
        for k in range(0, len(paths), 16):
            for res in model.predict(paths[k:k + 16], imgsz=1024, conf=0.001, iou=0.6, max_det=100, verbose=False,
                                     stream=True):
                best[res.path] = (res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())
        for r in man.itertuples():
            B, S = best.get(os.path.join(root, r.path), best.get(r.path, (np.zeros((0, 4)), np.zeros(0))))
            sc = 0.0
            if len(B):
                ov = iou(np.array([r.x1, r.y1, r.x2, r.y2]), B)
                m = ov >= 0.2
                sc = float(S[m].max()) if m.any() else 0.0
            rows.append((s, arm, r.path, int(r.zone), r.diameter, sc, sc > thr))
    print('done seed', s, 'thr@1FP', round(thr, 3), flush=True)

df = pd.DataFrame(rows, columns=['seed', 'arm', 'path', 'zone', 'diameter', 'score', 'detected'])
df.to_csv('results/synth_difficulty.csv', index=False)
df.groupby(['arm', 'zone']).agg(n=('detected', 'size'), detected=('detected', 'mean'), median_score=('score', 'median')).reset_index().to_csv(
    'results/synth_difficulty_summary.csv', index=False)
rl = pd.DataFrame(real, columns=['seed', 'set', 'zone', 'n', 'sens', 'med_score', 'med_diam'])
rl.to_csv('results/synth_difficulty_real.csv', index=False)

print('\n# synthetic nodules: detection rate at baseline 1FP threshold (mean over 3 baseline seeds) | median score | median diam')
t = df.groupby(['arm', 'zone']).agg(n=('score', 'size'), det=('detected', 'mean'), med=('score', 'median'),
                                    diam=('diameter', 'median'))
t['n'] //= 3
print(t.round(3).to_string())
print('\n# real test lesions, same threshold')
print(rl.groupby(['set', 'zone']).agg(n=('n', 'first'), sens=('sens', 'mean'), med=('med_score', 'mean'),
                                       diam=('med_diam', 'first')).round(3).to_string())
