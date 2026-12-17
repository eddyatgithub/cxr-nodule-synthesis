"""Detector training (Ultralytics YOLOv8, one class 'nodule').

Train set = NODE21 train split (det_data/node21) + optional synthetic images (one or more synthesize.py output dirs,
each with manifest.csv; YOLO labels are written next to the images from the manifest bboxes).
Validation = NODE21 val split (model selection by val mAP50-95, the Ultralytics default 'fitness').
Fixed settings for every arm: yolov8m COCO-pretrained, imgsz 1024, 100 epochs (patience 30), batch 16, SGD defaults,
fliplr 0 (keeps left/right anatomy, so zones keep their meaning), other augmentations at Ultralytics defaults.
"""
import argparse, os, glob
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap.add_argument('--data', default='det_data/node21')
ap.add_argument('--extra', nargs='*', default=[], help='synthesize.py output dirs (relative to root)')
ap.add_argument('--extra-n', type=int, default=0, help='use only the first N synthetic images of each extra dir (0 = all)')
ap.add_argument('--model', default='yolov8m.pt')
ap.add_argument('--epochs', type=int, default=100); ap.add_argument('--patience', type=int, default=30)
ap.add_argument('--batch', type=int, default=16); ap.add_argument('--imgsz', type=int, default=1024)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--name', required=True)
ap.add_argument('--fraction', type=float, default=1.0, help='debug: fraction of the train set')
a = ap.parse_args()
R = lambda p: p if os.path.isabs(p) else os.path.join(a.root, p)
data = R(a.data); run_dir = R('det_runs'); os.makedirs(run_dir, exist_ok=True)

train = sorted(glob.glob(f'{data}/images/train/*.png'))
n_syn = 0
for d in a.extra:
    m = pd.read_csv(os.path.join(R(d), 'manifest.csv'))
    if a.extra_n: m = m.head(a.extra_n)
    os.makedirs(os.path.join(R(d), 'labels'), exist_ok=True)
    for (path, base_w, base_h), g in m.groupby(['path', 'W', 'H']):
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(R(d), 'labels', stem + '.txt'), 'w') as fh:
            for r in g.itertuples():
                fh.write(f'0 {(r.x1 + r.x2) / 2 / base_w:.6f} {(r.y1 + r.y2) / 2 / base_h:.6f} '
                         f'{(r.x2 - r.x1) / base_w:.6f} {(r.y2 - r.y1) / base_h:.6f}\n')
        train.append(R(path)); n_syn += 1

lst = os.path.join(run_dir, f'{a.name}_train.txt'); open(lst, 'w').write('\n'.join(train) + '\n')
yaml = os.path.join(run_dir, f'{a.name}_data.yaml')
open(yaml, 'w').write(f'path: {data}\ntrain: {lst}\nval: images/val\ntest: images/test\nnames:\n  0: nodule\n')
print(f'train images: {len(train)} ({n_syn} synthetic)')

from ultralytics import YOLO
YOLO(a.model).train(data=yaml, epochs=a.epochs, patience=a.patience, batch=a.batch, imgsz=a.imgsz, seed=a.seed,
                    deterministic=True, fliplr=0.0, project=run_dir, name=a.name, exist_ok=True, workers=8,
                    fraction=a.fraction, plots=True, verbose=False)
