"""Write the published detector outputs to det_runs/<arm>_s<seed>/eval_<set>/preds.csv, so that the statistics can be recomputed without
training (python det/paired_boot.py --set nihdet). For NIH-Det the reference tables are written from annotations/ too, so no image is
needed. For NODE21 the reference boxes must come from the dataset itself (prepare/prepare_node21.py and det/make_det_data.py).
Where the reference boxes are available, lesions.csv and froc.csv are written as well, as by eval_det.py.
The predictions are stored with the precision written by eval_det.py, so the statistics are reproduced exactly."""
import argparse, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det_metrics import match, froc

ap = argparse.ArgumentParser()
ap.add_argument('--box-frame', choices=['original', 'standardised'], default='original', help='see det/make_test_set.py')
a = ap.parse_args()
os.chdir(os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for s in ('node21', 'nihdet'):
    for run, d in pd.read_csv(f'predictions/{s}.csv.gz').groupby('run'):
        os.makedirs(f'det_runs/{run}/eval_{s}', exist_ok=True)
        d.drop(columns='run').to_csv(f'det_runs/{run}/eval_{s}/preds.csv', index=False)
if not os.path.isdir('det_data/nihdet/images'):
    os.makedirs('det_data/nihdet', exist_ok=True)
    A = pd.read_csv('annotations/nih_det_images.csv', dtype={'patient_id': str}); B = pd.read_csv('annotations/nih_det_boxes.csv')
    pd.DataFrame(dict(image=A.image.str[:-4], patient=A.patient_id, W=1024, H=1024, n_boxes=A.n_nodules, split='test')).to_csv('det_data/nihdet/images.csv', index=False)
    if a.box_frame == 'standardised':
        m = B[['image']].merge(A, on='image')
        for c in 'xy':
            for k in '12': B[c + k] = (B[c + k] - 1024 * m[f'std_t{c}']) / m[f'std_s{c}']
    B['image'] = B.image.str[:-4]; B['w'] = B.x2 - B.x1; B['h'] = B.y2 - B.y1; B['diameter'] = (B.w + B.h) / 2; B['split'] = 'test'
    B[['image', 'zone', 'x1', 'y1', 'x2', 'y2', 'w', 'h', 'diameter', 'split']].to_csv('det_data/nihdet/boxes.csv', index=False)
for s in ('node21', 'nihdet'):
    d = f'det_data/{s}'
    if not (os.path.exists(f'{d}/images.csv') and os.path.exists(f'{d}/boxes.csv')):
        print(f'{s}: no reference boxes in {d}, froc.csv not written'); continue
    imgs = pd.read_csv(f'{d}/images.csv'); n = int((imgs.split == 'test').sum())
    gts = pd.read_csv(f'{d}/boxes.csv'); gts = gts[gts.split == 'test'].reset_index(drop=True)
    for run in sorted(os.listdir('det_runs')):
        f = f'det_runs/{run}/eval_{s}/preds.csv'
        if not os.path.exists(f): continue
        les, fp = match(pd.read_csv(f), gts); les.to_csv(f'det_runs/{run}/eval_{s}/lesions.csv', index=False)
        pd.DataFrame([dict(fp_per_image=k, threshold=t, sensitivity=se) for k, (t, se) in froc(les, fp, n).items()]).to_csv(
            f'det_runs/{run}/eval_{s}/froc.csv', index=False)
    print(f'{s}: lesions.csv and froc.csv written ({n} test images, {len(gts)} lesions)')
print('done')
