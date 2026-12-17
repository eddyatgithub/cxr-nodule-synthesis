"""Agreement between the automatic generation-failure check and human labels (one rater, blinded, random order).

qc_calibration/polygon.csv   150 candidates with polygon masks (setting of the primary analysis)
qc_calibration/rectangle.csv 100 candidates with rectangular masks and a wider ramp (alternative setting)
human_label: ok = acceptable, fail = generation failure, unsure (left out). Prints the agreement of the rule that uses the given rim
threshold, and for each measure the area under the curve and the threshold that keeps the given specificity.
Usage: python analysis/qc_agreement.py [--set polygon|rectangle] [--edge 1.10]
"""
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--set', choices=['polygon', 'rectangle'], default='polygon')
ap.add_argument('--edge', type=float, default=0, help='rim threshold; default 1.10 (polygon) or 1.05 (rectangle)')
ap.add_argument('--spec', type=float, default=0.90)
a = ap.parse_args()

edge = a.edge or {'polygon': 1.10, 'rectangle': 1.05}[a.set]
key = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qc_calibration', a.set + '.csv')).set_index('qid')


def kappa(x, y):
    x, y = np.asarray(x), np.asarray(y); po = (x == y).mean()
    pe = sum((x == c).mean() * (y == c).mean() for c in np.unique(np.concatenate([x, y])))
    return (po - pe) / (1 - pe) if pe < 1 else float('nan')


def auc(score, y):
    s, y = np.asarray(score, float), np.asarray(y, bool)
    if y.all() or (~y).all(): return float('nan')
    r = pd.Series(s).rank().values
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def report(name, rule_fail, human_fail):
    t = pd.crosstab(pd.Series(human_fail, name='human_fail'), pd.Series(rule_fail, name='rule_fail'))
    se = (rule_fail & human_fail).sum() / max(human_fail.sum(), 1); sp = (~rule_fail & ~human_fail).sum() / max((~human_fail).sum(), 1)
    print(f'  {name}: sensitivity {se:.2f}, specificity {sp:.2f}, kappa {kappa(rule_fail, human_fail):.2f}'); print(t.to_string().replace('\n', '\n    '))


use = key.human_label != 'unsure'; k = key[use]; hf = (k.human_label == 'fail').values
print('labels:', key.human_label.value_counts().to_dict(), '| failure rate by zone:', k.assign(h=hf).groupby('zone').h.mean().round(2).to_dict())
rule = (k.qc_edge > edge) | (k.qc_hf > 1.5) | (k.qc_contrast < -1.5) | (k.qc_sat > 0.10) | (k.qc_out > 30)
print(f'\nrule with rim threshold {edge}:'); report('rule', rule.values, hf)
print(f'\nper measure (threshold keeps specificity >= {a.spec}):')
for col, sign in [('qc_hf', 1), ('qc_edge', 1), ('qc_contrast', -1), ('qc_sat', 1), ('qc_out', 1), ('qc_ring', 1)]:
    s = sign * k[col].values; okv = s[~hf]
    thr = np.quantile(okv, a.spec); sens = (s[hf] > thr).mean()
    print(f'  {col:12s} AUC {auc(s, hf):.2f}  threshold {sign * thr:+.3f}  sensitivity {sens:.2f}')
