"""Figures 4 (zone-wise sensitivity at 1 FP/image, 95% CI) and 5 (FROC, mean of 3 seeds). Run paired_boot.py first. Output: results/fig4.png, results/fig5.png."""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

root = os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(root)
S = {}
for s in ('node21', 'nihdet'): S.update(json.load(open(f'results/stats_{s}.json')))
ARMS = ['B0_baseline', 'A_targeted', 'A_random', 'A_copypaste', 'A_poisson']
LAB = {'B0_baseline': 'Baseline', 'A_targeted': 'Zone-balanced synthesis', 'A_random': 'Random-placement synthesis',
       'A_copypaste': 'Copy-paste', 'A_poisson': 'Poisson blending'}
COL = {'B0_baseline': '#8a8a85', 'A_targeted': '#2a78d6', 'A_random': '#eb6834', 'A_copypaste': '#1baf7a', 'A_poisson': '#eda100'}
TITLE = {'node21': 'NODE21 test', 'nihdet': 'NIH-Det'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555', 'axes.labelcolor': '#222', 'xtick.color': '#444', 'ytick.color': '#444'})

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=False)
for k, (ax, sn) in enumerate(zip(axs, ['node21', 'nihdet'])):
    A = S[sn]['arms']; nz = S[sn]['n_lesions_zone']; w = 0.16
    for i, a in enumerate(ARMS):
        x = np.arange(3) + (i - 2) * (w + 0.01)
        est = [A[a][f'z{z}@1']['est'] for z in (1, 2, 3)]
        lo = [A[a][f'z{z}@1']['lo'] for z in (1, 2, 3)]; hi = [A[a][f'z{z}@1']['hi'] for z in (1, 2, 3)]
        ax.bar(x, est, w, color=COL[a], label=LAB[a], zorder=2)
        ax.errorbar(x, est, yerr=[np.subtract(est, lo), np.subtract(hi, est)], fmt='none', ecolor='#333', elinewidth=0.7,
                    capsize=1.5, zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'Region {z}\n(n = {nz[str(z)]})' for z in (1, 2, 3)])
    ax.set_ylim(0, 1); ax.yaxis.grid(True, color='#e5e5e2', lw=0.6, zorder=0)
    ax.set_title(f'{"ab"[k]}  {TITLE[sn]}', loc='left', fontsize=10, fontweight='bold')
    if k == 0: ax.set_ylabel('Sensitivity at 1 FP/image')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=7.5, handlelength=1.2, columnspacing=1.0)
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig('results/fig4.png', dpi=300); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for k, (ax, sn) in enumerate(zip(axs, ['node21', 'nihdet'])):
    for a in ARMS:
        F = pd.concat([pd.read_csv(f'det_runs/{a}_s{s}/eval_{sn}/froc.csv') for s in range(3)])
        m = F.groupby('fp_per_image').sensitivity.mean()
        ax.plot(m.index, m.values, '-o', color=COL[a], lw=2 if a in ('A_targeted', 'A_random') else 1.3, ms=3.5,
                label=f'{LAB[a]} (CPM {S[sn]["arms"][a]["cpm"]["est"]:.3f})')
    ax.set_xscale('log', base=2); ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(['1/8', '1/4', '1/2', '1', '2', '4', '8'])
    ax.set_xlabel('False positives per image'); ax.set_ylim(0, 1); ax.grid(True, color='#e5e5e2', lw=0.6)
    if k == 0: ax.set_ylabel('Lesion sensitivity')
    ax.set_title(f'{"ab"[k]}  {TITLE[sn]}', loc='left', fontsize=10, fontweight='bold')
    ax.legend(frameon=False, fontsize=6.5, loc='lower right' if sn == 'node21' else 'upper left')
fig.tight_layout(); fig.savefig('results/fig5.png', dpi=300); plt.close(fig)
print('ok')
