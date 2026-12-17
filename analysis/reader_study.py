"""Statistics of the visual Turing test from the numbers of correct answers per reader and image type (Table 2).

Reader-level accuracy with Wilson CIs and exact binomial tests; mean accuracy with readers as the unit of analysis (one-sample t-test
against 50%); logistic mixed model for correct answers (reader group, image type, interaction; random intercept and random effect of image
type per reader), fitted by maximum likelihood on a fine grid. The paper reports the lme4 fit of the same model.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import binomtest, chi2, norm, ttest_1samp

tp = np.array([58, 78, 25, 28, 100, 33]); tn = np.array([61, 55, 89, 62, 36, 44])      # correct synthetic (of 122) and correct real (of 111); R1-R3 attending, R4-R6 residents
n = np.tile([122, 111], (6, 1)); ok = tp + tn; acc = ok / 233 * 100
for i, k in enumerate(ok):
    r = binomtest(int(k), 233); c = r.proportion_ci(method='wilson')
    print(f'R{i + 1}: sensitivity {tp[i] / 1.22:.1f}%, specificity {tn[i] / 1.11:.1f}%, accuracy {acc[i]:.1f}% (95% CI {c.low * 100:.1f}-{c.high * 100:.1f}), P = {r.pvalue:.4f}')
for name, ix in dict(all=range(6), attending=[0, 1, 2], residents=[3, 4, 5]).items():
    t = ttest_1samp(acc[list(ix)], 50); c = t.confidence_interval()
    print(f'{name}: mean accuracy {acc[list(ix)].mean():.1f}% (95% CI {c.low:.1f} to {c.high:.1f}), P = {t.pvalue:.3f}')

g = np.array([0, 0, 0, 1, 1, 1]); y = np.c_[tp, tn]
X = np.array([[[1, t, gi, t * gi] for t in (1, 0)] for gi in g], float)      # image type 1 = synthetic, group 1 = resident
xs = np.linspace(-6, 6, 241); lw = norm.logpdf(xs) + np.log(xs[1] - xs[0])


def nll(theta, X):
    p = X.shape[2]; b, s = theta[:p], np.exp(theta[p:]); L = 0
    u = s[0] * xs[:, None, None] + s[1] * xs[None, :, None] * np.array([.5, -.5]); w = lw[:, None] + lw[None, :]
    for i in range(6):
        e = X[i] @ b + u
        L += logsumexp((y[i] * e - n[i] * np.logaddexp(0, e)).sum(-1) + w)
    return -L


def fit(X): return min((minimize(nll, np.r_[np.zeros(X.shape[2]), [s, s]], args=(X,), method='BFGS') for s in (-1., 0.)), key=lambda r: r.fun)


full, reduced = fit(X), fit(X[:, :, :3]); m = len(full.x); h = 1e-3; I = np.eye(m) * h; H = np.zeros((m, m)); f = lambda v: nll(v, X)
for i in range(m):
    for j in range(m): H[i, j] = (f(full.x + I[i] + I[j]) - f(full.x + I[i] - I[j]) - f(full.x - I[i] + I[j]) + f(full.x - I[i] - I[j])) / (4 * h * h)
b, se = full.x[3], np.sqrt(np.linalg.pinv(H)[3, 3])
print(f'group x image type interaction: OR {np.exp(b):.2f} (95% CI {np.exp(b - 1.96 * se):.2f}-{np.exp(b + 1.96 * se):.2f}), '
      f'Wald P {2 * norm.sf(abs(b / se)):.3f}, likelihood-ratio P {chi2.sf(max(0, 2 * (reduced.fun - full.fun)), 1):.3f}')
