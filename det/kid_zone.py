"""Kernel inception distance (KID) between synthetic and real nodule patches, per zone.

Real: all NODE21 nodules (the generator's training domain), zone from det_data/node21/boxes.csv.
Synthetic: nodules of det_synth/<set> (manifest zone/box). Patch = square of side max(64, 2 D) centred on the box,
resized to 299, ImageNet Inception-v3 pool features (2048-d). KID = unbiased MMD^2 with the cubic polynomial kernel,
mean +- s.d. over 100 random subsets of size min(100, n_a, n_b). Reference rows: real Region 1 vs real Region 2/3
(how different the zones are), and two random halves of real Region 1 (sampling floor).
Output: results/kid_zone.csv
"""
import os, sys, cv2, numpy as np, pandas as pd, torch, torchvision
root = os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(root)
SETS = [s for s in sys.argv[1:]] or ['targeted', 'targeted_rect']
dev = 'cuda'
net = torchvision.models.inception_v3(weights='IMAGENET1K_V1', aux_logits=True).eval().to(dev); net.fc = torch.nn.Identity()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


def crops(rows):
    out = []
    for path, x1, y1, x2, y2 in rows:
        im = cv2.imread(path, cv2.IMREAD_GRAYSCALE); H, W = im.shape
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2; s = max(64, (x2 - x1) + (y2 - y1))
        a, b = int(round(cx - s / 2)), int(round(cy - s / 2)); s = int(round(s))
        pad = cv2.copyMakeBorder(im, s, s, s, s, cv2.BORDER_REFLECT)
        p = pad[b + s:b + 2 * s, a + s:a + 2 * s]
        out.append(cv2.resize(p, (299, 299), interpolation=cv2.INTER_AREA))
    return np.stack(out)


@torch.no_grad()
def feats(P):
    F = []
    for k in range(0, len(P), 64):
        x = torch.from_numpy(P[k:k + 64]).float().div(255).to(dev)[:, None].repeat(1, 3, 1, 1)
        F.append(net((x - MEAN) / STD).cpu().numpy())
    return np.concatenate(F)


def kid(A, B, n_sub=100, rng=np.random.default_rng(0)):
    m = min(100, len(A), len(B)); d = A.shape[1]; v = []
    for _ in range(n_sub):
        a = A[rng.choice(len(A), m, replace=False)]; b = B[rng.choice(len(B), m, replace=False)]
        kaa = (a @ a.T / d + 1) ** 3; kbb = (b @ b.T / d + 1) ** 3; kab = (a @ b.T / d + 1) ** 3
        v.append((kaa.sum() - np.trace(kaa)) / (m * (m - 1)) + (kbb.sum() - np.trace(kbb)) / (m * (m - 1)) - 2 * kab.mean())
    return float(np.mean(v)), float(np.std(v)), m


bx = pd.read_csv('det_data/node21/boxes.csv'); im = pd.read_csv('det_data/node21/images.csv').set_index('image')
real = {}
for z in (1, 2, 3):
    g = bx[bx.zone == z]
    real[z] = feats(crops([(im.loc[r.image, 'path'], r.x1, r.y1, r.x2, r.y2) for r in g.itertuples()]))
rows = []
for z in (2, 3):
    k, s, m = kid(real[1], real[z]); rows.append(dict(a='real R1', b=f'real R{z}', zone=z, kid=k, sd=s, m=m))
h = np.random.default_rng(1).permutation(len(real[1])); half = len(h) // 2
k, s, m = kid(real[1][h[:half]], real[1][h[half:]]); rows.append(dict(a='real R1 half', b='real R1 half', zone=1, kid=k, sd=s, m=m))
for st in SETS:
    man = pd.read_csv(f'det_synth/{st}/manifest.csv')
    for z in (1, 2, 3):
        g = man[man.zone == z]
        F = feats(crops([(r.path, r.x1, r.y1, r.x2, r.y2) for r in g.itertuples()]))
        k, s, m = kid(F, real[z]); rows.append(dict(a=f'synthetic {st}', b=f'real R{z}', zone=z, kid=k, sd=s, m=m, n_synth=len(g), n_real=len(real[z])))
    print(st, 'done', flush=True)
df = pd.DataFrame(rows); df.to_csv('results/kid_zone.csv', index=False)
print(df.assign(kid=df.kid * 1000, sd=df.sd * 1000).round(2).to_string(index=False))
print('(KID x 1000)')
