"""Region-targeted nodule synthesis (Algorithm 2).

For each output image:
  1. take a nodule-free radiograph of the training split (--bases), each used at most once (--unique-bases 1);
  2. segment the lungs and build Regions 1-3 (lung_zones.py) at 1024 x 1024;
  3. draw a zone from --zone-dist and a diameter D from the training nodules of that zone (--sizes);
  4. sample a centre uniformly in the zone eroded by D/4;
  5. crop the 256 x 256 patch, mask it with a random convex polygon (vertices at radii D/4-D/2) or a D x D rectangle (--mask);
  6. standardise the patch to the training statistics of the generator (mean 146.3, s.d. 35.7), inpaint, transform back;
  7. repeat 5-6 --best-of times, keep the candidate with the least visible rim among those that pass the generation-failure check;
     if none passes, sample another centre in the same zone;
  8. blend with an inner ramp of max(3, D / --ramp-div) pixels and write back only the changed pixels, so every pixel outside the
     nodule region stays identical to the source image.
Outputs: <out>/images/*.png, <out>/manifest.csv (base image, zone, centre, box, diameter, check values) and <out>/summary.json.
scripts/02_make_synthetic_sets.sh holds the settings used in the paper.
"""
import argparse, csv, json, os, random, sys
import cv2, numpy as np, pandas as pd, torch
from scipy.spatial import ConvexHull
sys.path.insert(0, os.path.dirname(__file__))
from nets import load_generator, load_unet
from lung_zones import segment, zones

ap = argparse.ArgumentParser()
ap.add_argument('--root', default=os.environ.get('NODULE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap.add_argument('--gen', default='weights/generator.pth'); ap.add_argument('--unet', default='weights/unet-6v.pt')
ap.add_argument('--bases', default='det_data/node21/images.csv', help='images.csv of make_det_data.py: its train-split images with n_boxes == 0 are the base images')
ap.add_argument('--sizes', default='det_data/node21/boxes.csv', help='boxes.csv of make_det_data.py (zone, diameter, split); only split == train is used')
ap.add_argument('--sizes-res', type=float, default=1024, help='resolution of the --sizes boxes')
ap.add_argument('--n', type=int, default=100)
ap.add_argument('--zone-dist', default='empirical', help="'empirical' (zone frequencies of the training nodules), or e.g. '0,0.5,0.5'")
ap.add_argument('--dmin', type=float, default=16); ap.add_argument('--dmax', type=float, default=120)  # pixels at 1024 x 1024
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--unique-bases', type=int, default=0,
                help='1: each base image is used at most once, in a fixed order that depends only on --seed '
                     '(so arms with the same seed use the same base images); a base is skipped after 10 failed tries')
ap.add_argument('--out', required=True)
ap.add_argument('--panels', type=int, default=0, help='save N review panels')
ap.add_argument('--bn', choices=['train', 'eval'], default='eval')
ap.add_argument('--mask', choices=['polygon', 'rect'], default='polygon')
ap.add_argument('--ramp-div', type=float, default=8.0, help='inner blend ramp width = max(3, D / ramp_div); smaller = wider, softer edge')
ap.add_argument('--match', type=int, default=1, help='match patch mean/std to the NODE21 training crops (146.3 / 35.7) before inpainting, invert afterwards')
ap.add_argument('--best-of', type=int, default=1, help='generate K candidate masks at the same centre and keep the one with the least visible rim that passes the check')
ap.add_argument('--qc-hf-max', type=float, default=float('inf'), help='reject if the high-frequency ratio (noise inside the nodule) exceeds this')
ap.add_argument('--qc-edge-max', type=float, default=float('inf'), help='reject if the edge-jump ratio (seam at the pasted boundary) exceeds this')
ap.add_argument('--qc-contrast-min', type=float, default=-float('inf'), help='reject if the nodule core is darker than the surrounding ring by more than this many ring SDs (no visible nodule / dark speck)')
ap.add_argument('--qc-sat-max', type=float, default=1.0, help='reject if more than this fraction of the hole is saturated (<=5 or >=250)')
ap.add_argument('--save-crops', type=int, default=0, help='save a 128-px review crop (original | result | raw generator output) per image')
ap.add_argument('--qc-max', type=float, default=15.0, help='reject if mean |gen - input| outside the mask exceeds this (0-255)')
a = ap.parse_args()
os.makedirs(os.path.join(a.root, a.out, 'images'), exist_ok=True)
rng = random.Random(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
S, P = 1024, 256

# ---------- base images: training split only, no nodule ----------
b = pd.read_csv(os.path.join(a.root, a.bases), dtype={'patient': str})
base = b[(b.split == 'train') & (b.n_boxes == 0)].rename(columns={'image': 'filename'}).reset_index(drop=True)

# ---------- zone distribution and sizes (box table at --sizes-res -> 1024 px) ----------
sz = pd.read_csv(os.path.join(a.root, a.sizes))
sz = sz[(sz.split == 'train') & sz.zone.isin([1, 2, 3])].rename(columns={'zone': 'region'}); sz['D'] = sz.diameter * (S / a.sizes_res)
sizes = {k: np.clip(sz[sz.region == k].D.values, a.dmin, a.dmax) for k in (1, 2, 3)}
if a.zone_dist == 'empirical':
    cnt = sz.region.value_counts(); zp = np.array([cnt.get(k, 0) for k in (1, 2, 3)], float)
else:
    zp = np.array([float(v) for v in a.zone_dist.split(',')])
zp = zp / zp.sum()

gen = load_generator(os.path.join(a.root, a.gen), bn_mode=a.bn); unet = load_unet(os.path.join(a.root, a.unet))
def polygon_mask(D, center, shape, npts=50):
    outer, inner = D / 2, D / 4
    th = np.random.uniform(0, 2 * np.pi, npts); r = np.random.uniform(inner, outer, npts)
    pts = np.stack([center[0] + r * np.cos(th), center[1] + r * np.sin(th)], 1)
    hull = pts[ConvexHull(pts).vertices].astype(np.int32)
    m = np.zeros(shape, np.uint8); cv2.fillPoly(m, [hull], 1)
    return m

def blend_alpha(m, D):
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)   # ramp inside the hole: 0 at the hole edge -> 1 at max(3, D/ramp_div)
    return cv2.GaussianBlur(np.clip(dist / max(3.0, D / a.ramp_div), 0, 1).astype(np.float32), (0, 0), 1)

lap = lambda v: cv2.Laplacian(v.astype(np.float32), cv2.CV_32F, ksize=3)
sob = lambda v: np.hypot(cv2.Sobel(v.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(v.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3))

def candidate(patch, D):
    """One inpainting attempt: mask -> generator -> blend -> values of the generation-failure check."""
    m = polygon_mask(D, (P // 2, P // 2), (P, P))   # always drawn so the random stream is identical across variants
    if a.mask == 'rect':
        h2 = int(round(D / 2)); m = np.zeros((P, P), np.uint8); m[P // 2 - h2:P // 2 + h2, P // 2 - h2:P // 2 + h2] = 1
    pf = patch.astype(np.float32)
    mu, sd = pf[m == 0].mean(), max(pf[m == 0].std(), 1.0)
    fwd = (lambda v: np.clip((v - mu) / sd * 35.7 + 146.3, 0, 255)) if a.match else (lambda v: v)
    inv = (lambda v: (v - 146.3) / 35.7 * sd + mu) if a.match else (lambda v: v)
    masked = fwd(pf); masked[m > 0] = 0
    xin = masked.astype(np.float32) / 127.5 - 1
    with torch.no_grad():
        y = gen(torch.from_numpy(xin)[None, None].cuda())[0, 0].float().cpu().numpy()
    genp = np.clip(inv((y + 1) * 127.5), 0, 255)
    alpha = blend_alpha(m, D); out_patch = alpha * genp + (1 - alpha) * pf
    # ---- values of the generation-failure check (thresholds calibrated against human labels, analysis/qc_agreement.py) ----
    ring = (cv2.dilate(m, np.ones((41, 41), np.uint8)) > 0) & (cv2.dilate(m, np.ones((9, 9), np.uint8)) == 0)
    core = alpha > 0.9; band = cv2.dilate(((alpha > 0.02) & (alpha < 0.98)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    bg_hf = max(float(lap(pf)[ring].std()), 1.0); rsd = max(float(pf[ring].std()), 1.0)
    return dict(m=m, masked=masked, genp=genp, alpha=alpha, out_patch=out_patch,
                qc_out=float(np.abs(genp - pf)[m == 0].mean()),   # reconstruction error outside the hole
                qc_ring=float(np.abs(genp - pf)[ring].mean()),    # error in the band just around the hole
                qc_gain=float((genp - pf)[m > 0].mean()),         # brightness added inside the hole
                qc_hf=float(lap(genp)[core].std()) / bg_hf if core.any() else 0.0,      # noise inside the nodule
                qc_edge=float(sob(out_patch)[band].mean()) / max(float(sob(pf)[band].mean()), 1.0) if band.any() else 0.0,  # visible rim/seam
                qc_sat=float(((genp >= 250) | (genp <= 5))[m > 0].mean()),
                qc_contrast=(float(out_patch[core].mean()) - float(pf[ring].mean())) / rsd if core.any() else 0.0)

def passes(c):
    return (c['qc_out'] <= a.qc_max and c['qc_hf'] <= a.qc_hf_max and c['qc_edge'] <= a.qc_edge_max
            and c['qc_contrast'] >= a.qc_contrast_min and c['qc_sat'] <= a.qc_sat_max)

manifest, made, tries = [], 0, 0
zcache = {}
order = random.Random(a.seed + 7919).sample(range(len(base)), len(base)); cur, fails, skipped = 0, 0, 0
ztries, zmade = {1: 0, 2: 0, 3: 0}, {1: 0, 2: 0, 3: 0}
zone_cur = None   # with --unique-bases the zone is drawn once per base and kept on retries, so QC rejections do not bias the zone mix
while made < a.n and tries < a.n * 20:
    tries += 1
    if a.unique_bases:
        if fails >= 10: cur += 1; fails = 0; skipped += 1   # keep zone_cur: the zone carries over to the next base
        if cur >= len(base): print('ran out of base images'); break
        row = base.iloc[order[cur]]; fails += 1
    else:
        row = base.iloc[rng.randrange(len(base))]
    src = cv2.imread(os.path.join(a.root, row.path), cv2.IMREAD_GRAYSCALE)   # native resolution N x N
    N = src.shape[0]
    img = src if N == S else cv2.resize(src, (S, S), interpolation=cv2.INTER_CUBIC)
    if row.filename not in zcache:
        zcache[row.filename] = zones(segment(unet, img, S))
    zd = zcache[row.filename]
    if zd is None: continue
    if a.unique_bases and zone_cur is not None:
        z = zone_cur
    else:
        z = int(np.random.choice([1, 2, 3], p=zp)); zone_cur = z
    ztries[z] += 1
    D = float(rng.choice(list(sizes[z])))
    zm = zd[f'z{z}']
    er = cv2.erode(zm, np.ones((3, 3), np.uint8), iterations=max(1, int(D / 4)))
    ys, xs = np.nonzero(er if er.any() else zm)
    if len(xs) == 0: continue
    k = rng.randrange(len(xs)); cx, cy = int(xs[k]), int(ys[k])
    # 256 patch around the centre (reflect padding handles borders)
    pad = cv2.copyMakeBorder(img, P, P, P, P, cv2.BORDER_REFLECT)
    x0, y0 = cx - P // 2 + P, cy - P // 2 + P
    patch = pad[y0:y0 + P, x0:x0 + P].copy()
    cands = [candidate(patch, D) for _ in range(max(1, a.best_of))]
    ok = [c for c in cands if passes(c)]
    if not ok: continue
    best = min(ok, key=lambda c: c['qc_edge'])
    m, masked, genp, alpha, out_patch = best['m'], best['masked'], best['genp'], best['alpha'], best['out_patch']
    qc_out, qc_ring, qc_gain = best['qc_out'], best['qc_ring'], best['qc_gain']
    qc_hf, qc_edge, qc_sat, qc_contrast = best['qc_hf'], best['qc_edge'], best['qc_sat'], best['qc_contrast']
    # write back into the 1024 canvas, then transfer ONLY the affected region to the native original
    delta = np.zeros((S + 2 * P, S + 2 * P), np.float32); amap = np.zeros_like(delta)
    delta[y0:y0 + P, x0:x0 + P] = out_patch - patch; amap[y0:y0 + P, x0:x0 + P] = alpha
    delta, amap = delta[P:P + S, P:P + S], amap[P:P + S, P:P + S]
    dN = delta if N == S else cv2.resize(delta, (N, N), interpolation=cv2.INTER_AREA)
    aN = (amap if N == S else cv2.resize(amap, (N, N), interpolation=cv2.INTER_AREA)) > 1e-3
    res = src.astype(np.float32); res[aN] = np.clip(res[aN] + dN[aN], 0, 255)
    res = np.round(res).astype(np.uint8)
    # bbox of the polygon in native px
    ys_, xs_ = np.nonzero(m); f = N / S
    bx1, by1 = (xs_.min() - P // 2 + cx) * f, (ys_.min() - P // 2 + cy) * f
    bx2, by2 = (xs_.max() - P // 2 + cx) * f, (ys_.max() - P // 2 + cy) * f
    name = f'syn_{a.seed}_{made:05d}.png'
    cv2.imwrite(os.path.join(a.root, a.out, 'images', name), res)
    manifest.append(dict(path=os.path.join(a.out, 'images', name), base=row.filename, patient=row.patient, W=N, H=N, zone=z,
                         cx=round(cx * f, 1), cy=round(cy * f, 1), x1=round(bx1, 1), y1=round(by1, 1),
                         x2=round(bx2, 1), y2=round(by2, 1), diameter=round(D * f, 1), label=1, qc_out=round(qc_out, 2), qc_ring=round(qc_ring, 2), qc_gain=round(qc_gain, 2), qc_hf=round(qc_hf, 3), qc_edge=round(qc_edge, 3), qc_sat=round(qc_sat, 4), qc_contrast=round(qc_contrast, 3),
                         changed_pixels=int(aN.sum())))
    if a.save_crops:
        os.makedirs(os.path.join(a.root, a.out, 'crops'), exist_ok=True)
        c0, c1 = P // 2 - 64, P // 2 + 64
        cv2.imwrite(os.path.join(a.root, a.out, 'crops', name), np.hstack([patch[c0:c1, c0:c1], np.clip(out_patch, 0, 255).astype(np.uint8)[c0:c1, c0:c1], genp.astype(np.uint8)[c0:c1, c0:c1]]))
    if made < a.panels:
        os.makedirs(os.path.join(a.root, a.out, 'panels'), exist_ok=True)
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for k2, col in ((1, (0, 200, 0)), (2, (0, 0, 255)), (3, (255, 0, 0))):
            cs, _ = cv2.findContours(zd[f'z{k2}'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cs, -1, col, 3)
        cv2.circle(vis, (cx, cy), int(D / 2) + 12, (0, 255, 255), 3)
        vis = cv2.resize(vis, (512, 512))
        strip = np.concatenate([patch, masked, genp.astype(np.uint8), out_patch.astype(np.uint8)], 1)
        strip = cv2.cvtColor(cv2.resize(strip, (1024, 256)), cv2.COLOR_GRAY2BGR)
        crop = cv2.cvtColor(res, cv2.COLOR_GRAY2BGR)
        panel = np.zeros((768, 1536, 3), np.uint8); panel[:512, :512] = vis
        panel[:512, 512:1024] = cv2.resize(crop, (512, 512)); panel[512:, :1024] = strip
        cv2.putText(panel, f'zone {z}  D={D * f:.0f}px@{N}  qc={qc_out:.1f} gain={qc_gain:.1f}', (1040, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(a.root, a.out, 'panels', name.replace('.png', '_panel.jpg')), panel)
    made += 1
    zmade[z] += 1
    if a.unique_bases: cur += 1; fails = 0; zone_cur = None

pd.DataFrame(manifest).to_csv(os.path.join(a.root, a.out, 'manifest.csv'), index=False)
seg_fail = sum(v is None for v in zcache.values())
json.dump(dict(args=vars(a), made=made, tries=tries, bases_skipped=skipped, zone_tries=ztries, zone_made=zmade,
               zone_accept={k: round(zmade[k] / max(ztries[k], 1), 3) for k in ztries}, zone_prob=zp.tolist(), seg_failures=seg_fail,
               bases_segmented=len(zcache)), open(os.path.join(a.root, a.out, 'summary.json'), 'w'), indent=1)
print(f'made {made} images in {tries} tries; zone probs {np.round(zp, 3)}; segmentation failures {seg_fail}/{len(zcache)}')
