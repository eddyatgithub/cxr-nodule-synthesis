"""Lung segmentation and partition into three zones (Algorithm 1).

  * U-Net (unet-6v.pt) on the image resized to 1024x1024, input = to_tensor(img) - 0.5.
  * The two largest contours are the two lung fields (image-left / image-right).
  * Landmarks (x, y image coordinates):
      P1/P2/P3 on the image-left lung = points nearest to the bottom-left / bottom-right / top-right corners
      Q1/Q3 on the image-right lung = points nearest to the bottom-right / top-left corners;
      Q2 = point of the image-right lung nearest to the bottom-left corner AMONG POINTS AT OR BELOW THE LEVEL OF P2
      (without this constraint Q2 can sit above P2)
  * Region 2 (mediastinum-overlapped) = polygon [left-lung contour P3->P2] + [right-lung contour Q2->Q3]
  * Region 3 (diaphragm-overlapped)   = polygon [left-lung contour P2->P1] + [right-lung contour Q1->Q2]
  * Region 1 (unobscured lung)        = the segmented lung fields themselves.
Note: Regions 2 and 3 lie OUTSIDE the segmented lung masks (the U-Net only segments the visible lung),
so the three zones are disjoint. Here they are made strictly disjoint by subtracting the lung mask.
"""
import cv2, numpy as np, torch


def segment(unet, img_u8, size=1024, device='cuda'):
    """img_u8: HxW uint8 -> binary lung mask at size x size (uint8 0/1)."""
    x = cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 - 0.5
    with torch.no_grad():
        out = unet(torch.from_numpy(x)[None, None].to(device))
    return out.argmax(1)[0].byte().cpu().numpy()


def _nearest(contour, pt):
    d = ((contour[:, 0, :] - np.asarray(pt)) ** 2).sum(1)
    return contour[np.argmin(d)][0]


def _arcs(contour, a, b):
    """The two arcs of a closed contour from point a to point b (each ordered a -> b)."""
    c = contour[:, 0, :]
    i = int(np.argmin(((c - a) ** 2).sum(1))); j = int(np.argmin(((c - b) ** 2).sum(1)))
    n = len(c)
    fwd = np.array([c[(i + k) % n] for k in range(((j - i) % n) + 1)])
    bwd = np.array([c[(i - k) % n] for k in range(((i - j) % n) + 1)])
    return fwd, bwd


def _pick(contour, a, b, key):
    """Arc from a to b chosen explicitly."""
    return max(_arcs(contour, a, b), key=key)


def zones(mask):
    """mask: size x size uint8 lung mask -> dict with zone masks (uint8) and landmarks, or None on failure."""
    h, w = mask.shape
    cs, _ = cv2.findContours((mask > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cs) < 2:
        return None
    cs = sorted(cs, key=cv2.contourArea, reverse=True)[:2]
    if cv2.contourArea(cs[1]) < 0.01 * h * w:
        return None
    L, R = sorted(cs, key=lambda c: cv2.boundingRect(c)[0])  # image-left, image-right
    bl, br, tr, tl = (0, h), (w, h), (w, 0), (0, 0)
    p1, p2, p3 = _nearest(L, bl), _nearest(L, br), _nearest(L, tr)
    q1, q3 = _nearest(R, br), _nearest(R, tl)
    below = R[R[:, 0, 1] >= p2[1]]
    q2 = _nearest(below if len(below) else R, bl)
    # Region 2: medial arcs (image-left lung: larger x; image-right lung: smaller x)
    l_med = _pick(L, p3, p2, key=lambda s: s[:, 0].mean())
    r_med = _pick(R, q3, q2, key=lambda s: -s[:, 0].mean())
    # Region 3: inferior arcs (larger y)
    l_inf = _pick(L, p2, p1, key=lambda s: s[:, 1].mean())
    r_inf = _pick(R, q2, q1, key=lambda s: s[:, 1].mean())
    reg2 = np.concatenate([l_med, r_med[::-1]])   # P3 -> P2 -> Q2 -> Q3
    reg3 = np.concatenate([l_inf, r_inf[::-1]])   # P2 -> P1 -> Q1 -> Q2
    lung = np.zeros_like(mask); cv2.drawContours(lung, [L, R], -1, 1, cv2.FILLED)
    z2 = np.zeros_like(mask); cv2.fillPoly(z2, [reg2.reshape(-1, 2)], 1)
    z3 = np.zeros_like(mask); cv2.fillPoly(z3, [reg3.reshape(-1, 2)], 1)
    z2 = z2 & (1 - lung); z3 = z3 & (1 - lung) & (1 - z2)
    # convex hull of each lung: used only to label lesions (not to place nodules). Opacities make the U-Net mask
    # concave or fragmented, so a nodule inside the anatomical lung can fall outside z1.
    hull = np.zeros_like(mask)
    for c in (L, R): cv2.fillPoly(hull, [cv2.convexHull(c).reshape(-1, 2)], 1)
    hull = hull & (1 - z2) & (1 - z3)
    return dict(z1=lung, z2=z2, z3=z3, hull=hull, p=(p1, p2, p3), q=(q1, q2, q3), contours=(L, R), reg2=reg2, reg3=reg3)


def zone_of(point, zd, hull_fallback=False):
    """Zone (1/2/3) containing an (x, y) point at the zone-map resolution, or 0 if none.
    hull_fallback=True: a point outside all three zones but inside a lung's convex hull counts as zone 1."""
    x, y = int(round(point[0])), int(round(point[1]))
    for k in (1, 2, 3):
        m = zd[f'z{k}']
        if 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and m[y, x]:
            return k
    if hull_fallback and 0 <= y < zd['hull'].shape[0] and 0 <= x < zd['hull'].shape[1] and zd['hull'][y, x]:
        return 1
    return 0
