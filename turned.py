"""Photos turned by more than 30 degrees: which way the knit columns run, and the photo set upright.
Everything else here takes rows to run across the photo. A turned photo can't be read by letting the grid turn further: the legs of plain knitting lie about 22 degrees either side of the column, so on its side it looks much like purl. So all directions are tried against each other first."""
import cv2, numpy as np
import texture as tx

ANGLES = np.arange(-90, 90, 15)                                    # degrees; upside down is left to texture.read
NEAR = np.radians([-7.5, 0., 7.5])

def ahead(c, a, w, p, H, W, most=3):
    """Nats for each of ANGLES that the photo has to be turned by, one row for each of the clearest patches. Round patches of the photo would be the same for all; square ones are cut from the marks after turning, small enough to lie in the photo at any angle."""
    r = min(3 * p, min(H, W) / 2 / 2 ** .5); D = r * 2 ** .5; X, Y = (np.unique(np.clip(np.linspace(0, n, max(1, min(4, int(n / D))) + 2)[1:-1], D, n - D)) for n in (W, H)); m = sorted((np.array([x, -y]) for x in X for y in Y), key=lambda m: -w[(np.abs(c - m) < r).all(1)].sum())[:most]
    def one(j):
        m, t = j; t = np.radians(t); q = (c - m) @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); I = (np.abs(q) < r).all(1); q, b = q[I], a[I] + t          # y up, so this turns to the left
        if I.sum() < 12: return 0.
        k = tx.ribs(q, b, w[I], p, np.array([-r, -r]), np.array([r, r]), turns=NEAR, wide=(.75, .9, 1.1)); return max(tx.begin(q, b, w[I], p, 4 * r * r, turns=NEAR, wide=(.7, .85, 1., 1.2, 1.4), tries=4)[0][0], k[0][0] if k else 0.)
    return np.reshape(tx.several(one, [(n, t) for n in m for t in ANGLES]), (len(m), -1))

def rectangle(H, W, deg):
    """Width and height of the largest upright rectangle inside an H x W photo turned by deg."""
    s, c = abs(np.sin(np.radians(deg))), abs(np.cos(np.radians(deg))); a, b = max(H, W), min(H, W)
    if b <= 2 * s * c * a or abs(s - c) < 1e-9: x, y = (b / 2 / s, b / 2 / c) if W >= H else (b / 2 / c, b / 2 / s)
    else: x, y = (W * c - H * s) / (c * c - s * s), (H * c - W * s) / (c * c - s * s)
    return int(x + 1e-6), int(y + 1e-6)

def upright(im, deg):
    """The whole photo turned to the left by deg; the empty corners are filled with its mirror image, so that the network sees no edge there. -> (picture, home: places in it -> places in the photo, core: slices of the largest rectangle without corners)"""
    H, W = im.shape[:2]; t = np.radians(deg); A = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); w, h = np.ceil(np.abs(A) @ [W, H] - 1e-6).astype(int).tolist(); at = np.array([w - 1, h - 1]) / 2 - A @ np.array([W - 1, H - 1]) / 2; x, y = rectangle(H, W, deg)
    return cv2.warpAffine(im, np.c_[A, at], (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101), lambda q: (np.asarray(q, float) - at) @ A, (slice((h - y) // 2, (h - y) // 2 + y), slice((w - x) // 2, (w - x) // 2 + x))

def inside(M, home, H, W):
    """The marks (texture.marks) of a turned picture that lie in the photo itself."""
    c, a, w, p = M; q = home(c * [1, -1]); I = ((q >= 0) & (q <= [W - 1, H - 1])).all(1); return c[I], a[I], w[I], p

LEAST = 15.
CLOSE = 1.5                                                        # a direction with this many times the nats of the others needs no second look. On its side plain knitting got up to 1.35 times what it got upright (a bent hat, a dark photo); really turned photos that are clear 2.2 and more

def ways(c, a, w, p, H, W, most=3):
    """Which ways up are worth reading. -> [(degrees the photo has to be turned to the left for its columns to stand up, nats)], best first. 0 if they lean 15 or so: the grid follows that."""
    V = np.max([ahead(c, a - t, w, p, H, W).sum(0) for t in (0., tx.TWIST)], 0); n = len(V); V[np.isin(ANGLES, (0, 15, -15))] = np.where(ANGLES == 0, V[np.abs(ANGLES) <= 15].max() + .1 * abs(V[np.abs(ANGLES) <= 15].max()), -np.inf)[np.isin(ANGLES, (0, 15, -15))]
    if V[0] > max(V[1], V[-1]) - .1 * abs(max(V[1], V[-1])): V[0] = max(V[0], V[1], V[-1]); V[[1, -1]] = -np.inf          # a quarter turn loses nothing of the photo, others lose the corners
    peak = [i for i in range(n) if np.isfinite(V[i]) and V[i] >= max(V[i - 1], V[(i + 1) % n])]; peak.sort(key=lambda i: -V[i])
    if V[peak[0]] < LEAST: return [(0, float(V[6]))]                # nothing to go by
    return [(int(ANGLES[i]), float(V[i])) for i in peak if V[i] > max(V[peak[0]], 1) / CLOSE or i == peak[0]][:most]

def back(R, home):
    """A reading of the photo set upright, laid over the photo as it was. c, a, E and patches stay as they are."""
    R['X'][:, :2] = home(R['X'][:, :2]); to = R.get('place')      # two.py gives no place
    def place(ij): x, far = to(ij); return home(x * [1, -1]) * [1, -1], far
    if to: R['place'] = place
    return R
