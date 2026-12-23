"""Knit and purl patterns from their written rows, laid on a photo that has no holes to go by.

Texture.py reads each stitch for itself and has to guess the repeat. Here the rows are given: they say which face every stitch shows, so the photo only has to say where the pattern lies.
A knit worked on a wrong side row shows as a purl from the front, and the other way round. Right side rows run right to left.
"""
import numpy as np
import stitches as st, texture as tx

TRUST = .6                                                       # marks are not independent of each other, as in texture.pattern
TOLD = 100.                                                      # nats by which the pattern has to beat stitches that are each left open: the right one had 157 to 587 on seven photos, wrong ones up to 45, but for one: purl side of plain fabric, 522 on a basket weave that is mostly purl. So it also has to explain the photo better than the grid read without any pattern
MOST = 6                                                         # patterns followed over the photo
CLEAR = 30.                                                      # nats by which a pattern has to lead the next one, or a place the next place

def faces(rows, edge=0):
    """rows: one repeat, right side row first, only knits and purls. edge: for a 'multiple of 14 plus 8' this is 8, and each row is given by the first 14 stitches as it is worked, whichever side it starts from. -> (rows bottom up, columns left to right): 1 = purl as seen from the front"""
    P = [st.parse(r) for r in rows]; assert {s for r in P for s in r} <= {'k', 'p'} and len({len(r) for r in P}) == 1 and len(P) % 2 == 0, 'only knits and purls, rows of one length, an even number of them'
    return np.array([[(s == 'p') != (n % 2 == 1) for s in (r if n % 2 else r[::-1])] for n, r in enumerate(P) for m in [edge % len(r)] for r in [r[m:] + r[:m] if n % 2 else r]], int)

def back(F):
    """The same fabric seen from the other side"""
    return 1 - F[:, ::-1]

def same(F, G): return F.shape == G.shape and any((np.roll(G, k, (0, 1)) == F).all() for k in np.ndindex(F.shape))

def shown(F):
    """Which of texture.TAB's three looks each stitch has: a knit row between purls shows less of its legs"""
    return np.where(F == 1, 1, np.where((np.roll(F, 1, 0) == 1) & (np.roll(F, -1, 0) == 1), 2, 0))

def offsets(E, F):
    """Nats for each way to lay repeat F on the stitches E read from the photo (texture.stitches), over leaving every stitch open. -> (rows, columns): how far the repeat is moved"""
    K = np.array(list(E)); V = np.array(list(E.values())) * TRUST; V = V - np.logaddexp(V[:, :1], V[:, 1:]) + np.log(2); b, a = F.shape; n = np.arange(len(K))
    return np.array([[V[n, F[(K[:, 1] + j) % b, (K[:, 0] + i) % a]].sum() for i in range(a)] for j in range(b)])

def by(F, j, i):
    """How well a grid explains the marks when repeat F, moved by (j, i), says what every stitch is. For texture.climb."""
    L3 = shown(F); b, a = F.shape
    def score(G, c, ang, w, size, p=None, W=None):
        area = abs(np.linalg.det(G[1:]))
        if area < 1 or np.linalg.det(G[1:]) < 0: return -1e9
        k, L = tx.look(G, c, ang); u, v = G[1:]; n = w.sum(); wide = np.hypot(*u); r = np.log(np.hypot(*v) / wide / .68) / .22; x = u @ v / area / .12; t = np.arctan2(u[1], u[0]) / np.radians(15); z = 0 if p is None else np.log(wide / p) / .2
        return float((w * L[L3[(k[:, 1] + j) % b, (k[:, 0] + i) % a], np.arange(len(k))]).sum() - n * np.log(area * n / size / tx.COST) - (size / area * tx.COST - n) - (r * r + x * x + t * t + z * z) / 2)
    return score

def lay(R, F, M, H, W):
    """Lays repeat F on a reading R of the photo (texture.cover) and follows it from the place where it fits best: a grid that slipped a stitch on the way is put right, because the pattern says what comes next. -> dict or None"""
    E, _ = tx.stitches(R)
    if len(E) < 12: return None
    S = offsets(E, F); j, i = np.unravel_index(S.argmax(), S.shape); how = by(F, j, i); c, a, w = M[:3]; P = R['P']; best = []
    for m, G, g in R['patches']:
        I, size = tx.patch(c, m, min(3 * P, min(H, W) / 2), H, W); best.append(how(G, c[I], a[I], w[I], size, P) / max(w[I].sum(), 1))
    m, G, _ = R['patches'][int(np.argmax(best))]; Q = tx.cover(c, a, w, H, W, (R['nats'], m, G, None), by=how)
    if Q is None: return None
    E, place = tx.stitches(Q)
    if len(E) < 12: return None                                  # it fits nowhere beyond the start
    S = offsets(E, F); v = float(S[j, i]); b, n = F.shape
    for y, x in np.ndindex(b, n):
        if (np.roll(F, (y, x), (0, 1)) == F).all(): S[(j - y) % b, (i - x) % n] = -np.inf          # the same fabric again
    K = np.array(list(E)); lo, hi = K.min(0), K.max(0)
    return dict(repeat=F, nats=v, lead=v - float(S.max()) if np.isfinite(S).any() else np.inf, told=float(np.mean([x for *_, x in Q['patches']]) * w.sum()), share=float(np.mean([x for *_, x in Q['patches']])), at=(int(j), int(i)), E=E, place=place, P=Q['P'], widths=None, unit=Q['P'], start=lo, patches=Q['patches'],
                faces=np.array([[F[(y + j) % b, (x + i) % n] for x in range(lo[0], hi[0] + 1)] for y in range(lo[1], hi[1] + 1)]))

def which(net, im, patterns, p=None):
    """patterns: {name: rows, or what faces() makes of them}. -> [(name, nats, lay()'s dict)], best first. fits: does it explain the photo better than the stitches read without it; named: does it fit, and better than the next pattern; sure: is there only one place it can lie; back: does the photo show the other side of the fabric, None if both sides look the same"""
    import legnet
    Z = None if p else legnet.sizes(net, im); return among([tx.marks(net, im, z) for z in ([p] if p else legnet.span(*Z[::2]))], *im.shape[:2], patterns)

def among(sizes, H, W, patterns):
    """which() from the marks on (texture.marks), found at each likely stitch size"""
    P = {n: r if isinstance(r, np.ndarray) else faces(r) for n, r in patterns.items()}; two = {n: not same(F, back(F)) for n, F in P.items()}; P = {(n, b): back(F) if b else F for n, F in P.items() for b in ((False, True) if two[n] else (False,))}; best = {}
    for M in sizes:
        for q in tx.starts(*M, H, W):
            if q[3] is not None: continue                        # ribbing drawn together has a grid of its own
            R = tx.cover(*M[:3], H, W, q)
            if not R: continue
            free = float(np.mean([x for *_, x in R['patches']]) * M[2].sum()); E = tx.stitches(R)[0]; first = {k: float(offsets(E, F).max()) for k, F in P.items()} if len(E) >= 12 else {}
            for n, b in sorted(first, key=lambda k: -first[k])[:MOST]:          # the others fit too badly to be worth following
                r = lay(R, P[n, b], M, H, W)
                if r and (n not in best or r['told'] > best[n]['told']): best[n] = dict(r, back=b if two[n] else None, fits=r['nats'] >= TOLD and r['told'] > free)
    out = sorted(((n, r['told'], r) for n, r in best.items()), key=lambda o: -o[1])
    if out: n, v, r = out[0]; out[0] = n, v, dict(r, named=bool(r['fits'] and (len(out) < 2 or v - out[1][1] >= CLEAR)), sure=bool(r['fits'] and r['lead'] >= CLEAR))
    return out

def mistakes(R):
    """Stitches that look the other way round than the rows say: a knit for a purl or a purl for a knit. R: from which(). Judged only where all eight neighbours were read. -> [dict(at, name, row, stitch)], row and stitch of the repeat counted from 1 as worked; None if the place isn't sure or the grid doesn't fit closely"""
    if not R['sure'] or R['share'] <= .9: return None            # as in texture.py: where the grid fits less well a stitch at the edge of a block can look like the next one
    E, F, (j, i) = R['E'], R['repeat'], R['at']; b, a = F.shape; out = []
    for k, e in E.items():
        f = F[(k[1] + j) % b, (k[0] + i) % a]; say = ('knit', 'purl')
        if e[1 - f] - e[f] > tx.ODD and all((k[0] + x, k[1] + y) in E for x in (-1, 0, 1) for y in (-1, 0, 1)):
            row, col = (k[1] + j) % b, (k[0] + i) % a; out.append(dict(at=R['place'](np.array(k) + .5)[0][0] * [1, -1], name=f'looks like a {say[1 - f]} from the front, the pattern has a {say[f]}', row=int(row) + 1, stitch=int(col + 1 if (row % 2 == 1) != bool(R['back']) else a - col), nats=float(e[1 - f] - e[f])))
    return sorted(out, key=lambda d: -d['nats'])

if __name__ == '__main__':                                       # python3 written.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."      one repeat, knits and purls only, right side row first
    import sys, cv2, eval_legs
    im = cv2.imread(sys.argv[2]); W = which(eval_legs.load(sys.argv[1]), im, {'yours': [r.strip() for r in sys.argv[4].split('/')]})
    if not W: sys.exit("can't tell: too few stitches found")
    R = W[0][2]; D = mistakes(R); v = tx.draw(im, dict(R, **tx.string(R))); print(len(R['E']), 'stitches laid on the pattern;', ('sure' if R['sure'] else f"not sure: {'it fits the photo badly' if not R['fits'] else 'it could lie elsewhere as well'}") + (', seen from the wrong side' if R['back'] else '')); z = v.shape[0] / im.shape[0]
    for n, d in enumerate(D or [], 1): c = tuple(int(q * z) for q in d['at']); cv2.circle(v, c, int(.8 * R['unit'] * z), (255, 0, 255), 3, cv2.LINE_AA); print(n, d['at'].round().astype(int).tolist(), f"row {d['row']}, stitch {d['stitch']}:", d['name'])
    print("mistakes: can't tell" if D is None else '' if D else 'no mistake found'); cv2.imwrite(sys.argv[3], v)
