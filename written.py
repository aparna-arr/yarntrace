"""Knit and purl patterns from their written rows, laid on a photo that has no holes to go by.

Texture.py reads each stitch for itself and has to guess the repeat. Here the rows are given: they say which face every stitch shows, so the photo only has to say where the pattern lies.
A knit worked on a wrong side row shows as a purl from the front, and the other way round. Right side rows run right to left.
"""
import numpy as np
import stitches as st, texture as tx

TOLD = 100.                                                      # nats over marks strewn at random that a pattern needs
FIT = 1.35                                                       # nats per mark, as a share of what fabric of these rows should give: the right ones 1.38 to 2.6 on seven photos; wrong ones up to 1.2, but for a check much like the basket weave in the photo, 1.42
SEEN, SURE = 3., 5.                                             # nats against a group of stitches (sheet.wrong) to report it, and to call it sure: 6 and 1 false ones in 3700 stitches on six photos
ROW = 15., 20.                                                   # the same for a whole row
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

def lay(F, M, H, W):
    """Lays repeat F on the marks M with the tables of cables.py: the whole repeat is asked for at once, in every place, so ribs drawn together don't have to be read first. -> dict or None"""
    import cables as cb
    z = np.zeros(F.shape, int); R = cb.lay(dict(face=F, step=z, arm=z, slip=z, crossed=[]), M, H, W)
    if R is None: return None
    T = R['table']['log']; R = dict(R, patches=[(m, np.r_[G[:1] - G[1:2] / 2, G[1:]], g) for m, G, g in R['patches']], lead=cb.lead(R), fit=R['share'] / float((np.exp(T) * T).mean()))          # there a column's number is its middle, here its left edge
    R = dict(R, repeat=F, at=(0, 0), marks=M, unit=R['P'], widths=None, nats=R['told']); R['fits'] = bool(R['told'] >= TOLD and R['fit'] >= FIT and np.mean([g > .1 for *_, g in R['patches']]) >= cb.COVER); return R

def which(net, im, patterns, p=None):
    """patterns: {name: rows, or what faces() makes of them}. -> [(name, nats, lay()'s dict)], best first. fits: does it explain the photo as well as fabric of these rows should; named: does it fit, and better than the next pattern; sure: is there only one place it can lie; back: does the photo show the other side of the fabric, None if both sides look the same"""
    import legnet
    Z = None if p else legnet.sizes(net, im); return among([tx.marks(net, im, z) for z in ([p] if p else legnet.span(*Z[::2]))], *im.shape[:2], patterns)

def among(sizes, H, W, patterns):
    """which() from the marks on (texture.marks), found at each likely stitch size"""
    best = {}
    for n, F in patterns.items():
        F = F if isinstance(F, np.ndarray) else faces(F); two = not same(F, back(F))
        for M in sizes:
            for b in (False, True)[:1 + two]:
                r = lay(back(F) if b else F, M, H, W) if len(M[0]) >= 12 else None
                if r and (n not in best or r['fit'] > best[n]['fit']): best[n] = dict(r, back=b if two else None)
    out = sorted(((n, r['told'], r) for n, r in best.items()), key=lambda o: -o[1])
    if out: n, v, r = out[0]; out[0] = n, v, dict(r, named=bool(r['fits'] and (len(out) < 2 or v - out[1][1] >= CLEAR)), sure=bool(r['fits'] and r['lead'] >= CLEAR))
    return out

def mistakes(R, H, W):
    """Stitches that look the other way round than the rows say: a knit for a purl or a purl for a knit. R: from which(), for a photo H x W. The fabric is laid as one sheet for it (sheet.py), so it goes on past the wrong stitch. -> [dict(at, name, row, stitch, many, nats, sure, stitches)], row and stitch of the repeat counted from 1 as worked, the first of `many` side by side or above each other; None if the place isn't sure"""
    import sheet
    if not R['sure']: return None
    S = sheet.whole(R, H, W); rows = sheet.rows(S, H, W); F, (j, i) = R['repeat'], R['at']; b, a = F.shape; out = []; say = ('knit', 'purl')
    for v, g, ordinary in sheet.wrong(sheet.against(S)):
        if v <= SEEN or {y for _, y in g} <= {q for q, *_ in rows}: continue
        f = [int(F[(y + j) % b, (x + i) % a]) for x, y in g]; x, y = min(g, key=lambda k: (k[1], k[0])); row, col = (y + j) % b, (x + i) % a
        name = 'the fabric is not what the rows say here' if not ordinary else f'looks like a {say[1 - f[0]]} from the front, the pattern has a {say[f[0]]}' if len(set(f)) == 1 else 'knits and purls look the other way round'
        out.append(dict(at=S['place'](np.mean(g, 0) + .5)[0][0] * [1, -1], name=name, row=int(row) + 1, stitch=int(col + 1 if (row % 2 == 1) != bool(R['back']) else a - col), many=len(g), nats=v, sure=bool(ordinary and v > SURE), stitches=g))
    for y, v, k in rows: row = (y + j) % b; out.insert(0, dict(at=S['place']([[np.mean([x for x, _ in k]) + .5, y + .5]])[0][0] * [1, -1], name='the whole row is not as written', row=int(row) + 1, stitch=1, many=len(k), nats=v, sure=v > ROW[1], stitches=k))
    return out

if __name__ == '__main__':                                       # python3 written.py weights.pth in.jpg out.jpg "row 1 / row 2 / ..."      one repeat, knits and purls only, right side row first
    import sys, cv2, eval_legs, fixes
    im = cv2.imread(sys.argv[2]); W = which(eval_legs.load(sys.argv[1]), im, {'yours': [r.strip() for r in sys.argv[4].split('/')]})
    if not W: sys.exit("can't tell: too few stitches found")
    R = W[0][2]; import sheet; D = mistakes(R, *im.shape[:2]); R = sheet.whole(R, *im.shape[:2]); v = tx.draw(im, dict(R, **tx.string(R))); print(len(R['E']), 'stitches laid on the pattern;', ('sure' if R['sure'] else f"not sure: {'it fits the photo badly' if not R['fits'] else 'it could lie elsewhere as well'}") + (', seen from the wrong side' if R['back'] else '')); z = v.shape[0] / im.shape[0]
    on = lambda k: np.round(R['place'](np.array(k) + .5)[0] * [1, -1] * z).astype(int)
    for n, d in enumerate(D or [], 1):
        row = d['name'].startswith('the whole'); beside = f" and {d['many'] - 1} next to it" if d['many'] > 1 else ''
        if row: cv2.polylines(v, [on(sorted(d['stitches']))], False, (255, 0, 255), 4, cv2.LINE_AA)
        else: cv2.circle(v, tuple(int(q * z) for q in d['at']), int(.8 * R['unit'] * z), (255, 0, 255), 3, cv2.LINE_AA)
        print(n, d['at'].round().astype(int).tolist(), f"row {d['row']}" + ('' if row else f", stitch {d['stitch']}{beside}") + ':', d['name'], '' if d['sure'] else '(not sure)', '\n   mend: ' + t if d['sure'] and (t := fixes.fix(d)) else '')
    print("mistakes: can't tell" if D is None else '' if D else 'no mistake found'); cv2.imwrite(sys.argv[3], v)
