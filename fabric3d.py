"""The known 3D build of knitting: one string, laid as loops, each a bight pulled through the loop below.

Two published facts are used, nothing is learned here:
- Knits are "a periodic lattice of interlocking slip knots" and "pulling a single loose thread can unravel the entire garment"
  (Markande & Matsumoto, Knotty knits are tangles on tori, arXiv 2002.01497).
- Stitches connect at yarn crossings, two places on the head of the loop below (Kapllani et al., TopoKnit, arXiv 2101.04560).
On the knit side the legs lie in front, the head and the strand to the next loop lie behind. The curve below is the usual wave
form of a stitch: once up and down per stitch, front and back twice.

ravel() is the test of a traced path: pull the working end and every loop must slide out of the loop that holds it, without the
end ever passing through anything. A path with one crossing the wrong way gets stuck.
"""
import numpy as np
from scipy.spatial import cKDTree

LEAN, TALL, DEEP = .205, 1.80, .115                               # sideways swing, loop height in rows, depth; in stitch widths except TALL. From the relaxed loop of least bending at Munden's proportions, see KNITTING.md

def loop(n=24, lean=LEAN):
    """One stitch, s from 0 to 1: across (0..1), up (rows, 0 = middle of the legs), front (+) or back (-)."""
    s = np.linspace(0, 1, n, endpoint=False); return np.stack([s + lean * np.sin(4 * np.pi * s), -TALL / 2 * np.cos(2 * np.pi * s), -DEEP * np.cos(4 * np.pi * s)], 1)

TILT = np.array([1.3e-5, .7e-5])

def crossings(X, tag, skip=()):
    """Where the string passes over itself in the view from the front. X: points in order, tag: loop of each piece. -> [(position over, position under)] along the string"""
    V = X[:, :2] + X[:, 2:] * TILT                                     # seen from a hair off straight, so strands drawn exactly behind each other still have a definite order of crossing
    a, b = V[:-1], V[1:]; m = (a + b) / 2; ok = np.ones(len(a), bool); ok[list(skip)] = False; r = np.hypot(*(b - a)[ok].T).max() + 1e-9; out = []
    ij = cKDTree(m).query_pairs(r, output_type='ndarray'); ij = ij[(np.abs(ij[:, 0] - ij[:, 1]) > 1) & ok[ij].all(1)]
    if not len(ij): return out
    i, j = ij.T; d, e, f = b[i] - a[i], b[j] - a[j], a[j] - a[i]; x = lambda p, q: p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]; D = x(d, e); par = np.abs(D) < 1e-9 * np.hypot(*d.T) * np.hypot(*e.T); D = np.where(par, 1, D);       # pieces of one straight line don't cross
    t, u = x(f, e) / D, x(f, d) / D
    for k in np.flatnonzero(~par & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)):
        zi, zj = X[i[k], 2] + t[k] * (X[i[k] + 1, 2] - X[i[k], 2]), X[j[k], 2] + u[k] * (X[j[k] + 1, 2] - X[j[k], 2]); p, q = i[k] + t[k], j[k] + u[k]; out.append((p, q) if zi > zj else (q, p))
    return out

def ravel(C, of):
    """C: crossings as (position over, position under), of: position -> loop number in working order. Pulls the loops out, last first.
    A strand slides off another where it passes it twice in a row on the same side. -> None if all came out, else the loop that is stuck."""
    code = sorted([(p, k, 1) for k, (p, _) in enumerate(C)] + [(q, k, 0) for k, (_, q) in enumerate(C)]); seq = [(k, s, of(p)) for p, k, s in code]
    while seq:
        last = seq[-1][2]
        while True:
            at = {}
            for n, (k, s, _) in enumerate(seq): at.setdefault(k, []).append(n)
            hit = None
            for n in range(len(seq) - 1, 0, -1):
                (k, s, l), (k2, s2, l2) = seq[n], seq[n - 1]
                if l != last and l2 != last: break
                if k == k2: hit = {k}; break                     # a plain twist
                if s == s2 and abs((sum(at[k]) - n) - (sum(at[k2]) - n + 1)) == 1: hit = {k, k2}; break
            if not hit: break
            seq = [x for x in seq if x[0] not in hit]
        if seq and seq[-1][2] == last: return last
    return None

def one_strand(X, C, tries=3, seed=0):
    """Would the string come out as a plain strand if both ends were pulled? ravel() needs an easy order of moves and gives up on decreases, where strands must slide past crossings.
    This one doesn't depend on moves: it works out the Alexander polynomial, a number any knot keeps however it is pulled about, at a few places. A plain strand gives a bare power of t.
    False = certainly knotted. True = no knot found; a few knots escape it. Both ends must lie outside the piece."""
    p = 2 ** 31 - 1; rng = np.random.default_rng(seed); under = sorted((q, k) for k, (_, q) in enumerate(C)); n = len(C)
    if not n: return True
    ends = np.array([q for q, _ in under]); arc = lambda x: int(np.searchsorted(ends, x)) % n; V = X[:, :2] + X[:, 2:] * TILT; way = lambda x: V[int(x) + 1] - V[int(x)]          # the two ends are joined outside
    for _ in range(tries):
        t = int(rng.integers(2, p - 1)); M = [[0] * n for _ in range(n)]
        for r, (q, k) in enumerate(under):
            o = C[k][0]; a, b = way(o), way(q); i, j = r, (r + 1) % n; i, j = (i, j) if a[0] * b[1] - a[1] * b[0] > 0 else (j, i); w = arc(o)
            for c, v in ((w, 1 - t), (i, t), (j, -1)): M[r][c] = (M[r][c] + v) % p
        A = np.array([m[:-1] for m in M[:-1]], dtype=np.int64); d = 1; m = n - 1
        for c in range(m):
            z = next((r for r in range(c, m) if A[r, c]), None)
            if z is None: d = 0; break
            if z != c: A[[c, z]] = A[[z, c]]; d = -d
            d = d * int(A[c, c]) % p; f = A[c + 1:, c] * pow(int(A[c, c]), -1, p) % p; hit = np.flatnonzero(f); A[c + 1 + hit, c:] = (A[c + 1 + hit, c:] - f[hit, None] * A[c, c:]) % p
        x, good = 1, set()
        for _ in range(n + 1): good |= {x, p - x}; x = x * t % p
        if d % p not in good: return False
    return True

def held(C, of):
    """Each pair of loops that touch, with how the later one passes the earlier: 'knit' = under a leg, over the head twice, under a leg. 'purl' the reverse.
    Anything else is not a loop pulled through a loop. -> {(later, earlier): 'knit' | 'purl' | the sequence found}"""
    P = {}
    for p, q in C:
        a, b = of(p), of(q)
        if a != b: P.setdefault((max(a, b), min(a, b)), []).append((p, 'o') if a > b else (q, 'u'))
    return {k: {'uoou': 'knit', 'ouuo': 'purl'}.get(t := ''.join(x for _, x in sorted(v)), t) for k, v in P.items()}

def cross_table(f):
    """Crossings of any knitted piece from stitches.knit: each loop B pulled through A passes A's leg, A's head twice, and A's other leg.
    Knit: B comes from behind to the front, so it is under the legs and over the head. Purl: the other way round. -> (C, of, loops)"""
    from stitches import PURLS, MANY
    L = f['path']; no = {l: i for i, l in enumerate(L)}; C = []; group = {}; use = {l: 0 for l in L}
    for l in L:
        a = f.get('around', {}).get(l) or (f['through'][l][0] if l[0] in MANY else None)
        if a is not None: group.setdefault(a, []).append(l)
    for a, G in group.items():                                   # k, yo, k, ... into one loop: side by side over its head, the yarn overs behind it; only the outer two pass its legs
        j, w = no[a], np.linspace(.66, .34, 2 * len(G)); knit = f['face'][G[0]] == 'knit'
        for n, b in enumerate(G):
            way = lambda x: 1 - x if (b[1] + a[1]) % 2 == 0 else x; i = no[b]; Q = [(i + .2, w[2 * n], knit != (n % 2 == 1)), (i + .8, w[2 * n + 1], knit != (n % 2 == 1))]
            if n == 0: Q.append((i + .1, .7, not knit))
            if n == len(G) - 1: Q.append((i + .9, .3, not knit))
            for bp, x, over in Q: C.append((bp, j + way(x)) if over else (j + way(x), bp))
    ring = {}
    for l, a in f.get('inside', {}).items(): ring.setdefault(a, []).append(l)
    for a, G in ring.items():                                    # a slipped stitch lifted over these: side by side over its head, only the outer two pass its legs
        j, w = no[a], np.linspace(.64, .36, 2 * len(G)); right = .8 if a[1] % 2 else .2
        if a in f.get('bent', ()): C.append((j + right, j + 1 - right))
        for n, b in enumerate(G):
            way = lambda x: 1 - x if (b[1] + a[1]) % 2 == 0 else x; i = no[b]; e = .05 + .1 * (len(f['through'][b]) - 1); Q = [(i + e + .01, w[2 * n], True), (i + 1 - e - .01, w[2 * n + 1], True)]
            if n == 0: Q.append((i + .03, .7, False))              # its legs lie outside those of the loops it is held together with
            if n == len(G) - 1: Q.append((i + .97, .3, False))
            for bp, x, over in Q: C.append((bp, j + way(x)) if over else (j + way(x), bp))
    for b in L:
        if b[0] in MANY or b[0] == 'wrap': continue
        S = f['through'][b]; m = len(S); i = no[b]; knit = f['face'].get(b) == 'knit'
        for d, a in enumerate(S):                                # front one first, as the knitter sees it; a loop through two loops passes the front one's head last on the way up
            if f.get('inside', {}).get(b) == a: continue
            j = no[a]; n = use[a]; use[a] += 1; e = d if b[0] not in PURLS else m - 1 - d; up = .05 + .2 * (m - 1 - e) / m
            at = (.7, .58, .42, .3)                              # where b passes a: leg, head, head, leg, from the side the row comes from
            if b[0] == 'kfb': at = (.25, .50, .46, .3) if n else (.7, .58, .54, .2)        # two loops from one: the second hangs on the far leg, inside the first
            else: assert not n, 'two loops worked into one loop, other than kfb and kyok, m5, ...'
            if (b[1] + a[1]) % 2 == 0: at = [1 - x for x in at]  # neighbouring rows run opposite ways
            for bp, x, over in zip((i + up, i + up + .1 / m, i + 1 - up - .1 / m, i + 1 - up), at, (not knit, knit, knit, not knit)): C.append((bp, j + x) if over else (j + x, bp))
    return C, lambda p: int(p), L

def swatch(rows, cols, n=24):
    """Plain fabric in 3D as one string, turning at the edges. -> points, loop number of each point"""
    g = loop(n); X, T = [], []
    for r in range(rows):
        W = np.concatenate([g + [c, r, 0] for c in range(cols)] + [np.array([[cols, r - TALL / 2, -DEEP]])]); t = np.r_[np.repeat(np.arange(cols), n), cols - 1]
        if r % 2 == 0: W, t = W[::-1], cols - 1 - np.r_[t[:-1][::-1], 0]        # right side rows run right to left
        if X: e = W[0, 0]; o = .6 if e > 0 else -.6; X.append(np.array([[e + o, r - 1 - TALL / 2, 0], [e + o, r - TALL / 2, 0]])); T.append(np.full(2, r * cols - 1))
        X.append(W); T.append(t + r * cols)
    return np.concatenate(X), np.concatenate(T)
