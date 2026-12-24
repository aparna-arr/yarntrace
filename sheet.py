"""Knit and purl rows laid on a photo as one sheet of fabric.

written.py carries the pattern from patch to patch and stops where the stitches don't fit it, so it stops at the mistake. But the fabric goes on there: every loop is pulled through one below, so no column ends and no row is lost beside a wrong stitch.
Here the whole photo is one bent sheet: a smooth map from the photo to columns and rows. All marks pull on it at once, and the plain columns beside a wrong stitch hold it in place.
"""
import numpy as np, torch
import texture as tx

GAP, UP = 2., 1.5                                                # stitches between the points that bend the sheet, across and up
BEND = .1                                                       # change of the stitch from one stitch to the next that is nothing out of the way
ODDS = .1                                                        # share of stitches that may show the other face while the sheet is laid
STEPS = 150
EVEN = 6.                                                        # stitches over which a stretch goes on: that many lines and rows count once
STIFF = .15                                                      # how far, as a share, the height may be off that
DOUBT = 3.                                                       # nats against a stitch that sound ones reach too
MANY = 6                                                         # more wrong stitches in one place than that are no slip: another fabric, or the rows are not these
LONG = 8                                                         # stitches of a row that have to be in sight to judge it as a whole
SURE = 3.                                                       # a hole tells more than one mark of the yarn: it is wide, and there is only one to a yarn over
HIGH = .68, .5                                                  # height of a row in stitch widths: plain fabric, garter

def spline(x, n):
    """Cubic B-splines at places x (in gaps), n of them. -> values, slopes (len(x), n)"""
    t = x[:, None] - np.arange(n)[None] + 1; s = np.abs(t); f = np.where(s < 1, 2 / 3 - s ** 2 + s ** 3 / 2, np.where(s < 2, (2 - s) ** 3 / 6, 0)); return f, np.sign(t) * np.where(s < 1, -2 * s + 1.5 * s ** 2, np.where(s < 2, -(2 - s) ** 2 / 2, 0))

def expected(F, odds=ODDS):
    """Nats for a mark at each direction and place of repeat F: (NA, rows x NY, columns x NX)"""
    import written as wr; L3 = wr.shown(F); T = np.exp(tx.LOG); one = lambda q: np.concatenate([np.concatenate([T[q[r, c]] for c in range(F.shape[1])], 2) for r in range(F.shape[0])], 1); return np.log((1 - odds) * one(L3) + odds * one(np.where(L3 == 1, 0, 1)))

def blend(T, at):
    """Table T between its places, going round at its ends; its first value lies half a step in"""
    at = torch.stack(at) - .5; lo = torch.floor(at); f = at - lo; lo = lo.long(); L = 0.
    for d in np.ndindex(*(2,) * len(at)): L = L + T[tuple((lo[i] + d[i]) % T.shape[i] for i in range(len(at)))] * torch.stack([f[i] if d[i] else 1 - f[i] for i in range(len(at))]).prod(0)
    return L

def ready(F, odds=ODDS): return torch.tensor(expected(F, odds)), torch.tensor(rests(F))

def rests(F):
    """How high each stitch lies when nothing pulls on it, in stitch widths, smoothed over its neighbours: a row between rows of the other face tucks in behind them, so two garter rows are as high as a stitch is wide"""
    lone = ((np.roll(F, 1, 0) != F).astype(float) + (np.roll(F, -1, 0) != F)) / 2; Q = np.log(HIGH[0]) + lone * np.log(HIGH[1] / HIGH[0])
    return sum(np.roll(Q, (y, x), (0, 1)) * (2 - abs(y)) * (2 - abs(x)) for y in (-1, 0, 1) for x in (-1, 0, 1)) / 16

class Sheet:
    def __init__(s, M, H, W, P):
        s.c, s.a, s.w = M[:3]; s.P, s.H, s.W = P, H, W; h = np.array([GAP, UP]) * P; s.n = int(np.ceil(W / h[0])) + 3, int(np.ceil(H / h[1])) + 3; q = P / 2; X, Y = (g.ravel() for g in np.meshgrid(np.arange(q / 2, W, q), -np.arange(q / 2, H, q)))
        from scipy.spatial import cKDTree
        near = cKDTree(s.c).query_ball_point(np.c_[X, Y], 1.3 * P); keep = np.array([len(i) > 2 for i in near]); s.q = np.c_[X, Y][keep]; s.cell = q * q; t = lambda A: torch.tensor(A, dtype=torch.float64)
        s.at = [[t(b) for b in s.basis(p)] for p in (s.c, s.q)]; s.tw, s.ta = t(s.w), t(s.a)
        g = np.c_[[g.ravel() for g in np.meshgrid(np.arange(0, W + h[0] / 2, h[0] / 2), -np.arange(0, H + h[1] / 2, h[1] / 2))]].T; s.bend = [t(b) for b in s.curved(g)]; s.part = GAP * UP / 4
    def basis(s, p):
        h, g = GAP * s.P, UP * s.P; (X, DX), (Y, DY) = spline(p[:, 0] / h, s.n[0]), spline(-p[:, 1] / g, s.n[1]); mix = lambda A, B: (A[:, :, None] * B[:, None]).reshape(len(p), -1); return mix(X, Y), mix(DX, Y) / h, -mix(X, DY) / g
    def curved(s, p, e=.25):
        """Second differences, in stitches per stitch and stitch"""
        h = e * s.P; B = lambda d: s.basis(p + np.array(d) * h)[0]; O = B((0, 0)); return [(B((1, 0)) + B((-1, 0)) - 2 * O) / e ** 2, (B((0, 1)) + B((0, -1)) - 2 * O) / e ** 2, (B((1, 1)) + B((-1, -1)) - B((1, -1)) - B((-1, 1))) / 4 / e ** 2 * 2 ** .5]
    def start(s, R):
        """The points of a sheet through the patches that cover() read well"""
        Q = [q for q in R['patches'] if q[2] > .6 * max(x for *_, x in R['patches'])] or [max(R['patches'], key=lambda q: q[2])]; d = s.P * np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]); p = np.concatenate([m + d for m, *_ in Q]); u = np.concatenate([(m + d - G[0]) @ np.linalg.inv(G[1:]) for m, G, _ in Q])
        A = np.concatenate([s.basis(p)[0]] + [b.numpy() * .5 for b in s.bend]); return np.linalg.lstsq(A, np.concatenate([u, np.zeros((len(A) - len(u), 2))]), rcond=None)[0]
    def seen(s, C, k):
        """Column and row of the marks (k=0) or of the places all over the photo (1); the steps along x and y"""
        B, X, Y = s.at[k]; return B @ C, X @ C, Y @ C
    def fabric(s, C, rest=None, move=(0, 0)):
        """What holds whatever the stitches are: how many marks the stitches in sight should leave, how a stitch is shaped, how it changes"""
        U, X, Y = s.seen(C, 1); D = X[:, 0] * Y[:, 1] - X[:, 1] * Y[:, 0]; D = D.clamp(min=1e-3 / s.P ** 2); gu, gv = torch.stack([Y[:, 1], -X[:, 1]], 1) / D[:, None], torch.stack([-Y[:, 0], X[:, 0]], 1) / D[:, None]; wide, high = gu.norm(dim=1), gv.norm(dim=1)
        r = (torch.log(high / wide) - (np.log(HIGH[0]) if rest is None else blend(rest, (U[:, 1] + move[0], U[:, 0] + move[1])))) / STIFF; x = (gu * gv).sum(1) * D / .12; z = torch.log(wide / s.P) / .2; share = s.cell / (EVEN * s.P) ** 2
        return -tx.COST * D.sum() * s.cell - share * (r * r + x * x + z * z).sum() / 2 - sum(((b @ C) ** 2).sum() for b in s.bend) * s.part / BEND ** 2 / 2 / 9
    def marks(s, C):
        """Column and row of each mark, its direction on the fabric, and how dense stitches lie there"""
        U, X, Y = s.seen(C, 0); D = (X[:, 0] * Y[:, 1] - X[:, 1] * Y[:, 0]).clamp(min=1e-3 / s.P ** 2); return U, (s.ta - torch.atan2(-X[:, 1], Y[:, 1])) / np.pi, D
    def nats(s, C, T, move):
        """T: ready(); move: rows, columns the repeat is moved by"""
        U, A, D = s.marks(C); n = s.tw.sum(); L = blend(T[0], (A * tx.NA, (U[:, 1] + move[0]) * tx.NY, (U[:, 0] + move[1]) * tx.NX))
        return (s.tw * (L + torch.log(D * tx.COST))).sum() + s.fabric(C, T[1], move) - n * torch.log(n / (len(s.q) * s.cell)) + n
    def lay(s, C, T, move, steps=STEPS):
        """Bends the sheet until the marks lie where the pattern wants them. -> nats over marks strewn at random, points"""
        threads = torch.get_num_threads(); torch.set_num_threads(1)          # small sums: more threads only wait for each other
        C = torch.tensor(C, dtype=torch.float64, requires_grad=True); o = torch.optim.Adam([C], lr=.05); best = -1e18, None
        for n in range(steps):
            for g in o.param_groups: g['lr'] = .05 * (1 - n / steps) + .004
            v = s.nats(C, T, move)
            if v.item() > best[0]: best = v.item(), C.detach().numpy().copy()
            o.zero_grad(); (-v).backward(); o.step()
        torch.set_num_threads(threads); return best
    def stitches(s, C):
        """-> {(column, row): nats for knit, for purl}, as texture.stitches"""
        U, A, _ = (x.numpy() for x in s.marks(torch.tensor(C, dtype=torch.float64))); k = np.floor(U).astype(int); f = U - k; n = lambda x, m: np.minimum((x * m).astype(int), m - 1); L = tx.LOG[:, n(A % 1, tx.NA), n(f[:, 1], tx.NY), n(f[:, 0], tx.NX)]; E = {}
        for q, e in zip(map(tuple, k.tolist()), (s.w * L).T): E[q] = E.get(q, 0) + e
        return {q: np.array([np.logaddexp(e[0], e[2]) - np.log(2), e[1]]) for q, e in E.items()}
    def place(s, C):
        """-> function: (column, row) -> where it lies in the photo (y up), how far it is from yarn that was seen"""
        from scipy.spatial import cKDTree
        g = np.c_[[g.ravel() for g in np.meshgrid(np.arange(0, s.W, s.P / 4), -np.arange(0, s.H, s.P / 4))]].T; U = cKDTree(s.basis(g)[0] @ C); yarn = cKDTree(s.c)
        def at(uv):
            uv = np.atleast_2d(np.asarray(uv, float)); x = g[U.query(uv)[1]]
            for _ in range(4): B, X, Y = s.basis(x); J = np.stack([X @ C, Y @ C], 1); x = x + np.clip(np.linalg.solve(J.transpose(0, 2, 1), (uv - B @ C)[..., None])[..., 0], -s.P, s.P)
            return x, yarn.query(x)[0]
        return at

class Cloth(Sheet):
    """The same for a repeat with cables, holes or slipped stitches: T from cables.table(). Columns are counted by their middles, a row starts where cables.py has it"""
    def __init__(s, M, H, W, P, T):
        super().__init__(M, H, W, P); t = lambda A: torch.tensor(A, dtype=torch.float64); hole = np.isnan(M[1]); s.T, s.hole = T, hole; s.log = t(T['log'][:tx.NA]); s.gaps = t(T['log'][tx.NA]) if hole.any() and 'holes' in T else None; s.k, s.h = (torch.tensor(np.flatnonzero(q)) for q in (~hole, hole)); s.ta = torch.nan_to_num(s.ta); s.tw[s.h] *= SURE
    def fabric(s, C):
        U, X, Y = s.seen(C, 1); D = (X[:, 0] * Y[:, 1] - X[:, 1] * Y[:, 0]).clamp(min=1e-3 / s.P ** 2); gu, gv = torch.stack([Y[:, 1], -X[:, 1]], 1) / D[:, None], torch.stack([-Y[:, 0], X[:, 0]], 1) / D[:, None]; wide, high = gu.norm(dim=1), gv.norm(dim=1)
        r = (torch.log(high / wide) - np.log(s.T['rho'])) / STIFF; x = (gu * gv).sum(1) * D / .12; z = torch.log(wide / s.P) / .2; share = s.cell / (EVEN * s.P) ** 2
        return -(s.T['cost'] + (s.T['holes'] if s.gaps is not None else 0.)) * D.sum() * s.cell - share * (r * r + x * x + z * z).sum() / 2 - sum(((b @ C) ** 2).sum() for b in s.bend) * s.part / BEND ** 2 / 2 / 9
    def nats(s, C, T=None, move=None):
        U, A, D = s.marks(C); _, ny, nx = s.log.shape; y, x = U[:, 1] / s.T['high'] * ny, U[:, 0] / s.T['wide'] * nx; out = s.fabric(C); size = len(s.q) * s.cell
        for k, L, cost in ((s.k, s.log, s.T['cost']), (s.h, s.gaps, s.T.get('holes'))):
            if L is None or not len(k): continue
            n = s.tw[k].sum(); at = (y[k], x[k]) if L.dim() == 2 else (A[k] * tx.NA, y[k], x[k]); out = out + (s.tw[k] * (blend(L, at) + torch.log(D[k] * cost))).sum() - n * torch.log(n / size) + n
        return out
    def grids(s, C):
        """The stitch under each mark: lower left corner of the repeat, step to the next stitch, to the next row; as the patches of cables.lay() have them"""
        B, X, Y = (b.numpy() for b in s.at[0]); J = np.stack([X @ C, Y @ C], 1); G = np.linalg.inv(J); return np.concatenate([(s.c - np.einsum('ni,nij->nj', B @ C, G))[:, None], G], 1)

    def threaded(s, C, open_, reach=8., most=.8, ways=3):
        """Points of sheets that have every hole at a yarn over (open_: where they are in the repeat): from the place where holes and yarn overs meet best, hole by hole to the neighbours, a stretch of fabric at a time. Each step is short, so none is counted twice or left out, which the sheet as a whole can do over many rows. Where a step, across a cable say, comes out between two yarn overs, both ways are given. -> [points], the closest first"""
        import heapq
        h = np.flatnonzero(s.hole); p = s.c[h]; B, X, Y = (q.numpy()[h] for q in s.at[0]); U, J = B @ C, np.stack([X @ C, Y @ C], 1); size = np.array([s.T['wide'], s.T['high']]); O = np.array(open_); O = np.concatenate([O + np.array([i, j]) * size for i in (-1, 0, 1) for j in (-1, 0, 1)])
        def near(u): q = np.round((u - O[4 * len(open_):5 * len(open_)].mean(0)) / size) * size + O; d = np.hypot(*((q - u) * [1, s.T['rho']]).T); i = np.argsort(d); return q[i[:2]], d[i[:2]]
        D = np.hypot(*(p[:, None] - p[None]).transpose(2, 0, 1)) / s.P; off = np.array([near(u)[1][0] for u in U]); first = min(range(len(h)), key=lambda i: off[np.argsort(D[i])[:7]].mean())
        def thread(other=None):
            got, up, todo = {}, {}, [(0., first, tuple(near(U[first])[0][0]), first, 9.)]
            while todo:
                _, i, q, of, gap = heapq.heappop(todo)
                if i in got: continue
                got[i] = np.array(q); up[i] = of, gap
                for j in np.flatnonzero(D[i] < reach):
                    if j not in got:
                        q, e = near(got[i] + (p[j] - p[i]) @ (J[i] + J[j]) / 2); n = int((i, j) == other)
                        if e[0] < most: heapq.heappush(todo, (e[0] + .12 * D[i, j] if not other or i != other[0] or n else 1e3 + e[0], int(j), tuple(q[n]), i, e[1] - e[0]))
            return got, up
        def sheet(got): k = list(got); b = np.concatenate([q.numpy() for q in s.bend]); d = np.array([got[i] for i in k]) - U[k]; A = np.concatenate([B[k] * 2, b * .5, np.eye(b.shape[1]) * .02]); return C + np.linalg.lstsq(A, np.concatenate([d * 2, np.zeros((len(b) + b.shape[1], 2))]), rcond=None)[0]
        got, up = thread(); behind = {i: 0 for i in got}
        for i in got:
            k = i
            while k != first: behind[k] += 1; k = up[k][0]
        doubt = sorted((up[i][1], up[i][0], i) for i in got if behind[i] >= 5 and up[i][1] < .7); return [sheet(got)] + [sheet(thread((a, b))[0]) for _, a, b in doubt[:ways]]

def cloth(R, H, W, start=None):
    """R: from cables.among() or lay(). -> the same, laid as one sheet; crossings(), slipped() and eyelets() then read it instead of the patches, also where a patch didn't fit. start: points to begin from, else where the patches lie"""
    S = Cloth((R['c'], R['a'], R['w']), H, W, R['P'], R['table']); v, C = S.lay(S.start(R) if start is None else start, None, None); return dict(R, sheet=v, sheet_at=(S, C), grids=S.grids(C), place=S.place(C))

def whole(R, H, W):
    """R: from written.which(). -> the same, laid as one sheet: the stitches and places are the sheet's"""
    S = Sheet(R['marks'], H, W, R['P']); v, C = S.lay(S.start(R), ready(R['repeat']), R['at']); E = S.stitches(C); K = np.array(list(E)); lo, hi = K.min(0), K.max(0); F, (j, i) = R['repeat'], R['at']; b, a = F.shape
    return dict(R, sheet_at=(S, C), E=E, place=S.place(C), start=lo, sheet=v, faces=np.array([[F[(y + j) % b, (x + i) % a] for x in range(lo[0], hi[0] + 1)] for y in range(lo[1], hi[1] + 1)]))

def against(R):
    """Nats by which each stitch looks like the other face than the rows give it; only stitches with all eight neighbours in sight"""
    E, F, (j, i) = R['E'], R['repeat'], R['at']; b, a = F.shape; f = lambda k: F[(k[1] + j) % b, (k[0] + i) % a]
    return {k: float(e[1 - f(k)] - e[f(k)]) for k, e in E.items() if all((k[0] + x, k[1] + y) in E for x in (-1, 0, 1) for y in (-1, 0, 1))}

def wrong(D):
    """Stitches next to each other that look wrong, taken together. D: from against(). -> [(nats over DOUBT each, [(column, row)], ordinary: few, and the fabric round about is as the rows say)], clearest first"""
    left = {k for k, d in D.items() if d > DOUBT}; out = []
    while left:
        todo, g = [left.pop()], []
        while todo:
            k = todo.pop(); g.append(k)
            for q in ((k[0] + 1, k[1]), (k[0] - 1, k[1]), (k[0], k[1] + 1), (k[0], k[1] - 1)):
                if q in left: left.remove(q); todo.append(q)
        near = {(k[0] + x, k[1] + y) for k in g for x in range(-2, 3) for y in range(-2, 3)} - set(g); near = [D[k] > 1 for k in near if k in D]
        out.append((sum(D[k] - DOUBT for k in g), sorted(g), len(g) <= MANY and np.mean(near or [1]) < .2))
    return sorted(out, key=lambda o: -o[0])

def rows(R, H, W, most=6, steps=60, least=15.):
    """Whole rows that were worked another way. R: from whole(). Each row could be any other row of the repeat, that row turned about, all knit or all purl: the sheet is laid again with that one row changed, and against it laid again unchanged. Only the rows that hold least to what is written are tried, each three ways. -> [(row of the sheet, nats, its stitches)], clearest first"""
    S, C = R['sheet_at']; F, (j, i) = R['repeat'], R['at']; b, a = F.shape; ways = {tuple(q) for f in F for q in (f, 1 - f)} | {(0,) * a, (1,) * a}; E = R['E']; D = against(R); line = {}
    for k in D: line.setdefault(k[1], []).append(k)
    line = {y: k for y, k in line.items() if len(k) >= max(LONG, a)}
    if not line: return []
    lo = min(k[1] for k in E); n = b * int(np.ceil((max(k[1] for k in E) - lo + 3) / b) + 1); G = np.tile(F, (n // b, 1)); up = lambda y: (y + j) % n; odds = .02; say = lambda y, q: sum(E[k][q[(k[0] + i) % a]] for k in line[y]) - sum(E[k][F[(y + j) % b, (k[0] + i) % a]] for k in line[y])
    weak = sorted(((max(say(y, q) for q in ways if q != tuple(F[(y + j) % b])) / len(line[y]) ** .5, y) for y in line), reverse=True)[:most]; at = (j % n, i); _, C = S.lay(C, ready(G, odds), at, 3 * steps); base = S.lay(C, ready(G, odds), at, steps)[0]; out = []
    for _, y in weak:
        best = -np.inf
        for q in sorted(ways - {tuple(F[(y + j) % b])}, key=lambda q: -say(y, q))[:3]: X = G.copy(); X[up(y)] = q; best = max(best, S.lay(C, ready(X, odds), at, steps)[0] - base)
        if best >= least: out.append((y, best, line[y]))
    return sorted(out, key=lambda o: -o[1])
