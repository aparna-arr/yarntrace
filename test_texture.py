"""The marks a built fabric would show are read back. This checks the reading against the known fabric; nothing is trained on it."""
import numpy as np, pytest
import build3d as b3, texture as tx, fabric3d as f3

def shown(faces, P=30., turn=5., lost=.15, seed=0):
    """Marks of a built piece as a photo would have them: scaled, turned, some missing, places a little off."""
    rng = np.random.default_rng(seed); X, T, S = b3.string(tx.piece(faces)); X[:, :2] -= X[:, :2].min(0); W = []; t = np.radians(turn); A = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) * P
    run = []
    for p, l, k in b3.seen(X, T, S, .3) + [(None, None, None)]:  # pieces that follow on from each other are one stretch of yarn to the eye
        if run and p is not None and np.linalg.norm(p[0, :2] - run[-1][-1]) < .12 and abs(np.linalg.norm(p[-1, :2] - run[0][0])) < 1.1: run.append(p[:, :2]); continue
        if run: q = np.concatenate(run); W.append((q[0], q[-1])) if np.linalg.norm(q[-1] - q[0]) > .3 else None
        run = [p[:, :2]] if p is not None else []
    W = np.array(W) @ A; c = W.mean(1) + rng.normal(0, .05 * P, (len(W), 2)); v = W[:, 1] - W[:, 0]; a = np.arctan2(v[:, 1], v[:, 0]) + rng.normal(0, .1, len(W)); keep = rng.random(len(W)) > lost; lo = [c[:, 0].min(), c[:, 1].max()]
    return (c - lo)[keep], a[keep], np.ones(keep.sum()), P * 1.1, *np.ptp(c, 0)[::-1]

R, C = np.mgrid[:16, :14]
@pytest.mark.parametrize('faces, want', [(0 * R, 'knit stitches only; purl columns sunk between them would not show'), (0 * R + 1, None), (C // 2 % 2, 'ribbing: k2, p2'), (C % 2, 'ribbing: k1, p1'), (R % 2, 'garter stitch, stretched'), ((R + C) % 2, 'seed stitch'), (R // 3 % 2, None)])
def test_reads_back(faces, want):
    K = tx.read(*shown(faces)); assert K['sure'], K['name']
    if want: assert K['name'].split(' to ')[0] == want
    F = K['faces'][2:-2, 2:-2]; best = max((F == faces[i:i + F.shape[0], j:j + F.shape[1]]).mean() for i in range(16 - F.shape[0] + 1) for j in range(14 - F.shape[1] + 1)); assert best > .95

def test_wrong_stitch_stands_out():
    """One purl that should be a knit is reported, in its place, and nothing else is."""
    faces = (C // 2 % 2).copy(); faces[8, 6] ^= 1; K = tx.read(*shown(faces, lost=0.)); assert K['name'].split(' to ')[0] == 'ribbing: k2, p2'; lo = np.array(K['start'])
    assert [tuple(k - lo) in {(6, 8), (6, 9)} for k in K['odd']] == [True] and not tx.read(*shown(C // 2 % 2, lost=0.))['odd']

def tucked(k, p, hide, cols=20, rows=16):
    """Marks of ribbing drawn together: of every p purl columns, `hide` stitches lie behind the knit ones, half on each side."""
    faces = np.tile((np.arange(cols) % (k + p) >= k).astype(int), (rows, 1)); c, a, w, P, H, W = shown(faces, turn=0., lost=.1); size = 30.; x = c[:, 0] / size; r = np.floor(x / (k + p)); u = x - r * (k + p); seen = (u < k) | ((u > k + hide / 2) & (u < k + p - hide / 2)); u = np.where(u > k, u - hide / 2, u)
    c = np.c_[(r * (k + p - hide) + u) * size, c[:, 1]][seen]; return c, a[seen], w[seen], P, H, float(np.ptp(c[:, 0]))

@pytest.mark.parametrize('k, p, hide, want', [(2, 2, 1.2, ['ribbing: k2, p2', 'ribbing: k2, p1 to 2']), (3, 3, 1.2, ['ribbing: k3, p2 to 3', 'ribbing: k3, p3', 'ribbing: k3, p3 to 4'])])
def test_purl_columns_behind_the_knit_ones(k, p, hide, want):
    K = tx.read(*tucked(k, p, hide)); assert K['name'] in want, (K['name'], K['widths'])

def test_ruler_goes_there_and_back():
    W = np.array([[1, 0, 1], [1, 0, 1], [.2, .8, 1], [.5, 0, .5]]); W[:, 0] /= W[:, 0].mean(); there, back = tx.ruler(W); u = np.linspace(-7.9, 9.9, 200); assert np.allclose(there(back(u)), u) and not tx.behind(W, back(u) + 1e-7).any()
    i = np.linspace(-4, 8, 4001); assert np.abs(np.diff(there(i))).max() < .02          # one string: no jumps where it goes behind

def test_noise_is_not_knitting():
    rng = np.random.default_rng(1); K = tx.read(rng.random((300, 2)) * [400, -400], rng.random(300) * np.pi, np.ones(300), 30., 400, 400); assert K is None or not K['sure']

def test_string_is_one_and_holds():
    for faces in (C[:5, :5] % 2, (R + C)[:5, :5] % 2): X, T, S = b3.string(tx.piece(faces)); assert f3.one_strand(X, f3.crossings(X, T))

def test_upside_down():
    c, a, w, p, H, W = shown((C % 4 == 3).astype(int)); A = tx.read(c, a, w, p, H, W); B = tx.read(np.array([W, -H]) - c, a, w, p, H, W); assert A['name'].split(' to ')[0] == B['name'].split(' to ')[0] == 'ribbing: k3, p1' and not A['down'] and B['down']

def test_a_repeat_only_partly_in_the_photo_still_gets_a_name():
    k, p = (-9., False), (9., False); assert tx.name((9., 2, 2, {(0, 0): k, (0, 1): p, (1, 0): p, (1, 1): k}), .7) == 'seed stitch' and tx.name((9., 2, 2, {(0, 0): k, (0, 1): p, (1, 0): p}), .7).startswith('repeat of 2')

def test_marks_on_the_strands_of_plied_yarn(monkeypatch):
    """Close up the network marks the strands, which slant across the yarn to one side all over. The first reading then isn't sure and the twist has to be taken out."""
    c, a, w, p, H, W = shown(C // 2 % 2, turn=0.); monkeypatch.setattr(tx, 'marks', lambda *_: (c, a + np.radians(28), w, p)); R = tx.trace(None, np.random.default_rng(0).integers(100, 130, (int(H), int(W), 3), np.uint8), p); assert R['sure'] and R['name'].split(' to ')[0] in ('ribbing: k2, p2', 'ribbing: k2, p1')

def test_columns_leaning_far_over_are_not_believed():
    K = tx.read(*shown(0 * R, turn=36.)); assert not K or not K['sure']

def test_two_sizes_that_disagree_give_no_answer(monkeypatch):
    """The large size says garter, not surely enough; the likely size says something else."""
    say = {80.: dict(sure=True, share=.5, nats=60., name='garter stitch, stretched'), 50.: dict(sure=True, share=.48, nats=40., name='rows'), 51.: dict(sure=True, share=.48, nats=40., name='garter stitch, stretched')}
    monkeypatch.setattr(tx, 'marks', lambda net, im, z: (np.zeros((20, 2)), np.zeros(20), np.ones(20), z)); monkeypatch.setattr(tx, 'read', lambda c, a, w, z, *_: dict(say[z]))
    for small, sure in ((50., False), (51., True)): assert tx.whole([tx.marks(None, None, z) for z in (80., small)], 9, 9)['sure'] == sure

@pytest.mark.parametrize('faces, row', [((C + (R > 7)) % 2, 8), ((C + 2 * (R > 6)) // 2 % 2, 7), (C % 2, None), (C // 2 % 2, None), (0 * R, None), (R % 2, None), ((R + C) % 2, None)])
def test_ribbing_out_of_step(faces, row):
    """Knit and purl swap from one row on. Found in its place, and not where there is none."""
    import step
    K = step.read(*shown(faces, turn=2.))
    if row is None: assert K is None; return
    assert abs(K['step']['row'] - row) <= 1 and ', out of step by ' in K['name']; F, n = K['faces'], K['step']['row']; assert (F[:n] == F[0]).all() and (F[n:] == F[-1]).all() and (F[0] != F[-1]).all()
    assert f3.one_strand(K['X'], f3.crossings(K['X'], K['T'])) if len(K['X']) < 1500 else True

def test_ribbing_in_a_wedge_is_no_wider_ribbing():
    """k1, p1 with its purl columns out of sight, in a wedge with purl fabric round it: columns that are knit below and purl above aren't sunk purl columns, and that is no repeat."""
    E = lambda knit: {(i, j): np.array([5., -4.]) if knit(i, j) else np.array([-4., 5.]) for i in range(16) for j in range(16)}
    for knit in (lambda i, j: abs(i - 7.5) < 7.5 - j / 3, lambda i, j: i % 8 < 6 or j < 8): e = E(knit); assert all(tx.mixed(o, e) or o[1] * o[2] == 0 or not any(s for _, s in o[3].values()) for o in tx.pattern(e)[:1])
    sunk = {(i, j): np.array([5., -4.]) if i % 8 < 6 else np.array([-2., -1.]) for i in range(16) for j in range(16)}; o = tx.pattern(sunk)[0]; assert o[1:3] == (8, 1) and not tx.mixed(o, sunk)
    half = {(i, j): np.array([5., -9.]) if i % 8 < 6 or j < 8 else np.array([-9., 5.]) for i in range(16) for j in range(16)}; o = next(o for o in tx.pattern(half) if o[1:3] == (8, 1)); assert tx.mixed(o, half)

def test_plain_fabric_with_another_texture_beside_it():
    E = {(i, j): np.array([-4., 5.]) if i > 9 and j > 7 else np.array([5., -4.]) for i in range(16) for j in range(16)}; o = (9., 1, 1, {(0, 0): (-9., False)}); assert tx.patch_of_other(o, E) == (10, 16, 8, 16)
    rng = np.random.default_rng(0); assert tx.patch_of_other(o, {(i, j): np.array([5., -4.]) + rng.normal(0, 3, 2) for i in range(16) for j in range(16)}) is None

def test_no_ribbing_from_the_gap_between_knit_columns():
    """A real photo of plain knitting: columns drawn together in threes, a repeat of five."""
    knit, purl, gap = [1., 0., 1.], [1., 0., 1.], [.17, 0., .12]; of = lambda P: (0., len(P), 1, {(i, 0): (1. if p else -1., False) for i, p in enumerate(P)})
    assert not tx.drawn_in(of([0, 0, 0, 1, 0]), np.array([knit, purl, gap])) and not tx.drawn_in(of([0, 0, 1]), np.array([knit, knit, gap])) and tx.drawn_in(of([0, 1, 1]), np.array([knit, purl, gap])) and tx.drawn_in(of([0, 0]), np.array([knit, gap])) and tx.drawn_in(of([0, 1]), None)
