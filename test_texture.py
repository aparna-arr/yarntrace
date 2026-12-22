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
    if want: assert K['name'] == want
    F = K['faces'][2:-2, 2:-2]; best = max((F == faces[i:i + F.shape[0], j:j + F.shape[1]]).mean() for i in range(16 - F.shape[0] + 1) for j in range(14 - F.shape[1] + 1)); assert best > .95

def test_wrong_stitch_stands_out():
    """One purl that should be a knit speaks against the ribbing more than any other stitch away from the edge. On real photos sound stitches do so too now and then, so only strong cases are reported."""
    faces = (C // 2 % 2).copy(); faces[8, 6] ^= 1; K = tx.read(*shown(faces, lost=0.)); assert K['name'] == 'ribbing: k2, p2'; lo = np.array(K['start']); hi = lo + K['faces'].shape[::-1]
    against = {k: (e[1] - e[0]) * (1 if tx.at(K['repeat'], *k)[0] < 0 else -1) for k, e in K['E'].items() if (np.array(k) > lo + 1).all() and (np.array(k) < hi - 2).all()}; k = max(against, key=against.get); assert against[k] > 5 and tuple(k - lo) in {(6, 8), (6, 9)}

def test_noise_is_not_knitting():
    rng = np.random.default_rng(1); K = tx.read(rng.random((300, 2)) * [400, -400], rng.random(300) * np.pi, np.ones(300), 30., 400, 400); assert K is None or not K['sure']

def test_string_is_one_and_holds():
    for faces in (C[:5, :5] % 2, (R + C)[:5, :5] % 2): X, T, S = b3.string(tx.piece(faces)); assert f3.one_strand(X, f3.crossings(X, T))

def test_upside_down():
    c, a, w, p, H, W = shown((C % 4 == 3).astype(int)); A = tx.read(c, a, w, p, H, W); B = tx.read(np.array([W, -H]) - c, a, w, p, H, W); assert A['name'] == B['name'] == 'ribbing: k3, p1' and not A['down'] and B['down']
