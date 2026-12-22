"""Does the traced string run where the yarn runs? Scores lace.trace against strands marked by eye (examples/lace_paths.json).

python3 eval_lace.py weights.pth 'swatch 2'=photo.jpg ...        The string is placed by the holes alone, so the strands are a check of their own.
"""
import json, pathlib, sys
import cv2, numpy as np

def hits(R, M, shift=(0, 0), near=.3, turn=25):
    """Which marked strands have a visible piece of the string on them: middle within `near` stitches, direction within `turn` degrees."""
    P = [np.asarray(p)[[0, -1]] + shift for p, _, _ in R['pieces']]; mid = np.array([p.mean(0) for p in P]); d = np.array([p[1] - p[0] for p in P]); a = np.arctan2(d[:, 1], d[:, 0]); M = np.array(M, float).reshape(-1, 2, 2); out = []
    for m in M: e = m[1] - m[0]; t = (a - np.arctan2(e[1], e[0]) + np.pi / 2) % np.pi - np.pi / 2; c = m.mean(0); s = np.clip(((c - mid) * d).sum(1) / ((d ** 2).sum(1) + 1e-9), -.5, .5)[:, None]; out.append(bool(((np.hypot(*(mid + s * d - c).T) < near * R['unit']) & (np.abs(t) < np.radians(turn))).any()))
    return np.array(out)

def chance(R, M, n=200):
    """The same with the string laid somewhere else: at least half a stitch off, at most two."""
    g = np.random.default_rng(0); r, a = g.uniform(.5, 2, n) * R['unit'], g.uniform(0, 2 * np.pi, n); return float(np.mean([hits(R, M, (x, y)).mean() for x, y in zip(r * np.cos(a), r * np.sin(a))]))

if __name__ == '__main__':
    import eval_legs, lace
    marks = json.loads((pathlib.Path(__file__).parent / 'examples' / 'lace_paths.json').read_text()); net = eval_legs.load(sys.argv[1])
    for a in sys.argv[2:]:
        name, path = a.split('=', 1); R = lace.trace(net, cv2.imread(path)); M = marks[name]['strands']
        if R is None: print(name, "can't tell"); continue
        h = hits(R, M); print(name, 'read as', R['name'], 'sure' if R['sure'] else 'not sure', 'stated', marks[name]['pattern'], f'strands {h.sum()} of {len(h)}, laid elsewhere {chance(R, M) * len(h):.1f}', 'missed', np.flatnonzero(~h).tolist())
