"""Scores a trace against truth: runs (visible polylines) and links [(run, end, run, end)]."""
import numpy as np
from scipy.spatial import cKDTree
def dense(s):
    s = np.asarray(s, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(s, axis=0).T))]; t = np.arange(0, d[-1] + .5, 1.); return np.stack([np.interp(t, d, s[:, k]) for k in (0, 1)], 1)
def score(R, runs, links, width, region=None):
    """width: strand width, px. region: boolean mask, only predictions inside count."""
    ins = lambda p: region is None or (0 <= int(p[1]) < region.shape[0] and 0 <= int(p[0]) < region.shape[1] and region[int(p[1]), int(p[0])])
    T = np.vstack([dense(r) for r in runs]); P = [dense(f) for f in R['fragments'] if len(f) > 1]; P = np.vstack(P) if P else np.zeros((1, 2)) - 999
    Pin = np.array([p for p in P if ins(p)]).reshape(-1, 2); tol = .5 * width
    rec = np.mean(cKDTree(P).query(T)[0] < tol); pre = np.mean(cKDTree(T).query(Pin)[0] < tol) if len(Pin) else 0.
    F = R['fragments']; e = lambda t: np.asarray(F[t[0]][0 if t[1] == 0 else -1]); r = lambda i, k: np.asarray(runs[i][0 if k == 0 else -1], float)
    G = [(r(a, b), r(c, d)) for a, b, c, d in links]; Q = [(e(j['a']), e(j['b'])) for j in R['joins']]; Q = [q for q in Q if ins(q[0]) and ins(q[1])]
    D = np.array([[min(max(np.hypot(*(g[0] - q[0])), np.hypot(*(g[1] - q[1]))), max(np.hypot(*(g[0] - q[1])), np.hypot(*(g[1] - q[0])))) for q in Q] for g in G]).reshape(len(G), len(Q)); ok = D < 1.0 * width
    from scipy.optimize import linear_sum_assignment
    n = int(ok[linear_sum_assignment(-ok.astype(int))].sum()) if ok.size else 0
    return dict(line_precision=pre, line_recall=rec, join_ok=n, join_true=len(G), join_pred=len(Q))
def summary(S):
    a = lambda k: np.mean([s[k] for s in S]); n, t, p = (sum(s[k] for s in S) for k in ('join_ok', 'join_true', 'join_pred'))
    return f"line precision {a('line_precision'):.3f} recall {a('line_recall'):.3f} | joins precision {n / max(p, 1):.3f} recall {n / max(t, 1):.3f} ({n}/{t} true, {p} predicted)"
