"""Scores strands against hand-marked legs. A leg is found if one strand follows it and is not merged with its neighbours."""
import numpy as np
from score import dense

def legs(frags, truth, w, cover=.6, over=1.6):
    """share of leg length on any strand; legs on one strand; legs on one strand of their own"""
    F = [dense(f) for f in frags if len(f) > 1]; on, one, own = [], 0, 0
    for t in truth:
        t = dense(t); u = np.gradient(t, axis=0); u /= np.hypot(*u.T)[:, None]; any_, best = np.zeros(len(t), bool), (0, 0)
        for f in F:
            d = np.hypot(*(t[:, None] - f[None]).transpose(2, 0, 1)); j = d.argmin(1); v = np.gradient(f, axis=0); v /= np.hypot(*v.T)[:, None] + 1e-9
            hit = (d.min(1) < .4 * w) & (np.abs((v[j] * u).sum(1)) > .85); any_ |= hit; best = max(best, (hit.mean(), -len(f)))
        on.append(any_.mean()); one += best[0] >= cover; own += best[0] >= cover and -best[1] <= over * len(t)
    return dict(covered=float(np.mean(on)), on_one=one, own=own, n=len(truth))

def chance(frags, truth, w, size):
    """The same score with the strands mirrored and turned: what crowded lines get by luck."""
    W, H = size; m = [lambda f: [W, 0] + f * [-1, 1], lambda f: [0, H] + f * [1, -1], lambda f: [W, H] - f]
    s = [legs([g(np.asarray(f, float)) for f in frags], truth, w) for g in m]; return {k: float(np.mean([a[k] for a in s])) for k in s[0]}
