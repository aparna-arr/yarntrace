"""Is the string followed correctly? python3 eval_follow.py <weights> <folder> [<folder> ...] [out folder starting with out=]
Truth: runs of legs marked by hand on photos kept out of training, where the row can be told from the picture itself (a row in its own colour) or was marked with
its joins before this was written. A step is right if the string goes from one marked leg to the next with nothing between, joined at the right end."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, numpy as np, cv2, torch
import eval_legs, legnet, follow

def runs():
    F = {}
    for f in ('fresh', 'check'):
        for d in json.load(open(f'examples/legs_{f}.json')): F.setdefault(d['id'], []).append(d)
    out = []; g = lambda d, *R: [[np.array(d['legs'][i], float) for i in r] for r in R]
    d = F['Stockinette_example_front'][0]; out.append((d['id'], 'colour stripes', d['width'], g(d, range(8), range(8, 16), range(16, 24))))
    for d, r in zip(F['0df7cff79a47aeeb'], ([2, 3, 4, 5], range(7))): out.append((d['id'], 'one white row', d['width'], g(d, r)))
    d = F['58955dd1443d208c'][0]; out.append((d['id'], 'plain above ribbing', d['width'], g(d, [2, 6, 9, 15, 17], [3, 7, 10, 13, 18, 19, 21])))
    for d in eval_legs.T:
        J = d['joins']; nx = {}
        for a, b, c, e in J: nx.setdefault(a, []).append(c); nx.setdefault(c, []).append(a)
        R, done = [], set()
        for s in sorted(nx, key=lambda k: len(nx[k])):
            if s in done: continue
            r = [s]; done.add(s)
            while (n := [x for x in nx[r[-1]] if x not in done]): r.append(n[0]); done.add(n[0])
            R.append(r)
        if R: out.append((d['id'], 'joins marked', d['width'], [[np.array(d['legs'][i], float) for i in r] for r in R]))
    return out

def steps(R, run):
    """-> per step: right, wrong (the string goes elsewhere), none (the string does not pass over the leg). The string counts, seen or inferred."""
    C, U, at = [], [], []
    for n, l in enumerate(R['loops']):
        P = R['X'][R['T'] == n][:24, :2]; C += [P[6], P[18]]; U += [P[8] - P[4], P[20] - P[16]]                    # the middles of the two legs, in yarn order
    C, U = np.array(C).reshape(-1, 2), np.array(U).reshape(-1, 2)
    for t in run:
        a, b = t[0], t[-1]; m = (a + b) / 2; d = (m - C); far = np.hypot(d @ R['across'] / R['P'], d @ R['down'] / R['Q']) if len(C) else np.array([9.]); k = int(far.argmin()); ok = far[k] < .3
        lean = lambda v: np.sign((v @ R['across']) * (v @ R['down'])); at.append(k if ok and lean(U[k]) == lean(b - a) else None)
    r = []
    for a, b in zip(at, at[1:]): r.append('none' if a is None or b is None else 'right' if abs(a - b) == 1 and R['loops'][a // 2]['row'] == R['loops'][b // 2]['row'] else 'wrong')
    return r

def one(job):
    n, weights, dirs, out = job; torch.set_num_threads(1); net = eval_legs.load(weights); i, why, w, TR = runs()[n]
    im = cv2.imread(next(f for d in dirs for f in glob.glob(f'{d}/**/{i}.jpg', recursive=True))); A = np.array([[l[0], l[-1]] for r in TR for l in r]); m = 5 * w; lo = np.maximum(A.min((0, 1)) - m, 0).astype(int); hi = (A.max((0, 1)) + m).astype(int); c = im[lo[1]:hi[1], lo[0]:hi[0]]
    R = follow.trace(net, c); K = follow.check(R); S = [steps(R, [t - lo for t in r]) for r in TR]
    if out: cv2.imwrite(f'{out}/follow{n}.jpg', follow.draw(c, R) if len(R['X']) else c)
    return f"{i[:12]:12s} {why:20s}", R, K, S

if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    out = [a[4:] for a in sys.argv if a.startswith('out=')]; dirs = [a for a in sys.argv[2:] if not a.startswith('out=')]; N = len(runs())
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(one, [(n, sys.argv[1], dirs, out[0] if out else None) for n in range(N)]))
    for what, pick in (('all readings', lambda R: True), ('readings the tracer is sure of', lambda R: R.get('sure', 0) >= follow.SURE)):
        S = [s for _, R, _, SS in res if pick(R) for s in SS]; f = [x for s in S for x in s]
        if what[0] == 'a':
            for name, R, K, SS in res: print(name, f"{len(R['loops'])} loops, P {R.get('P', 0):.0f} Q {R.get('Q', 0):.0f}, sure {R.get('sure', 0):.2f}, legs seen {K['clear']:.0%} clearly {K['seen'] - K['clear']:.0%} faintly, ravels {K['ravels'] and not K['bad']}; right/all per row: " + ' '.join(f"{s.count('right')}/{len(s)}" + (f" ({s.count('wrong')} wrong)" if 'wrong' in s else '') for s in SS))
        print(f"{what}: {f.count('right')} steps right, {f.count('wrong')} wrong, {f.count('none')} not followed; rows without a slip: {sum(set(s) == {'right'} for s in S)} of {len(S)}")
