"""Learned legs against the hand-written rules on the photos kept out of training. python3 eval_legs.py <images folder> <weights> [out folder] [fresh | check]
fresh, check: score examples/legs_fresh.json (photos marked before any network saw them) or legs_check.json (the earlier such set, since used for choosing).
The stitch size is always found from the photo, never taken from the marks."""
import sys, json, glob, numpy as np, cv2, torch
import grid, legnet
from joins import score
from legs import legs, chance
D = json.load(open('examples/joins.json')); Q = json.load(open('real_truth.json')); sp = json.load(open('real_split.json'))['test']
T = [dict(id=sp[k].split('_')[1], width=q['width'], box=q['box'], legs=q['runs'], joins=q.get('links', [])) for k, q in Q.items()] + D['test']

def load(f):
    net = legnet.LegNet(); W = torch.load(f, weights_only=True); w = net.state_dict()
    for k, v in W.items(): w[k] = v if v.shape == w[k].shape else torch.cat([v, w[k][len(v):] * 0 - (4 if v.dim() == 1 else 0)])        # rounds 1 and 2 knew no bars
    net.load_state_dict(w); return net.eval()

def fresh(folder, files, out, which):
    nets = {f: load(f) for f in files.split(',')}; tot = {}
    for i, d in enumerate(json.load(open(f'examples/legs_{which}.json'))):
        im = cv2.imread(f"{folder}/{d['id']}.jpg"); x, y, w, h = d['box']; m = w // 2; X, Y = max(0, x - m), max(0, y - m); c = im[Y:y + h + m, X:x + w + m]; L, B = ([np.array(l, float) - [X, Y] for l in d[k]] for k in ('legs', 'bars')); G = grid.trace(c); print(d['id'], 'stitch', G['pitch'])
        for n, R in [('rules', G)] + [(f, legnet.trace(v, c)) for f, v in nets.items()]:
            F, K = R['fragments'], R.get('bars', []); own = lambda A, T: legs(A, T, d['width'])['own'] if A and T else 0; luck = chance(F + K, L + B, d['width'], c.shape[1::-1])['own'] if F + K else 0
            r = [own(F, L), len(L), own(K, B), len(B), own(F + K, L + B), luck, len(F + K)]; tot[n] = tot.get(n, 0) + np.array(r, float); print(f'   {n[-12:]:12s} legs {r[0]}/{r[1]}  bars {r[2]}/{r[3]}  either way {r[4]} (luck {luck:.1f})  {r[6]} drawn, stitch {np.hypot(*R["pitch"]):.0f}')
            if out: g = grid.draw(c, dict(R, joins=[])); [cv2.polylines(g, [np.round(l * g.shape[0] / c.shape[0]).astype(int)], True, (0, 220, 0), 2, 16) for l in K]; cv2.imwrite(f'{out}/fresh{i}_{n[-8:-4]}.jpg', g)
    for n, a in tot.items(): print(f'{n}: legs {a[0]:.0f}/{a[1]:.0f}, bars {a[2]:.0f}/{a[3]:.0f}, either way {a[4]:.0f}/{a[1] + a[3]:.0f} (luck {a[5]:.1f}), {a[6]:.0f} drawn')

if __name__ == '__main__':
    if len(sys.argv) > 4: fresh(*sys.argv[1:5]); sys.exit()
    torch.set_num_threads(4); net = load(sys.argv[2]); tot = {}
    for d in T:
        im = cv2.imread(glob.glob(f"{sys.argv[1]}/**/{d['id']}.jpg", recursive=True)[0]); x, y, w, h = d['box']; m = int(3 * d['width']); X, Y = max(0, x - m), max(0, y - m); c = im[Y:y + h + m, X:x + w + m]; t = [np.array(l, float) - [X, Y] for l in d['legs']]
        G = grid.trace(c); print(d['id'], 'stitch', G['pitch'], len(t), 'marked legs,', len(d['joins']), 'marked joins')
        for n, R in (('rules', G), ('learned', legnet.trace(net, c))):
            F = R['fragments']; s = score(F, R['joins'], t, d['joins'], d['width']); own, luck = legs(F, t, d['width'])['own'], chance(F, t, d['width'], c.shape[1::-1])['own']; a = tot.setdefault(n, np.zeros(7)); a += [own, luck, len(t), s['right'], s['wrong'], len(d['joins']), len(F)]
            print(f"   {n:8s} legs {own}/{len(t)} (luck {luck:.1f})  joins {s['right']} right {s['wrong']} wrong  {len(F)} drawn")
            if len(sys.argv) > 3: cv2.imwrite(f"{sys.argv[3]}/{n}_{d['id'][:5]}.jpg", grid.draw(c, R))
    for n, a in tot.items(): print(f'{n}: legs {a[0]:.0f}/{a[2]:.0f} (luck {a[1]:.1f}), joins {a[3]:.0f} right {a[4]:.0f} wrong of {a[5]:.0f}, {a[6]:.0f} drawn')
