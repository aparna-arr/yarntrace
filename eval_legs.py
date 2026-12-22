"""Learned legs against the hand-written rules on the photos kept out of training. python3 eval_legs.py <images folder> <weights> [out folder]
The stitch size always comes from grid.py, never from the marks."""
import sys, json, glob, numpy as np, cv2, torch
import grid, legnet
from joins import score
from legs import legs, chance
D = json.load(open('examples/joins.json')); Q = json.load(open('real_truth.json')); sp = json.load(open('real_split.json'))['test']
T = [dict(id=sp[k].split('_')[1], width=q['width'], box=q['box'], legs=q['runs'], joins=q.get('links', [])) for k, q in Q.items()] + D['test']

if __name__ == '__main__':
    torch.set_num_threads(4); net = legnet.LegNet(); net.load_state_dict(torch.load(sys.argv[2], weights_only=True)); net.eval(); tot = {}
    for d in T:
        im = cv2.imread(glob.glob(f"{sys.argv[1]}/**/{d['id']}.jpg", recursive=True)[0]); x, y, w, h = d['box']; m = int(3 * d['width']); X, Y = max(0, x - m), max(0, y - m); c = im[Y:y + h + m, X:x + w + m]; t = [np.array(l, float) - [X, Y] for l in d['legs']]
        G = grid.trace(c); print(d['id'], 'stitch', G['pitch'], len(t), 'marked legs,', len(d['joins']), 'marked joins')
        for n, R in (('rules', G), ('learned', legnet.trace(net, c, G))):
            F = R['fragments']; s = score(F, R['joins'], t, d['joins'], d['width']); own, luck = legs(F, t, d['width'])['own'], chance(F, t, d['width'], c.shape[1::-1])['own']; a = tot.setdefault(n, np.zeros(7)); a += [own, luck, len(t), s['right'], s['wrong'], len(d['joins']), len(F)]
            print(f"   {n:8s} legs {own}/{len(t)} (luck {luck:.1f})  joins {s['right']} right {s['wrong']} wrong  {len(F)} drawn")
            if len(sys.argv) > 3: cv2.imwrite(f"{sys.argv[3]}/{n}_{d['id'][:5]}.jpg", grid.draw(c, R))
    for n, a in tot.items(): print(f'{n}: legs {a[0]:.0f}/{a[2]:.0f} (luck {a[1]:.1f}), joins {a[3]:.0f} right {a[4]:.0f} wrong of {a[5]:.0f}, {a[6]:.0f} drawn')
