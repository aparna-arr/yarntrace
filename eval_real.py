"""Held-out real photos. t131: lines + joins. v143: line recall + do joins stay in the right row."""
import sys, json, numpy as np, cv2; from yarn import *; from score import *
def run(net, out=None, scales=None):
    T = json.load(open('real_truth.json')); sp = json.load(open('real_split.json'))['test']; res = {}
    for k, t in T.items():
        im = cv2.imread(f'data/raw/{sp[k]}.jpg'); x, y, w, h = t['box']; m = 30; X, Y = max(x - m, 0), max(y - m, 0); c = im[Y:y + h + m, X:x + w + m]
        s = (scales or {}).get(k) or 13 / t['width']; R = trace(net, c, s)                # bring strands to ~13 px
        runs = [np.array(r) - [X, Y] for r in t['runs']]; mask = np.zeros(c.shape[:2], np.uint8)
        for r in runs: cv2.line(mask, *[tuple(int(v) for v in np.round(p)) for p in r], 1, int(t['width'] * .8))
        S = score(R, runs, t.get('links', []), t['width'], mask > 0)
        if 'row' in t:                                                                     # which row is each join end on?
            D = [dense(r) for r in runs]; F = R['fragments']; ok = n = 0
            def rowof(p): d = [np.hypot(*(q - p).T).min() for q in D]; return t['row'][int(np.argmin(d))] if min(d) < .5 * t['width'] else None
            for j in R['joins']:
                a, b = (rowof(F[i][0 if e == 0 else -1]) for i, e in (j['a'], j['b']))
                if a is None and b is None: continue
                n += 1; ok += a == b
            S = dict(line_recall=S['line_recall'], joins_touching_marked_rows=n, joins_staying_in_row=ok)
        res[k] = S
        if out: cv2.imwrite(f'{out}_{k}.png', draw(c, R, 6))
    return res
if __name__ == '__main__':
    torch.set_num_threads(4)
    for k, v in run(load(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None).items(): print(k, {a: round(float(b), 3) for a, b in v.items()})
