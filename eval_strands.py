"""Scores strands.py on the held-out hand-marked photos. python3 eval_strands.py <folder of photos named by Open Images id> [out folder]"""
import sys, json, os, numpy as np, cv2
from strands import find, draw, photo_width
from legs import legs, chance
T, sp = json.load(open('real_truth.json')), json.load(open('real_split.json'))['test']
for k, t in T.items():
    im = cv2.imread(os.path.join(sys.argv[1], sp[k].split('_')[1] + '.jpg')); x, y, w, h = t['box']; m = 30; X, Y = max(x - m, 0), max(y - m, 0)
    c = im[Y:y + h + m, X:x + w + m]; runs = [np.array(r, float) - [X, Y] for r in t['runs']]
    for name, wd in (('own width estimate', photo_width(im)), ('width given', t['width'])):
        R = find(c, wd); F = R['fragments']; a, b = legs(F, runs, t['width']), chance(F, runs, t['width'], c.shape[1::-1])
        print(f"{k} {name} {R['width']:.0f}px (marked {t['width']}): covered {a['covered']:.2f} (chance {b['covered']:.2f}), one strand {a['on_one']}/{a['n']} ({b['on_one']:.1f}), strand of its own {a['own']}/{a['n']} ({b['own']:.1f})")
    if len(sys.argv) > 2:
        z = 6; v = cv2.resize(c, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC); v2 = draw(v, dict(width=wd * 3, fragments=[f * z for f in F]))
        for r in runs: cv2.polylines(v, [np.int32(r * z)], False, (255, 255, 0), 3, cv2.LINE_AA)
        cv2.imwrite(os.path.join(sys.argv[2], k + '.jpg'), np.hstack([v, v2]))
