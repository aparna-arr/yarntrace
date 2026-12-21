"""Scores the stitch grid, legs and joins on examples/joins.json. python3 eval_joins.py <images folder> [dev|test] [out folder]"""
import sys, json, glob, numpy as np, cv2
from joins import join, score
from grid import trace, draw
D = json.load(open('examples/joins.json')); which = sys.argv[2] if len(sys.argv) > 2 else 'dev'
for d in D[which]:
    im = cv2.imread(glob.glob(f"{sys.argv[1]}/**/{d['id']}.jpg", recursive=True)[0]); x, y, w, h = d['box']; m = int(3 * d['width']); X, Y = max(0, x - m), max(0, y - m); c = im[Y:y + h + m, X:x + w + m]; t = [np.array(l, float) - [X, Y] for l in d['legs']]
    print(d['id'], d['joins_kind'], '\n   joins given the marked legs:', score(t, join(t, d['width']), t, d['joins'], d['width']))
    R = trace(c); F = R['fragments']; print(f"   all automatic, stitch {R['pitch']}:", score(F, R['joins'], t, d['joins'], d['width']))
    T = [np.array(c.shape[1::-1]) - f for f in F]; print('   by luck:', score(T, R['joins'], t, d['joins'], d['width']))
    if len(sys.argv) > 3: cv2.imwrite(f"{sys.argv[3]}/joins_{d['id'][:5]}.jpg", draw(c, R))
