import sys, numpy as np, torch; from yarn import *; from synth import make; from score import *
torch.set_num_threads(4); net = load(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 40; S = {}
for s in range(n):
    im, L, inf = make(900000 + s, 320); R = trace(net, im); l = [(k, 1, k + 1, 0) for k, v in enumerate(L['link']) if v]
    if not l: continue
    lab = np.concatenate([[0]] + [[np.hypot(*(r[-1] - r[0]))] for r in L['runs']]); w = inf['W'] * .34
    S.setdefault(inf['kind'], []).append(score(R, L['runs'], l, w))
for k, v in sorted(S.items()): print(f'{k:7}{len(v):3}', summary(v))
print('all       ', summary(sum(S.values(), [])))
