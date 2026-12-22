"""Trains legnet.py. python3 train_legs.py <examples/legs_train.json> <folder of photos> <resnet18 weights> <out.pth> [steps] [folder of photos without knitting]"""
import sys, json, glob, time, numpy as np, cv2, torch
from legnet import LegNet, targets, loss, PITCH
C, B = 192, 12

def load(ann, folder):
    S, none = [], []
    for d in json.load(open(ann)):
        im = cv2.imread(glob.glob(f"{folder}/**/*{d['id']}.jpg", recursive=True)[0])
        if 'none' in d: x, y, s = d['none']; none.append(im[y:y + s, x:x + s]); continue
        L = np.array([[l[0], l[-1]] for l in d['legs']] or np.zeros((0, 2, 2)), float); Z = [np.array(d.get(k) or np.zeros((0, 2, 2)), float) for k in ('bars', 'no')]; A = np.concatenate([L, *Z]); m = int(4 * d['pitch']); lo = np.maximum(A.min((0, 1)).astype(int) - m, 0); hi = A.max((0, 1)).astype(int) + m
        S.append((im[lo[1]:hi[1], lo[0]:hi[0]], [L - lo, *(z - lo for z in Z)], d['width'], d['pitch']))
    return S, none

def sample(rng, S, plain):
    if plain and rng.random() < .15:
        im = plain[rng.integers(len(plain))]; z = rng.uniform(.5, 1.5); s = int(C / z); y, x = (rng.integers(0, max(1, n - s)) for n in im.shape[:2]); return tone(rng, cv2.resize(im[y:y + s, x:x + s], (C, C))), np.r_[np.zeros((6, C // 4, C // 4), np.float32), np.ones((1, C // 4, C // 4), np.float32)]
    im, L, w, p = S[rng.choice(len(S), p=P)] if (P := getattr(sample, 'p', None)) is not None else S[rng.integers(len(S))]; z = PITCH / p * np.exp(rng.normal(0, .17)); a = rng.uniform(0, 2 * np.pi); sq = np.exp(rng.normal(0, .12)); f = rng.choice([-1, 1]); A = np.concatenate(L); c = A[rng.integers(len(A))].mean(0) + rng.normal(0, 1.2 * p, 2)
    A = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ np.diag([z * sq * f, z / sq]); sh = rng.normal(0, .1); A = A @ np.array([[1, sh], [0, 1]]); M = np.c_[A, C / 2 - A @ c]
    g = im if z > .7 else cv2.GaussianBlur(im, (0, 0), .4 / z); x = cv2.warpAffine(g, M, (C, C), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT); T = [l @ A.T + M[:, 2] for l in L]; T = [l[((l > -10) & (l < C + 10)).all((1, 2))] for l in T]
    return tone(rng, x), targets(T[0], C, C, w * z, bars=T[1], no=T[2])

def tone(rng, x):
    x = x.astype(np.float32) / 255
    if rng.random() < .5: x = x[..., rng.permutation(3)]
    if rng.random() < .25: x = np.repeat(x.mean(2, keepdims=True), 3, 2)
    if rng.random() < .15: x = 1 - x if rng.random() < .3 else x
    x = (x - .5) * rng.uniform(.5, 1.4) + .5 + rng.normal(0, .12) + rng.normal(0, .05, 3); s = rng.uniform(0, 1.6)
    if s > .5: x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), s)
    n = rng.normal(0, rng.uniform(0, .05), x.shape) if rng.random() < .5 else 0; return np.clip(x + n, 0, 1).astype(np.float32)

if __name__ == '__main__':
    torch.set_num_threads(4); torch.manual_seed(0); rng = np.random.default_rng(0); S, none = load(sys.argv[1], sys.argv[2]); steps = int(sys.argv[5]) if len(sys.argv) > 5 else 800
    q = np.array([2. if len(s[1][1]) else 1. for s in S]); sample.p = q / q.sum()                          # crops with bars twice as often
    plain = none + [cv2.imread(f) for f in glob.glob(sys.argv[6] + '/*.jpg')] if len(sys.argv) > 6 else none; print(len(S), 'crops', sum(len(s[1][0]) for s in S), 'legs', sum(len(s[1][1]) for s in S), 'bars', len(plain), 'without knitting', flush=True)
    W = torch.load(sys.argv[3], weights_only=True); net = LegNet(None if 'mu' in W else sys.argv[3])
    if 'mu' in W:                                                # carry on from earlier weights
        w = net.state_dict(); w.update({k: v if v.shape == w[k].shape else torch.cat([v, w[k][len(v):]]) for k, v in W.items()}); net.load_state_dict(w)
    net = net.to(memory_format=torch.channels_last); new = [p for n, p in net.named_parameters() if n[0] in 'uo']; old = [p for n, p in net.named_parameters() if n[0] not in 'uo']
    opt = torch.optim.AdamW([dict(params=old, lr=2e-4), dict(params=new, lr=1.5e-3)], weight_decay=.02); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-4, 1.5e-3], total_steps=steps, pct_start=.1); m, t0 = 0, time.time(); net.train()
    for k in range(steps):
        x, y = zip(*(sample(rng, S, plain) for _ in range(B))); x = torch.from_numpy(np.stack(x).transpose(0, 3, 1, 2).copy()).to(memory_format=torch.channels_last); l = loss(net(x), torch.from_numpy(np.stack(y)))
        opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step(); m += l.item()
        if (k + 1) % 50 == 0: print(k + 1, round(m / 50, 3), f'{time.time() - t0:.0f}s', flush=True); m = 0; torch.save(net.state_dict(), sys.argv[4])
