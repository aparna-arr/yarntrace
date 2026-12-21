import sys, time, numpy as np, torch
from net import Net, loss
torch.set_num_threads(4); rng = np.random.default_rng(0); torch.manual_seed(0)
data, out, steps, init = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
X = np.load(data + '_x.npy', mmap_mode='r'); Y = np.load(data + '_y.npy', mmap_mode='r'); B, C = 8, 256
net = Net(init if 'resnet' in init else None)
if 'resnet' not in init: net.load_state_dict(torch.load(init, weights_only=True))
net = net.to(memory_format=torch.channels_last); lr = 1.5e-3 if 'resnet' in init else 5e-4
opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.1)
def batch():
    xs, ys = [], []
    for i in np.sort(rng.integers(0, len(X), B)):
        a, b = rng.integers(0, 320 - C + 1, 2); x = X[i, a:a + C, b:b + C].astype(np.float32) / 255; y = Y[i, :, a:a + C, b:b + C].astype(np.float32)
        y[:5] /= 127; y[5:7] /= 16; y[7] /= 127
        if rng.random() < .5: x = x[:, ::-1]; y = y[:, :, ::-1].copy(); y[4] *= -1; y[5] *= -1
        if rng.random() < .5: x = x[::-1]; y = y[:, ::-1].copy(); y[4] *= -1; y[6] *= -1
        if rng.random() < .5: x = x.transpose(1, 0, 2); y = y.transpose(0, 2, 1)[[0, 1, 2, 3, 4, 6, 5, 7]].copy(); y[3] *= -1
        xs.append(x[..., rng.permutation(3)].transpose(2, 0, 1).copy()); ys.append(y)
    return torch.from_numpy(np.stack(xs)).to(memory_format=torch.channels_last), torch.from_numpy(np.stack(ys))
net.train(); t0 = time.time(); m = 0
for k in range(steps):
    x, y = batch(); l = loss(net(x), y); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); sch.step(); m += l.item()
    if (k + 1) % 50 == 0: print(k + 1, round(m / 50, 4), f'{time.time() - t0:.0f}s', flush=True); m = 0
    if (k + 1) % 500 == 0: torch.save(net.state_dict(), out)
torch.save(net.state_dict(), out)
