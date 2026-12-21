import sys, numpy as np, cv2, multiprocessing as mp
from synth import make
SZ = 320
def one(s):
    im, L, _ = make(s, SZ); c = np.clip(cv2.GaussianBlur(L['cen'].astype(np.float32), (0, 0), 1.2) * 3, 0, 1)
    t = np.zeros((8, SZ, SZ), np.int8); t[0] = L['yarn'] * 127; t[1] = c * 127; t[2] = np.clip(L['end'], 0, 1) * 127; t[3:5] = L['ori'] * 127; t[5:7] = np.clip(L['hop'], -127, 127); t[7] = L['hw'] * 127
    return im, t
if __name__ == '__main__':
    out, n, s0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    I = np.lib.format.open_memmap(out + '_x.npy', 'w+', np.uint8, (n, SZ, SZ, 3)); T = np.lib.format.open_memmap(out + '_y.npy', 'w+', np.int8, (n, 8, SZ, SZ))
    with mp.Pool(4) as p:
        for i, (a, b) in enumerate(p.imap(one, range(s0, s0 + n), 8)): I[i] = a; T[i] = b
