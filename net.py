"""U-Net on an ImageNet ResNet-18. Channels: 0 yarn, 1 centreline, 2 dive point, 3-4 direction (cos2a, sin2a), 5-6 hop (px/16)."""
import torch, torch.nn as nn, torch.nn.functional as F, torchvision

class Up(nn.Module):
    def __init__(s, i, k, o):
        super().__init__(); s.c = nn.Sequential(nn.Conv2d(i + k, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
    def forward(s, x, k): return s.c(torch.cat([F.interpolate(x, size=k.shape[-2:], mode='bilinear', align_corners=False), k], 1))

class Net(nn.Module):
    def __init__(s, weights=None):
        super().__init__(); r = torchvision.models.resnet18(weights=None)
        if weights: r.load_state_dict(torch.load(weights, weights_only=True))
        s.s0 = nn.Sequential(r.conv1, r.bn1, r.relu); s.pool = r.maxpool; s.l = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        s.u = nn.ModuleList([Up(512, 256, 160), Up(160, 128, 96), Up(96, 64, 64), Up(64, 64, 48)]); s.out = nn.Conv2d(48, 7, 1)
        s.register_buffer('mu', torch.tensor([.406, .456, .485])[None, :, None, None]); s.register_buffer('sd', torch.tensor([.225, .224, .229])[None, :, None, None])
        s.swap = True
    def forward(s, x):                       # x: BGR 0..1
        size = x.shape[-2:]; x = ((x - s.mu) / s.sd).flip(1); a = s.s0(x); f = [a]; y = s.pool(a)
        for l in s.l: y = l(y); f.append(y)
        y = f[4]
        for u, k in zip(s.u, f[3::-1]): y = u(y, k)
        return F.interpolate(s.out(y), size=size, mode='bilinear', align_corners=False)

def loss(p, t):
    """t: 0 yarn, 1 centre, 2 end, 3-4 direction, 5-6 hop, 7 hop weight, all 0..1 or signed."""
    b = lambda i, w: (F.binary_cross_entropy_with_logits(p[:, i], t[:, i], reduction='none') * (1 + w * t[:, i])).mean()
    o = ((p[:, 3:5] - t[:, 3:5]).abs().sum(1) * t[:, 0]).sum() / (t[:, 0].sum() + 1)
    h = (F.smooth_l1_loss(p[:, 5:7], t[:, 5:7], reduction='none').sum(1) * t[:, 7]).sum() / (t[:, 7].sum() + 1)
    return .5 * b(0, 0) + 2 * b(1, 4) + 2 * b(2, 6) + .5 * o + h
