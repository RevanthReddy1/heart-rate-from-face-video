# RhythmFormer (Zou et al., https://github.com/zizheng-guo/RhythmFormer, MIT licence), rewritten shorter.
# Input (B, T, 3, 72, 72), output (B, T). T must be a multiple of 8.
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn(i, o, k, s=1):
    return [nn.Conv2d(i, o, k, stride=s, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

class Stem(nn.Module):
    # frames and frame differences, mixed twice
    def __init__(self, dim):
        super().__init__()
        self.raw = nn.Sequential(*conv_bn(3, dim, 5, 2), nn.MaxPool2d(3, 2, 1))
        self.diff = nn.Sequential(*conv_bn(12, dim, 5, 2), nn.MaxPool2d(3, 2, 1))
        self.mix1 = nn.Sequential(*conv_bn(dim, dim, 3))
        self.mix2 = nn.Sequential(*conv_bn(dim, dim, 3))
    def forward(self, x):
        T = x.shape[1]
        t = torch.arange(T, device=x.device)
        near = [x[:, (t + k).clamp(0, T - 1)] for k in (-2, -1, 0, 1, 2)]
        d = self.diff(torch.cat([b - a for a, b in zip(near[:-1], near[1:])], dim=2).flatten(0, 1))
        a = self.mix1(0.5 * self.raw(x.flatten(0, 1)) + 0.5 * d)
        return 0.5 * a + 0.5 * self.mix2(d)

class DiffConv(nn.Conv3d):
    # 3D convolution minus a share of its temporal difference
    def __init__(self, dim, theta=0.2):
        super().__init__(dim, dim, 3, padding=1, bias=False)
        self.theta = theta
    def forward(self, x):
        w = self.weight[:, :, [0, 2]].sum(dim=(2, 3, 4))[:, :, None, None, None]
        return super().forward(x) - self.theta * F.conv3d(x, w)

class PeriodicAttention(nn.Module):
    # every region attends only to the topk regions that look most like it
    def __init__(self, dim, heads, region_t, topk):
        super().__init__()
        self.heads, self.region_t, self.topk, self.scale = heads, region_t, topk, dim ** -0.5
        self.local = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.out = nn.Conv3d(dim, dim, 1)
        self.q = nn.Sequential(DiffConv(dim), nn.BatchNorm3d(dim))
        self.k = nn.Sequential(DiffConv(dim), nn.BatchNorm3d(dim))
        self.v = nn.Conv3d(dim, dim, 1, bias=False)
    def split(self, x):
        # (B, C, T, H, W) -> (B, heads, regions, frames in a region, C / heads)
        B, C, T, H, W = x.shape
        x = x.view(B, self.heads, C // self.heads, T // self.region_t, self.region_t, H * W)
        return x.permute(0, 1, 3, 5, 4, 2).flatten(2, 3)
    def forward(self, x):
        B, C, T, H, W = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        with torch.no_grad():
            pool = lambda z: F.avg_pool3d(z, (self.region_t, 1, 1)).flatten(2)
            idx = (pool(q).transpose(1, 2) @ pool(k)).topk(self.topk, dim=-1).indices     # (B, regions, topk)
        b = torch.arange(B, device=x.device)[:, None, None]
        pick = lambda z: self.split(z).transpose(1, 2)[b, idx].permute(0, 3, 1, 2, 4, 5).flatten(3, 4)
        o = F.scaled_dot_product_attention(self.split(q), pick(k), pick(v), scale=self.scale)
        o = o.view(B, self.heads, T // self.region_t, H * W, self.region_t, C // self.heads)
        o = o.permute(0, 1, 5, 2, 4, 3).reshape(B, C, T, H, W)
        return self.out(o + self.local(v))

class Block(nn.Module):
    def __init__(self, dim, heads, region_t, topk, mlp=1.5):
        super().__init__()
        h = int(mlp * dim)
        self.norm1 = nn.BatchNorm3d(dim)
        self.attn = PeriodicAttention(dim, heads, region_t, topk)
        self.norm2 = nn.BatchNorm3d(dim)
        self.mlp = nn.Sequential(nn.Conv3d(dim, h, 1), nn.BatchNorm3d(h), nn.GELU(),
                                 nn.Conv3d(h, h, 3, padding=1), nn.BatchNorm3d(h), nn.GELU(),
                                 nn.Conv3d(h, dim, 1), nn.BatchNorm3d(dim))
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class Stage(nn.Module):
    # halve the frame rate n times, two attention blocks, back to the full frame rate
    def __init__(self, dim, heads, n, topk):
        super().__init__()
        self.down = nn.Sequential(*[nn.Sequential(nn.BatchNorm3d(dim), nn.Conv3d(dim, dim, (2, 1, 1), stride=(2, 1, 1)))
                                    for _ in range(n)])
        self.up = nn.Sequential(*[nn.Sequential(nn.Upsample(scale_factor=(2, 1, 1)),
                                                nn.Conv3d(dim, dim, (3, 1, 1), padding=(1, 0, 0)),
                                                nn.BatchNorm3d(dim), nn.ELU()) for _ in range(n)])
        self.blocks = nn.Sequential(*[Block(dim, heads, max(4 // 2 ** n, 1), topk) for _ in range(2)])
    def forward(self, x):
        return self.up(self.blocks(self.down(x)))

class RhythmFormer(nn.Module):
    def __init__(self, dim=64, heads=4, topk=40):
        super().__init__()
        self.stem = Stem(dim)
        self.patch = nn.Conv3d(dim, dim, (1, 4, 4), stride=(1, 4, 4))
        self.last = nn.Conv1d(dim, 1, 1)
        self.stages = nn.Sequential(*[Stage(dim, heads, n, topk) for n in (1, 2, 3)])
    def forward(self, x):
        B, T = x.shape[:2]
        x = self.stem(x)
        x = self.patch(x.view(B, T, *x.shape[1:]).transpose(1, 2))
        return self.last(self.stages(x).mean(dim=(3, 4))).squeeze(1)

# faces from 26 and predictions for whole recordings

import glob, os
import numpy as np
from scipy import signal
from rppg_utils import bandpass

# real frame rate of the front camera, from MCD's own time stamps (meta/*.txt); the number in the video file is often wrong
# all others are 29.99; "1234a" = person 1234 after exercise, b = before
FPS_LIST = (
    "1024a:29.75,1035a:29.75,1035b:29.83,1097b:29.50,1107a:29.88,1107b:29.92,1115a:29.81,1180a:29.21,1180b:29.36,1234a:28.65,"
    "1234b:29.02,1266b:28.78,1275a:29.02,1275b:29.21,1362b:29.48,1474a:29.48,1474b:29.46,1477a:29.79,1477b:29.79,1543a:29.89,"
    "1563a:29.79,1601a:29.03,1601b:28.47,1609b:29.73,1649a:29.90,1838a:29.50,1859b:29.67,1973a:29.20,1973b:29.37,2003b:29.87,"
    "2091a:29.73,2221b:29.85,2233a:29.81,2233b:29.85,2253a:28.42,2253b:29.06,2284b:29.73,2285a:29.10,2285b:29.70,2339a:28.74,"
    "2508a:29.79,2508b:29.40,2527a:29.77,2558a:29.68,2558b:29.90,2619a:29.21,2651a:28.86,2651b:28.45,2672a:29.40,2672b:29.59,"
    "2676a:29.73,2676b:29.85,2704a:29.56,2704b:29.34,2751a:28.91,2751b:28.84,2852a:29.45,2852b:29.14,2875a:29.20,2875b:28.72,"
    "2895a:29.87,2895b:29.81,2916a:29.10,2916b:28.97,2948a:29.79,2948b:29.92,2964a:29.71,3066a:29.84,3066b:29.45,3077b:29.50,"
    "3096a:29.54,3142a:29.87,3142b:29.81,3155a:29.79,3220a:29.58,3220b:29.62,3245a:29.79,3364a:29.74,3364b:29.89,3385a:29.01,"
    "3385b:29.93,3420b:29.81,3448a:29.32,3465a:29.65,3494a:29.29,3494b:29.38,3508a:28.18,3508b:29.52,3523a:29.84,3523b:29.50,"
    "3524a:29.91,3524b:29.85,3557a:29.11,3557b:28.92,3571a:29.82,3571b:29.91,3593b:29.86,3600a:29.65,3600b:29.85,3625b:28.96,"
    "3682a:29.45,3682b:29.27,3778a:29.71,3797a:29.08,3889a:28.53,3889b:28.94,3906a:29.38,4016a:29.93,4074a:29.77,4087b:29.61,"
    "4119a:29.50,4173a:29.91,4173b:29.89,4311a:29.82,4321a:29.90,4321b:29.91,4332a:29.04,4332b:28.87,4354b:29.75,4356b:28.78,"
    "4404b:29.56,4493a:29.59,4493b:29.87,4504a:29.29,4504b:29.52,4519b:29.71,4551a:29.64,4639a:29.61,4646a:29.77,4646b:29.93,"
    "4691b:29.91,4724a:29.90,4724b:29.57,4731b:29.73,4844a:29.40,4844b:28.80,4874a:28.67,4874b:28.98,4892a:29.66,4892b:29.77,"
    "4909a:29.93,4909b:29.91,4932a:29.51,4932b:29.27,4937b:29.58,4952a:29.00,4968b:29.89,5031b:29.79,5044a:29.75,5096a:29.93,"
    "5096b:29.83,5123a:29.04,5214a:29.68,5215a:29.66,5215b:29.79,5223a:29.15,5223b:28.13,5228a:29.59,5228b:29.70,5243a:29.85,"
    "5287a:29.48,5287b:29.13,5292b:29.63,5332a:29.25,5332b:29.36,5347a:29.70,5347b:29.85,5394a:29.93,5395b:29.93,5441b:29.62,"
    "5486a:29.38,5486b:29.63,5500a:29.71,5500b:29.90,5507b:29.93,5524b:29.68,5536a:29.17,5562a:29.54,5563a:29.83,5587a:29.91,"
    "5733a:28.55,5733b:28.93,5734a:29.79,5785b:29.93,5790a:29.17,5790b:29.42,5800a:29.73,5800b:29.70,5833a:29.06,5833b:29.27,"
    "5860a:28.84,5860b:29.27,5928a:29.41,5928b:29.41,5938a:29.43,5938b:29.93,5948a:29.31,5948b:29.70,5980a:29.65,5980b:29.73,"
    "6031b:29.50,6042a:29.52,6042b:29.41,6066a:29.48,6066b:29.75,6097a:29.42,6097b:29.44,6127b:29.92,6245a:29.70,6245b:29.89,"
    "6255b:29.65,6281b:29.83,6304b:29.91,6307a:28.94,6307b:29.89,6334a:29.79,6334b:29.63,6354a:29.57,6420a:29.08,6420b:29.31,"
    "6425b:29.90,6427a:29.71,6427b:29.32,6473a:29.62,6477a:28.69,6477b:28.42,6495a:28.65,6495b:29.02,6503a:28.99,6503b:28.94,"
    "6537b:29.81,6599a:29.52,6599b:29.20,6604a:29.85,6604b:28.74,6667a:29.11,6667b:29.39,6847a:29.56,6847b:29.70,6856a:29.15,"
    "6856b:29.34,6968a:28.99,6968b:29.14,6974b:29.85,6987a:28.47,6987b:28.84,6993a:29.01,6993b:29.93,7006a:29.91,7048a:29.75,"
    "7069a:29.18,7069b:29.57,7082a:29.93,7137b:29.91,7142b:29.86,7165a:29.19,7211b:29.40,7233a:29.79,7248a:29.23,7380a:28.86,"
    "7380b:29.39,7396a:29.90,7412a:29.36,7437b:29.66,7456a:29.42,7473b:29.90,7539b:29.93,7542a:29.88,7542b:29.89,7557b:29.73,"
    "7568a:29.70,7568b:29.85,7570a:28.68,7570b:28.97,7598a:29.66,7604a:29.59,7626b:29.89,7628b:29.70,7637a:29.11,7637b:29.06,"
    "7769b:29.93,7793a:29.83,7793b:29.77,7831a:29.68,7831b:29.39,7864b:29.57,7878a:29.27,7878b:29.16,7889a:29.71,7889b:29.46,"
    "7957a:29.92,7959a:29.83,8021a:29.41,8021b:28.70,8290a:29.85,8370a:29.91,8380a:29.87,8381a:29.83,8381b:29.31,8412a:29.42,"
    "8412b:29.46,8490b:29.89,8550a:29.88,8563a:29.90,8718a:29.88,8718b:29.83,8772a:29.82,8785a:29.40,8802a:29.65,8802b:29.83,"
    "8808a:29.93,8834a:29.73,8844a:29.87,8897a:29.29,8897b:28.70,8902a:29.43,9028b:29.91,9064b:29.08,9141a:29.39,9141b:29.17,"
    "9163a:29.41,9163b:29.82,9199b:29.57,9229b:29.89,9283a:29.55,9283b:29.79,9305a:29.85,9486a:29.73,9554a:28.58,9554b:28.97,"
    "9629a:29.86,9629b:29.06,9640a:28.64,9640b:29.10,9711b:29.90,9715a:28.87,9715b:29.06,9720b:29.40,9737a:29.20,9737b:29.64,"
    "9825a:29.21,9827a:29.84,9827b:29.87,9833b:29.91,9884a:29.19,9884b:29.29,9922b:29.36,9987a:29.79,9987b:29.89"
)
FPS_LIST = {k: float(v) for k, v in (x.split(":") for x in FPS_LIST.split(","))}

def true_fps(recording):
    _, person, step = recording.split("_")
    return FPS_LIST.get(person + step[0], 29.99)

FS, LEN, SIZE = 30.0, 600, 72       # the network always sees 20 s at 30 fps

def find_faces(root):
    paths = glob.glob(root + "/**/mcd_*.npy", recursive=True)
    return {os.path.basename(p)[:-4]: p for p in paths if not p.endswith(("_mask.npy", "_move.npy"))}

def face_piece(path, t, fps):
    # faces at the times t (s), linear between frames, scaled over the face pixels, 0 outside the outline
    v, m = np.load(path, mmap_mode="r"), np.load(path[:-4] + "_mask.npy")
    lo = np.clip((t * fps).astype(int), 0, len(v) - 2)
    w = (t * fps - lo).clip(0, 1).astype(np.float32)[:, None, None, None]
    a = np.array(v[lo[0]:lo[-1] + 2])
    x = a[lo - lo[0]] * (1 - w) + a[lo - lo[0] + 1] * w
    m = np.unpackbits(m[lo], axis=1, count=SIZE * SIZE).reshape(-1, SIZE, SIZE, 1).astype(np.float32)
    n = m.sum()
    x = (x - (x * m).sum(axis=(0, 1, 2)) / n) * m
    return (x / np.sqrt((x ** 2).sum() / (3 * n))).transpose(0, 3, 1, 2)

class Pieces(torch.utils.data.Dataset):
    # items: (path, start in s, fps)
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        path, start, fps = self.items[i]
        return torch.from_numpy(face_piece(path, start + np.arange(LEN) / FS, fps))

@torch.no_grad()
def predict(model, clips, batch=8, workers=4):
    # pulse wave per clip at the video's frame rate: 20 s pieces every 10 s, added up with a Hann window
    model.eval()
    device = next(model.parameters()).device
    items, where = [], []
    for j, c in enumerate(clips):
        n = int((c["T"] - 1) / c["fs"] * FS) + 1
        for s in sorted({*range(0, n - LEN + 1, LEN // 2), n - LEN}):
            items.append((c["path"], s / FS, c["fs"])); where.append((j, s, n))
    outs = []
    for x in torch.utils.data.DataLoader(Pieces(items), batch_size=batch, num_workers=workers):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            outs.append(model(x.to(device)).float().cpu().numpy())
    outs = np.concatenate(outs)
    waves = [np.zeros((2, n)) for n in dict((j, n) for j, _, n in where).values()]
    hann = np.hanning(LEN + 2)[1:-1]
    for o, (j, s, n) in zip(outs, where):
        waves[j][:, s:s + LEN] += np.stack([(o - o.mean()) / (o.std() + 1e-8) * hann, hann])
    res = []
    for c, (y, w) in zip(clips, waves):
        y = np.interp(np.arange(c["T"]) / c["fs"], np.arange(len(y)) / FS, y / w)
        res.append(bandpass(signal.detrend(y), c["fs"]))
    return res