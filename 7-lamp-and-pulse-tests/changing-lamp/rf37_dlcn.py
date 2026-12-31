# 37 and the mix on the DLCN faces, steps as in rf_any_d.py (test of 36). Every 100th video is read by 36 too, to check that it gives its old waves. usage: rf37_dlcn.py slot slots number_of_videos
import sys, os, time, json, glob; slot, slots, N = map(int, sys.argv[1:4]); W = '/tmp/w/dlcn'; sys.path.insert(0, '/tmp/w/h')
import numpy as np, torch
from rppg_utils import *; from rhythmformer import *
torch.set_num_threads(1)
F36 = 'foml_v3/side_training_kaggle_2026-12-23/output_36-v3/RF_front_side_best.pt'; F37 = '/tmp/w/zip37/rf_hard_send_back/RF_hard_best.pt'; OLD = 'foml_v3/rhythmformer_36_2026-12-24/raw_waves/dlcn'
class Pool(torch.nn.Module):
    def forward(self, x): return torch.nn.functional.max_pool2d(x.float(), 3, 2, 1)
class Net(RhythmFormer):
    def __init__(self): super().__init__(); self.stem.raw[3] = Pool(); self.stem.diff[3] = Pool()
    def forward(self, x):
        with torch.autocast('cpu', dtype=torch.bfloat16): return super().forward(x).float()
a, b = (torch.load(f, map_location='cpu', weights_only=True) for f in (F36, F37)); M = {}
for n, w in (('36', a), ('37', b), ('mix', {k: (a[k] + b[k]) / 2 if a[k].is_floating_point() else a[k] for k in a})): M[n] = Net().eval(); M[n].load_state_dict(w)
hann = np.hanning(LEN + 2)[1:-1]
def read(path, fs, T, nets):
    n = int((T - 1) / fs * FS) + 1; y = {k: np.zeros((2, n)) for k in nets}
    with torch.no_grad():
        for s in sorted({*range(0, n - LEN + 1, LEN // 2), n - LEN}):
            x = torch.from_numpy(face_piece(path, s / FS + np.arange(LEN) / FS, fs))[None]
            for k in nets: o = M[k](x)[0].numpy().astype(float); y[k][:, s:s + LEN] += np.stack([(o - o.mean()) / (o.std() + 1e-8) * hann, hann])
    return {k: bandpass(signal.detrend(np.interp(np.arange(T) / fs, np.arange(n) / FS, v[0] / v[1])), fs) for k, v in y.items()}
order = [l.strip() for l in open(W + '/todo.txt')]; name = lambda f: 'dlcn_P%03d_v%02d' % tuple(map(int, f[1:-3].split('_'))); J = [name(f) for f in order][slot::slots]; t9 = time.time()
for i, n in enumerate(J):
    if os.path.exists(f'{W}/pred37/{n}.npz'): continue
    while not os.path.exists(f'{W}/faces/{n}.json'): time.sleep(1)
    q = json.load(open(f'{W}/faces/{n}.json')); t0 = time.time()
    if 'failed' in q: print(n, 'no faces', flush=True); continue
    r = read(f'{W}/faces/{n}.npy', 30.0, q['frames'], ['37', 'mix'] + (['36'] if i % 50 == 0 else []))
    np.savez(f'{W}/pred37/{n}.tmp.npz', **{'e' + k: v.astype(np.float32) for k, v in r.items()}); os.replace(f'{W}/pred37/{n}.tmp.npz', f'{W}/pred37/{n}.npz')
    if '36' in r: o = np.load(f'{OLD}/{n}.npz')['est']; st, L = window_starts(len(o), 30.0); print(n, '36 against its old wave: largest bpm difference', max(abs(hr_from_signal(o[s:s + L], 30.0) - hr_from_signal(r['36'][s:s + L], 30.0)) for s in st), 'r', round(np.corrcoef(o, r['36'])[0, 1], 5), flush=True)
    os.remove(f'{W}/faces/{n}.npy'); os.remove(f'{W}/faces/{n}_mask.npy'); print(n, f'{time.time() - t0:.0f} s', flush=True)
