# makes the copies of one video and lets 36 (and 27) read them. usage: copies.py slot slots
import os, sys, json, time, glob
W = os.environ.get("W", "/home/user/w"); sys.path.insert(0, W + "/s")
import numpy as np, pandas as pd, torch, cv2
from scipy import signal
from rppg_utils import bandpass, hr_from_signal, reference_signal, window_starts, pos_method
from rhythmformer import RhythmFormer, LEN, SIZE
fs = 30.0

def beats(ppg):
    # phase of the finger's pulse
    r = reference_signal(ppg, fs); st, L = window_starts(len(r), fs); h = np.array([hr_from_signal(r[a:a + L], fs) for a in st]) / 60
    n = bandpass(r, fs, max(0.6 * np.median(h), .5), min(1.5 * np.median(h), 4.0)); return np.unwrap(np.angle(signal.hilbert(n))), h * 60

def remove(X, phase, ks=(1, 2, 3), win=240):
    # takes out of every column of X what goes with the beats: least squares in 8 s windows, added up with a Hann window
    T = len(X); hop = win // 2; out, w = np.zeros_like(X, dtype=np.float32), np.zeros(T, np.float32); hann = np.hanning(win + 2)[1:-1].astype(np.float32)
    for a in sorted({*range(0, T - win + 1, hop), T - win}):
        u = np.linspace(-1, 1, win); p = phase[a:a + win]
        B = np.stack([f(k * p) for k in ks for f in (np.cos, np.sin)] + [u ** 0, u, u ** 2, u ** 3], 1); n = 2 * len(ks)
        c = np.linalg.pinv(B).astype(np.float32) @ X[a:a + win]; part = B[:, :n].astype(np.float32) @ c[:n]
        out[a:a + win] += part * hann[:, None]; w[a:a + win] += hann
    return X - out / w[:, None]

def light(V, M, ref, phase):
    # smooth light pattern against the photo (frame ref): 6 numbers per frame and colour
    c = 6; g = SIZE // c; T = len(V); m = M.reshape(T, g, c, g, c).mean((2, 4)); v = (V * M[..., None]).reshape(T, g, c, g, c, 3).sum((2, 4)) / np.maximum(m[..., None] * c * c, 1)
    y, x = np.mgrid[0:g, 0:g] / (g - 1) * 2 - 1; F = np.stack([x ** 0, x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
    lv, A = np.log(np.maximum(v, 1)), np.zeros((T, 6, 3), np.float32)
    for t in range(T):
        k = ((m[t] > .95) & (m[ref] > .95)).ravel(); d = (lv[t] - lv[ref]).reshape(-1, 3)[k]; Fk = F[k]; q = np.ones(len(d))
        for _ in range(3):      # cells with hair, eyes or mouth count less
            a = np.linalg.lstsq(Fk * q[:, None], d * q[:, None], rcond=None)[0]; r = np.abs(d - Fk @ a).mean(1); q = 1 / np.sqrt(np.maximum(r / (np.median(r) + 1e-6), 1))
        A[t] = a
    A = remove(A.reshape(T, -1), phase).reshape(T, 6, 3)
    Y, X = np.mgrid[0:SIZE, 0:SIZE] / (SIZE - 1) * 2 - 1; P = np.stack([X ** 0, X, Y, X * X, X * Y, Y * Y], -1).astype(np.float32)
    return np.exp(np.einsum("hwk,tkc->thwc", P, A)), A

def make(n):
    V = np.load(f"{W}/faces/{n}.npy").astype(np.float32); T = len(V); M = np.unpackbits(np.load(f"{W}/faces/{n}_mask.npy"), axis=1, count=SIZE * SIZE).reshape(T, SIZE, SIZE).astype(np.float32)
    ppg = np.load(f"{W}/faces/{n}_sig.npz")["ppg"][:T].astype(float); phase, hr = beats(ppg); rng = np.random.default_rng(sum(map(ord, n)))
    d = V[1:-1] - (V[:-2] + V[2:]) / 2; inside = M[1:-1] > 0; sd = np.array([1.4826 * np.median(np.abs(d[..., c][inside][::7])) / np.sqrt(1.5) for c in range(3)]); sd = np.maximum(sd, np.array([d[..., c][inside][::7].std() for c in range(3)]) / np.sqrt(1.5) * .5)
    noise = lambda: (rng.standard_normal(V.shape, np.float32) * sd.astype(np.float32))
    still = np.repeat((M.mean(0) >= .5).astype(np.float32)[None], T, 0); mid = T // 2; Lf, A = light(V, M, mid, phase)
    col = (V * M[..., None]).sum((0, 1, 2)) / M.sum(); flat = np.broadcast_to(col, V.shape) + noise(); photo = V[mid][None] * Lf + noise()
    X = V.reshape(T, -1); own = pd.read_csv(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/videos.csv").set_index("recording").r36[n]; h = np.median(hr)
    f = max((.72, .78, .84, 1.18, 1.26, 1.34), key=lambda q: min(abs(k * q * h - z) for k in (1, 2, 3) for z in (h, 2 * h, own)))
    rm = lambda ph, ks: remove(X, ph, ks).reshape(V.shape)
    return V, M, {"original": (V, M), "flat": (flat, still), "flat_own": (flat, still), "photo_still": (V[mid][None] + noise(), np.repeat(M[mid][None], T, 0)), "photo": (photo, np.repeat(M[mid][None], T, 0)), "nopulse": (rm(phase, (1, 2, 3)), M),
                  "nopulse_1": (rm(phase, (1,)), M), "placebo": (rm(phase * f, (1, 2, 3)), M)}, ppg, dict(noise=sd.tolist(), factor=f, light_sd=A[:, 0].std(0).tolist())

def norm(V, M, s, like=None):
    # as face_piece; like = take mean and spread of the original piece
    v, m = V[s:s + LEN], M[s:s + LEN][..., None]
    def ms(v, m): n = m.sum(); mu = (v * m).sum((0, 1, 2)) / n; return mu, np.sqrt((((v - mu) * m) ** 2).sum() / (3 * n))
    mu, sc = ms(v, m); 
    if like is not None: sc = ms(like[0][s:s + LEN], like[1][s:s + LEN][..., None])[1]
    return (((v - mu) * m) / sc).transpose(0, 3, 1, 2).astype(np.float32)

@torch.no_grad()
def read(net, V, M, like):
    n = len(V); hann = np.hanning(LEN + 2)[1:-1]; y = np.zeros((3, n))      # third row = not brought to spread 1, to see if the wave gets weaker
    for s in sorted({*range(0, n - LEN + 1, LEN // 2), n - LEN}):
        o = net(torch.from_numpy(norm(V, M, s, like))[None]).float().numpy()[0]; y[:, s:s + LEN] += np.stack([(o - o.mean()) / (o.std() + 1e-8) * hann, hann, (o - o.mean()) * hann])
    return bandpass(signal.detrend(y[0] / y[1]), fs), bandpass(signal.detrend(y[2] / y[1]), fs)

def face_colour(V, M): return (V * M[..., None]).sum((1, 2)) / M.sum((1, 2))[:, None]

if __name__ == "__main__":
    slot, slots = int(sys.argv[1]), int(sys.argv[2]); torch.set_num_threads(1); cv2.setNumThreads(1)
    def net(p): m = RhythmFormer(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); return m.eval()
    nets = {"R36": net(W + "/fs36.pt"), "R27": net(W + "/rf27.pt")}
    names = pd.read_csv(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/videos.csv").recording.tolist(); names = [x for p in zip(names[:len(names) // 2], names[len(names) // 2:]) for x in p][slot::slots]
    for n in names:
        o = f"{W}/pred/{n}.npz"
        if os.path.exists(o): continue
        while not os.path.exists(f"{W}/faces/{n}.json"): time.sleep(2)
        t0 = time.time(); V, M, C, ppg, info = make(n); t1 = time.time(); r = {"ppg": ppg}
        for c, (v, m) in C.items():
            r["rgb_" + c] = face_colour(v, m)
            for k, q in nets.items():
                if k == "R27" and c in ("flat_own", "nopulse_1"): continue
                r[f"{k}_{c}"], r[f"{k}raw_{c}"] = read(q, v, m, None if c in ("original", "flat_own") else (V, M))
        np.savez(o[:-4] + ".tmp.npz", info=json.dumps(info), **r); os.rename(o[:-4] + ".tmp.npz", o); print(n, info, f"copies {t1 - t0:.0f} s, reading {time.time() - t1:.0f} s", flush=True)
