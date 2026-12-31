# The joined model: several listeners (pulse waves of one video), one heart rate per second, and how sure it is. Fixed on 24 Dec 2026.
# read(waves, fs): waves = list of pulse waves on the video's real clock (one per network), fs = true frames per second
# returns: heart rate per 10 s window (one every second), how sure (0 to 1)
import sys, numpy as np
from scipy import signal
from rppg_utils import bandpass, spectrum, window_starts            # foml_v3/rppg_utils.py, version 5
BPM = np.arange(40, 200.5, 0.5)
FLOOR, STEP, LEAK = 0.03, 4.0, 1e-4                                  # smallest strength, usual change per second (bpm), a rare jump anywhere

def strengths(x, fs):
    # how strong every heart rate is in every window (adds up to 1)
    x = bandpass(signal.detrend(np.asarray(x, float)), fs); starts, L = window_starts(len(x), fs); M = []
    for s in starts: f, p = spectrum(x[s:s + L], fs); M.append(np.interp(BPM, 60 * f, p, left=0, right=0))
    M = np.array(M); return M / (M.sum(1, keepdims=True) + 1e-30)

def read(waves, fs, live=False):
    M = np.stack([strengths(w, fs) for w in waves])
    p = np.exp(np.log(M + FLOOR).mean(0)); p /= p.max(1, keepdims=True)           # a rate has to be strong in all networks
    T = np.exp(-0.5 * ((BPM[:, None] - BPM[None]) / STEP) ** 2); T = (1 - LEAK) * T / T.sum(0) + LEAK / len(BPM)
    f, b = np.zeros_like(p), np.ones_like(p); f[0] = p[0] / p[0].sum()
    for t in range(1, len(p)): f[t] = p[t] * (T @ f[t - 1]); f[t] /= f[t].sum()   # what the past says
    if not live:
        for t in range(len(p) - 2, -1, -1): b[t] = T.T @ (p[t + 1] * b[t + 1]); b[t] /= b[t].sum()   # what the future says
    q = f * b; q /= q.sum(1, keepdims=True); near = np.stack([np.convolve(x, np.ones(13), 'same') for x in q]); line = BPM[near.argmax(1)]
    total = M.sum(0); return BPM[np.where(np.abs(BPM[None] - line[:, None]) <= 3, total, -1).argmax(1)], near.max(1)
