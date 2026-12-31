# takes the rhythm of the beats out of the logarithm of colours, without putting a new rhythm in when the lamp changes a lot.
# The first version (copies.remove) did that: a big lamp change in a sharp-edged window looks a bit like a rhythm, and taking that away puts a rhythm in (up to 20 times stronger than before, see README).
# Now: slow changes set aside first, windows with soft edges (Hann, 10 s, every 2.5 s), and the ends mirrored.
import numpy as np
from scipy.ndimage import gaussian_filter1d
FS = 30.0; P = np.array([0.196, 0.778, 0.597], np.float32)      # colour of the pulse, learned on MCD training people (own_methods_2026-12-23/steer16.npy)

def rhythm(X, phase, ks=(1, 2, 3), win=300):
    # the part of every column of X that goes with the beats
    T = len(X); hop = win // 4; hann = np.hanning(win + 2)[1:-1].astype(np.float32); q = np.sqrt(hann)[:, None]; u = np.linspace(-1, 1, win)
    H = np.pad(X - gaussian_filter1d(X, FS / 2, axis=0, mode="nearest"), ((win, win), (0, 0)), mode="reflect"); d = np.diff(phase)
    ph = np.concatenate([phase[0] - np.cumsum(d[:win])[::-1], phase, phase[-1] + np.cumsum(d[::-1][:win])]); out, w = np.zeros_like(H), np.zeros(len(H), np.float32); n = 2 * len(ks)
    for a in range(0, len(H) - win + 1, hop):
        B = np.stack([f(k * ph[a:a + win]) for k in ks for f in (np.cos, np.sin)] + [u ** 0, u], 1).astype(np.float32); c = np.linalg.pinv(B * q) @ (H[a:a + win] * q); out[a:a + win] += (B[:, :n] @ c[:n]) * hann[:, None]; w[a:a + win] += hann
    return (out / np.maximum(w, 1e-3)[:, None])[win:win + T]

def rhythm_log(L, phase, ks=(1, 2, 3), how="colour"):
    # L = logarithm of red, green, blue: frames x points x 3. how: all = in red, green and blue; colour = only in the colours, a lamp that gets brighter or darker is left alone
    T = len(L)
    if how == "all": return rhythm(L.reshape(T, -1), phase, ks).reshape(L.shape)
    q = np.cross(P, np.ones(3, np.float32)); K = np.stack([P, np.ones(3), q / np.linalg.norm(q)], 1).astype(np.float32); c = np.einsum("ij,tnj->tni", np.linalg.inv(K).astype(np.float32), L)[..., (0, 2)]
    return np.einsum("tni,ji->tnj", rhythm(c.reshape(T, -1), phase, ks).reshape(c.shape), K[:, (0, 2)])

def take_out(V, phase, ks=(1, 2, 3), how="colour"):
    L = np.log(np.maximum(V, 1)).reshape(len(V), -1, 3); return (V.reshape(L.shape) * np.exp(-rhythm_log(L, phase, ks, how))).reshape(V.shape)
