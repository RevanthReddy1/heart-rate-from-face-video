# shared code for notebooks 02-08 (same as phase 1 03, 08, 09)
# version 5: load() uses the true frame rate of the MCD videos (30% of the front files say 24, but are 30)
import glob
import os

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.decomposition import FastICA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

WIN_SEC, STEP_SEC = 10, 1
LOW_HZ, HIGH_HZ = 0.7, 4.0     # 42 to 240 bpm
N_BOOT, SEED = 2000, 0
MIN_REF_SHARE = 0.8            # hr_ref windows need values for 80% of frames
MAX_GAP_SHARE = 0.2            # ARPOS: max share of frames inside an image pause
SVR_MAX_TRAIN = 6000


# data

def find_dataset(name, root="/kaggle/input"):
    # folder with the most .npz files named e.g. "ubfc"
    best = ("", 0)
    for d, _, files in os.walk(root, followlinks=True):
        n = sum(f.endswith(".npz") for f in files)
        if os.path.basename(d) == name.lower() and n > best[1]:
            best = (d, n)
    return best[0]

def recordings(folder, splits=None):
    idx = pd.read_csv(os.path.join(folder, "index.csv"), keep_default_na=False)
    if splits is not None:
        idx = idx[idx["split"].isin(splits)]
    return idx.sort_values("recording", key=lambda r: r + ".npz").reset_index(drop=True)

TRUE_FPS = {}
def true_fps(recording):
    # from the time MCD saved for every frame; front "mcd_1091_after", side "mcd_1091_after_left"
    if not TRUE_FPS:
        root = "/kaggle/input" if os.path.isdir("/kaggle") else "."
        t = pd.read_csv(sorted(glob.glob(root + "/**/mcd_true_fps.csv", recursive=True))[0])
        names = t["recording"] + np.where(t["camera"] == "front", "", "_" + t["camera"])
        TRUE_FPS.update(zip(names, t["true_fps"]))
    return TRUE_FPS[recording]

def load(folder, recording, fix_fps=True):
    d = np.load(os.path.join(folder, recording + ".npz"))
    rec = {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}
    if fix_fps and recording.startswith("mcd_"):
        rec["fps"] = true_fps(recording)
    T = min(len(rec["rgb"]), len(rec["ppg"] if "ppg" in rec else rec["hr_ref"]))
    for k in ("rgb", "ppg", "hr_ref", "in_gap"):
        if k in rec:
            rec[k] = rec[k][:T] if k == "in_gap" else rec[k][:T].astype(float)
    return rec


# heart rate from a signal, and scoring (03)

def bandpass(x, fs, low=LOW_HZ, high=HIGH_HZ, order=3):
    sos = signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)

def spectrum(x, fs):
    nfft = max(2 ** int(np.ceil(np.log2(len(x)))) * 8, 8192)
    f = np.fft.rfftfreq(nfft, d=1 / fs)
    p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n=nfft)) ** 2
    band = (f >= LOW_HZ) & (f <= HIGH_HZ)
    return f[band], p[band]

def hr_from_signal(x, fs):
    fb, pb = spectrum(x, fs)
    return 60 * fb[np.argmax(pb)]

def reference_signal(ppg, fs):
    return bandpass(signal.detrend(np.asarray(ppg, dtype=float)), fs)

def window_starts(n, fs, win_sec=WIN_SEC, step_sec=STEP_SEC):
    L, step = int(round(win_sec * fs)), int(round(step_sec * fs))
    return list(range(0, n - L + 1, step)), L

STAT_COLS = ["n", "sum_abs", "sum_e", "sum_e2", "sum_ape", "sx", "sy", "sxx", "syy", "sxy"]

def person_sums(df, method, ref="HR_ref"):
    x, y = df["HR_" + method].to_numpy(float), df[ref].to_numpy(float)
    e = x - y
    t = pd.DataFrame({"person_id": df["person_id"].to_numpy(), "n": 1.0, "sum_abs": np.abs(e), "sum_e": e,
                      "sum_e2": e ** 2, "sum_ape": np.abs(e) / y, "sx": x, "sy": y,
                      "sxx": x * x, "syy": y * y, "sxy": x * y})
    return t.groupby("person_id", sort=True)[STAT_COLS].sum()

def metrics_from_sums(S):
    n, sum_abs, sum_e, sum_e2, sum_ape, sx, sy, sxx, syy, sxy = (S[:, j] for j in range(len(STAT_COLS)))
    N = n.sum()
    bias = sum_e.sum() / N
    sd = np.sqrt(max(sum_e2.sum() - N * bias ** 2, 0) / max(N - 1, 1))
    cov = sxy.sum() - sx.sum() * sy.sum() / N
    vx, vy = sxx.sum() - sx.sum() ** 2 / N, syy.sum() - sy.sum() ** 2 / N
    r = cov / np.sqrt(vx * vy) if vx > 1e-9 and vy > 1e-9 else np.nan
    return {"MAE": np.mean(sum_abs / n), "MAE_windows": sum_abs.sum() / N,   # each person counts once
            "RMSE": np.sqrt(sum_e2.sum() / N), "MAPE": 100 * sum_ape.sum() / N, "r": r,
            "bias": bias, "LoA_low": bias - 1.96 * sd, "LoA_high": bias + 1.96 * sd,
            "n_windows": int(N), "n_people": len(n)}

def evaluate(df, method, n_boot=N_BOOT, seed=SEED, ref="HR_ref"):
    # 95% intervals from a bootstrap over people
    S = person_sums(df, method, ref).to_numpy()
    point = metrics_from_sums(S)
    rng = np.random.default_rng(seed)
    P = len(S)
    boots = [metrics_from_sums(S[rng.integers(0, P, P)]) for _ in range(n_boot)]
    out = {"method": method, **point}
    for k in ["MAE", "RMSE", "MAPE", "r"]:
        vals = np.array([b[k] for b in boots], dtype=float)
        out[k + "_lo"], out[k + "_hi"] = np.nanpercentile(vals, [2.5, 97.5])
    return out

def paired_bootstrap(df, m1, m2, metric="MAE", n_boot=N_BOOT, seed=SEED, ref="HR_ref"):
    # negative = m1 better
    S1, S2 = person_sums(df, m1, ref), person_sums(df, m2, ref)
    assert (S1.index == S2.index).all()
    S1, S2 = S1.to_numpy(), S2.to_numpy()
    rng = np.random.default_rng(seed)
    P = len(S1)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, P, P)
        diffs.append(metrics_from_sums(S1[idx])[metric] - metrics_from_sums(S2[idx])[metric])
    diffs = np.array(diffs)
    point = metrics_from_sums(S1)[metric] - metrics_from_sums(S2)[metric]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"compare": f"{m1} - {m2}", "metric": metric, "diff": point, "lo": lo, "hi": hi,
            "share_m1_better": float(np.mean(diffs < 0))}


# the four classic methods (08)

def norm_rgb(rgb):
    rgb = np.asarray(rgb, dtype=float)
    return rgb / np.maximum(rgb.mean(axis=0, keepdims=True), 1e-9)

def clean(x, fs):
    x = np.asarray(x, dtype=float)
    return bandpass(signal.detrend(x / x.mean()), fs)

def green_method(rgb, fs):
    return clean(rgb[:, 1], fs)

def pos_method(rgb, fs, win_sec=1.6):
    n, L = len(rgb), int(round(win_sec * fs))
    P = np.array([[0, 1, -1], [-2, 1, 1]])
    H = np.zeros(n)
    for start in range(0, n - L + 1):
        C = rgb[start:start + L].T.astype(float)
        Cn = C / C.mean(axis=1, keepdims=True)
        S = P @ Cn
        h = S[0] + (S[0].std() / (S[1].std() + 1e-12)) * S[1]
        H[start:start + L] += h - h.mean()
    return bandpass(signal.detrend(H), fs)

def chrom_method(rgb, fs, win_sec=1.6):
    n = len(rgb)
    L = int(round(win_sec * fs)); L += L % 2
    C = norm_rgb(rgb)
    X = bandpass(3 * C[:, 0] - 2 * C[:, 1], fs)
    Y = bandpass(1.5 * C[:, 0] + C[:, 1] - 1.5 * C[:, 2], fs)
    H, w = np.zeros(n), np.hanning(L)
    for start in range(0, n - L + 1, L // 2):
        x, y = X[start:start + L], Y[start:start + L]
        s = x - (x.std() / (y.std() + 1e-12)) * y
        H[start:start + L] += w * (s - s.mean())
    return bandpass(signal.detrend(H), fs)

def peak_strength(x, fs):
    fb, pb = spectrum(x, fs)
    k = np.argmax(pb)
    near = np.abs(fb - fb[k]) <= 0.1
    return 60 * fb[k], pb[near].sum() / max(pb.sum(), 1e-30)

def ica_window(rgb_window, fs, seed=SEED):
    # keep the source with the clearest peak
    X = signal.detrend(norm_rgb(rgb_window), axis=0)
    X = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    try:
        S = FastICA(n_components=3, whiten="unit-variance", random_state=seed, max_iter=400).fit_transform(X)
    except Exception:
        return np.nan, np.nan, None
    srcs = [bandpass(S[:, j], fs) for j in range(3)]
    j = max(range(3), key=lambda j: peak_strength(srcs[j], fs)[1])
    hr, share = peak_strength(srcs[j], fs)
    return hr, share, srcs[j]

SIGNAL_METHODS = {"GREEN": green_method, "POS": pos_method, "CHROM": chrom_method}
METHODS = list(SIGNAL_METHODS) + ["ICA"]


# the 46 window features (09)

def spec_features(x, fs):
    if x is None or not np.all(np.isfinite(x)):
        return [np.nan] * 9
    fb, pb = spectrum(x, fs)
    tot = max(pb.sum(), 1e-30)
    idx, _ = signal.find_peaks(pb)
    idx = idx[np.argsort(pb[idx])[::-1]][:3] if len(idx) else np.array([np.argmax(pb)])
    hrs, shares = [np.nan] * 3, [0.0] * 3
    for i, j in enumerate(idx):
        hrs[i] = 60 * fb[j]
        shares[i] = pb[np.abs(fb - fb[j]) <= 0.1].sum() / tot
    f1 = fb[idx[0]]
    sig_mask = (np.abs(fb - f1) <= 0.1) | (np.abs(fb - 2 * f1) <= 0.2)
    snr = 10 * np.log10(max(pb[sig_mask].sum(), 1e-30) / max(pb[~sig_mask].sum(), 1e-30))
    half = pb[idx[0]] / 2
    lo = idx[0]
    while lo > 0 and pb[lo - 1] >= half:
        lo -= 1
    hi = idx[0]
    while hi < len(pb) - 1 and pb[hi + 1] >= half:
        hi += 1
    width = 60 * (fb[hi] - fb[lo] + (fb[1] - fb[0]))
    q = pb / tot
    entropy = float(-(q[q > 0] * np.log(q[q > 0])).sum() / np.log(len(q)))
    return [hrs[0], hrs[1], hrs[2], shares[0], shares[1], shares[2], snr, width, entropy]

SPEC_NAMES = ["hr1", "hr2", "hr3", "share1", "share2", "share3", "snr", "width", "entropy"]
AGREE_NAMES = ["agree_sd", "agree_range", "d_pos_chrom", "d_pos_green", "d_pos_ica", "n_agree_pos", "pos_ratio21"]
MOTION_NAMES = ["motion_sd", "motion_step", "slow_share"]
FEATURE_NAMES = [f"{m}_{s}" for m in METHODS for s in SPEC_NAMES] + AGREE_NAMES + MOTION_NAMES

def motion_features(rgb_w, fs):
    b = norm_rgb(rgb_w).mean(axis=1)
    g = signal.detrend(rgb_w[:, 1] / max(rgb_w[:, 1].mean(), 1e-9))
    f = np.fft.rfftfreq(len(g), d=1 / fs)
    p = np.abs(np.fft.rfft(g * np.hanning(len(g)))) ** 2
    slow = p[(f > 0) & (f < LOW_HZ)].sum() / max(p[f > 0].sum(), 1e-30)
    return [float(b.std()), float(np.mean(np.abs(np.diff(b))) * fs), float(slow)]

def window_features(sig, s, L, fs, ica_src, rgb):
    spec = {m: spec_features(sig[m][s:s + L], fs) for m in SIGNAL_METHODS}
    spec["ICA"] = spec_features(ica_src, fs)
    tops = np.array([spec[m][0] for m in METHODS], float)
    p = spec["POS"][0]
    others = [spec[m][0] for m in ("GREEN", "CHROM", "ICA")]
    agree = [float(np.nanstd(tops)), float(np.nanmax(tops) - np.nanmin(tops)),
             abs(p - spec["CHROM"][0]), abs(p - spec["GREEN"][0]), abs(p - spec["ICA"][0]),
             float(sum(abs(p - o) <= 5 for o in others if np.isfinite(o))),
             spec["POS"][1] / p if np.isfinite(spec["POS"][1]) else np.nan]
    v = [x for m in METHODS for x in spec[m]] + agree + motion_features(rgb[s:s + L], fs)
    return dict(zip(FEATURE_NAMES, v))


# one recording -> one row per 10-s window

def window_ref(rec, s, L, ref_clean):
    if "ppg" in rec:
        return hr_from_signal(ref_clean[s:s + L], rec["fps"])
    v = rec["hr_ref"][s:s + L]
    ok = np.isfinite(v)
    if ok.mean() < MIN_REF_SHARE:
        return np.nan
    if "in_gap" in rec and rec["in_gap"][s:s + L].mean() > MAX_GAP_SHARE:
        return np.nan
    return float(np.mean(v[ok]))

def signals(rec):
    return {m: f(rec["rgb"].astype(float), rec["fps"]) for m, f in SIGNAL_METHODS.items()}

def window_table(rec, sig=None, features=False):
    fs, rgb = rec["fps"], rec["rgb"].astype(float)
    sig = sig or signals(rec)
    ref_clean = reference_signal(rec["ppg"], fs) if "ppg" in rec else None
    starts, L = window_starts(len(rgb), fs)
    rows = []
    for i, s in enumerate(starts):
        hr_ref = window_ref(rec, s, L, ref_clean)
        if not np.isfinite(hr_ref):
            continue
        ica_hr, _, ica_src = ica_window(rgb[s:s + L], fs)
        row = {"recording": rec["recording"], "person_id": rec["person_id"], "split": rec["split"],
               "condition": rec["condition"], "win": i, "HR_ref": hr_ref, "HR_ICA": ica_hr}
        for m in SIGNAL_METHODS:
            row["HR_" + m] = hr_from_signal(sig[m][s:s + L], fs)
        if features:
            row.update(window_features(sig, s, L, fs, ica_src, rgb))
        rows.append(row)
    return rows

def whole_row(rec, sig=None):
    fs, rgb = rec["fps"], rec["rgb"].astype(float)
    sig = sig or signals(rec)
    ref = hr_from_signal(reference_signal(rec["ppg"], fs), fs) if "ppg" in rec else \
        (float(np.nanmean(rec["hr_ref"])) if np.isfinite(rec["hr_ref"]).any() else np.nan)
    row = {"recording": rec["recording"], "person_id": rec["person_id"], "split": rec["split"],
           "condition": rec["condition"], "seconds": round(len(rgb) / fs, 1), "HR_ref": ref}
    for m in SIGNAL_METHODS:
        row["HR_" + m] = hr_from_signal(sig[m], fs)
    row["HR_ICA"] = ica_window(rgb, fs)[0]
    return row


# models on the window features (09, 10a)

def make_model(kind, p):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"]))
    if kind == "knn":
        return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=p["k"]))
    if kind == "svr":
        return make_pipeline(StandardScaler(), SVR(C=p["C"], epsilon=1.0, gamma="scale"))
    if kind == "mlp":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=p["hidden"], alpha=p["alpha"],
                                                            max_iter=200, random_state=SEED))
    if kind == "forest":
        return RandomForestRegressor(n_estimators=150, max_features=p["max_features"], min_samples_leaf=p["min_leaf"],
                                     random_state=SEED, n_jobs=-1)
    return HistGradientBoostingRegressor(max_iter=400, max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                         random_state=SEED)

class Model:
    def __init__(self, kind, p, feats, train):
        self.kind, self.p, self.feats = kind, p, feats
        X, y = train[feats].to_numpy(float), train["HR_ref"].to_numpy(float)
        self.med = np.nanmedian(X, axis=0)
        if kind == "svr" and len(X) > SVR_MAX_TRAIN:
            pick = np.random.default_rng(SEED).choice(len(X), SVR_MAX_TRAIN, replace=False)
            X, y = X[pick], y[pick]
        self.model = make_model(kind, p).fit(self.prep(X), y)
    def prep(self, X):
        return X if self.kind == "trees" else np.where(np.isfinite(X), X, self.med)
    def predict(self, df):
        return self.model.predict(self.prep(df[self.feats].to_numpy(float)))


# networks (10b, 10c, 16)

import torch
import torch.nn as nn

IMG, FRAME_DEPTH = 36, 10      # 36 x 36 input, temporal shift in groups of 10 frames

def diff_normalize(frames):
    x = frames.astype(np.float32)
    d = (x[1:] - x[:-1]) / (x[1:] + x[:-1] + 1e-7)
    d = d / (d.std() + 1e-7)
    return np.nan_to_num(d).transpose(0, 3, 1, 2)

def standardize(frames):
    x = frames.astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-7)
    return x.transpose(0, 3, 1, 2)

def make_input(frames):
    # (T, 6, H, W): frame changes + frames; last step repeated so the length stays T
    m, a = diff_normalize(frames), standardize(frames)[:-1]
    m = np.concatenate([m, m[-1:]]); a = np.concatenate([a, a[-1:]])
    return np.concatenate([m, a], axis=1)

def make_target(p):
    d = np.diff(p.astype(np.float32))
    y = d / (d.std() + 1e-7)
    return np.concatenate([y, y[-1:]])

def pulse_from_changes(dy, fs):
    return bandpass(signal.detrend(np.cumsum(dy)), fs)

def lag_scan(a, b, max_lag):
    # correlation of a[t] with b[t + k]
    a = (a - a.mean()) / (a.std() + 1e-12); b = (b - b.mean()) / (b.std() + 1e-12)
    n, ks, cs = len(a), np.arange(-max_lag, max_lag + 1), []
    for k in ks:
        x, y = (a[:n - k], b[k:]) if k >= 0 else (a[-k:], b[:n + k])
        cs.append(float(np.mean(x * y)))
    return ks, np.array(cs)

class TSM(nn.Module):
    def __init__(self, n_segment=FRAME_DEPTH, fold_div=3):
        super().__init__()
        self.n_segment, self.fold_div = n_segment, fold_div
    def forward(self, x):
        nt, c, h, w = x.size()
        x = x.view(nt // self.n_segment, self.n_segment, c, h, w)
        fold = c // self.fold_div
        out = torch.zeros_like(x)
        out[:, :-1, :fold] = x[:, 1:, :fold]
        out[:, 1:, fold:2 * fold] = x[:, :-1, fold:2 * fold]
        out[:, :, 2 * fold:] = x[:, :, 2 * fold:]
        return out.view(nt, c, h, w)

class Attention(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, 1, 1)
    def forward(self, x):
        g = torch.sigmoid(self.conv(x))
        _, _, h, w = g.shape
        return g / (2 * g.sum(dim=(2, 3), keepdim=True) / (h * w) + 1e-7)

class ConstMask(nn.Module):
    # attention off: 0.5 everywhere (the mean of the real mask)
    def forward(self, x):
        return torch.full_like(x[:, :1], 0.5)

class TSCAN(nn.Module):
    def __init__(self, use_attention=True, use_shift=True, img=IMG, frame_depth=FRAME_DEPTH, f1=32, f2=64, dense=128):
        super().__init__()
        self.tsm = nn.ModuleList([TSM(frame_depth) for _ in range(4)])
        self.m1, self.m2 = nn.Conv2d(3, f1, 3, padding=1), nn.Conv2d(f1, f1, 3)
        self.m3, self.m4 = nn.Conv2d(f1, f2, 3, padding=1), nn.Conv2d(f2, f2, 3)
        self.a1, self.a2 = nn.Conv2d(3, f1, 3, padding=1), nn.Conv2d(f1, f1, 3)
        self.a3, self.a4 = nn.Conv2d(f1, f2, 3, padding=1), nn.Conv2d(f2, f2, 3)
        self.att1, self.att2 = Attention(f1), Attention(f2)
        self.pool = nn.AvgPool2d(2)
        self.drop1, self.drop2 = nn.Dropout(0.25), nn.Dropout(0.5)
        side = ((img - 2) // 2 - 2) // 2
        self.fc1, self.fc2 = nn.Linear(f2 * side * side, dense), nn.Linear(dense, 1)
        if not use_shift:
            self.tsm = nn.ModuleList([nn.Identity() for _ in range(4)])
        if not use_attention:
            self.att1, self.att2 = ConstMask(), ConstMask()
    def forward(self, x):
        m, a = x[:, :3], x[:, 3:]
        m = torch.tanh(self.m1(self.tsm[0](m))); m = torch.tanh(self.m2(self.tsm[1](m)))
        a = torch.tanh(self.a1(a)); a = torch.tanh(self.a2(a))
        m = m * self.att1(a)
        m, a = self.drop1(self.pool(m)), self.drop1(self.pool(a))
        m = torch.tanh(self.m3(self.tsm[2](m))); m = torch.tanh(self.m4(self.tsm[3](m)))
        a = torch.tanh(self.a3(a)); a = torch.tanh(self.a4(a))
        m = m * self.att2(a)
        m = self.drop1(self.pool(m))
        m = self.drop2(torch.tanh(self.fc1(m.flatten(1))))
        return self.fc2(m).squeeze(1)

class PlainCNN(nn.Module):
    # TS-CAN's motion branch alone
    def __init__(self, img=IMG, f1=32, f2=64, dense=128):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(3, f1, 3, padding=1), nn.Conv2d(f1, f1, 3)
        self.c3, self.c4 = nn.Conv2d(f1, f2, 3, padding=1), nn.Conv2d(f2, f2, 3)
        self.pool = nn.AvgPool2d(2)
        self.drop1, self.drop2 = nn.Dropout(0.25), nn.Dropout(0.5)
        side = ((img - 2) // 2 - 2) // 2
        self.fc1, self.fc2 = nn.Linear(f2 * side * side, dense), nn.Linear(dense, 1)
    def forward(self, x):
        m = x[:, :3]
        m = torch.tanh(self.c2(torch.tanh(self.c1(m))))
        m = self.drop1(self.pool(m))
        m = torch.tanh(self.c4(torch.tanh(self.c3(m))))
        m = self.drop1(self.pool(m))
        m = self.drop2(torch.tanh(self.fc1(m.flatten(1))))
        return self.fc2(m).squeeze(1)

VARIANTS = {"V1": ("TS-CAN", lambda: TSCAN(True, True)),
            "V2": ("TS-CAN without attention", lambda: TSCAN(False, True)),
            "V3": ("TS-CAN without shift", lambda: TSCAN(True, False)),
            "V4": ("TS-CAN without attention and shift", lambda: TSCAN(False, False)),
            "V5": ("plain CNN", lambda: PlainCNN())}

@torch.no_grad()
def predict_clip(model, frames):
    model.eval()
    device = next(model.parameters()).device
    x = torch.from_numpy(make_input(frames)).to(device)
    return np.concatenate([model(x[s:s + 600]).float().cpu().numpy() for s in range(0, len(x), 600)])
