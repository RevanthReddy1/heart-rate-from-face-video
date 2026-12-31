# compares the readings on the copies with the reading on the original, rules in PLAN.md
import os, sys, json, glob; W = os.environ.get("W", "/home/user/w"); sys.path.insert(0, W + "/s")
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from rppg_utils import spectrum, hr_from_signal, reference_signal, window_starts, pos_method
PR = sys.argv[1] if len(sys.argv) > 1 else "pred2"; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); fs = 30.0; pd.set_option("display.width", 220)
v = pd.read_csv(H + "/videos.csv").set_index("recording"); old = pd.read_csv("foml_v3/rhythmformer_36_2026-12-24/dlcn/windows.csv.gz"); C = ["original", "flat", "flat_own", "photo_still", "photo", "nopulse", "nopulse_1", "placebo"]; rows = []; chk = []
def near(x, hr, w=4): f, p = spectrum(x, fs); return p[np.abs(60 * f - hr) <= w].sum() / p.sum()
def at(x, hr, w=4): f = np.fft.rfftfreq(8192, 1 / fs) * 60; return np.sqrt((np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), 8192))[np.abs(f - hr) <= w] ** 2).sum())
for n in v.index:
    p = f"{W}/{PR}/{n}.npz"
    if not os.path.exists(p): continue
    d = np.load(p); ref = reference_signal(d["ppg"], fs); st, L = window_starts(len(ref), fs); o = old[old.recording == n].sort_values("win"); pos = {c: pos_method(d["rgb_" + c].astype(float), fs) for c in C}; g = {c: d["rgb_" + c][:, 1].astype(float) for c in C}
    saved = np.load(f"foml_v3/rhythmformer_36_2026-12-24/raw_waves/dlcn/{n}.npz")["est"]; chk.append((n, np.abs(d["R36_original"] - saved).max() / saved.std(), json.loads(str(d["info"]))["factor"]))
    for k, a in enumerate(st):
        r = dict(recording=n, group=v.group[n], light=v.light[n], win=k, ref=hr_from_signal(ref[a:a + L], fs), finger=o.finger.iloc[k])
        for c in C:
            for m in ("R36", "R27"):
                if f"{m}_{c}" not in d: continue
                x = d[f"{m}_{c}"][a:a + L]; r[f"{m}_{c}"] = hr_from_signal(x, fs); r[f"{m}_{c}_share"] = near(x, r[f"{m}_{c}"]); raw, org = d[f"{m}raw_{c}"][a:a + L], d[f"{m}raw_original"][a:a + L]
                r[f"{m}_{c}_left"] = at(raw, r[f"{m}_original"]) / at(org, r[f"{m}_original"])      # strength at the original reading, 1 = as strong as before
            r["pos_at_ref_" + c] = near(pos[c][a:a + L], r["ref"]); r["pos_" + c] = hr_from_signal(pos[c][a:a + L], fs)
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(H + "/windows.csv.gz", index=False); K = pd.DataFrame(chk, columns=["recording", "diff", "factor"])
print(len(K), "videos; 36 on the original against the saved wave, largest difference in spreads:", K["diff"].max().round(4), "| placebo speeds", K.factor.value_counts().to_dict())
e = D.R36_original - D.ref; D["use"] = np.where(D.group == "stuck", (e > 15) & D.R36_original.between(110, 155), e.abs() <= 3); U = D[D.use]
print("\npulse left in the face colours (POS): share of power within 4 bpm of the finger\n", U.groupby("group")[["pos_at_ref_" + c for c in C]].mean().round(3).to_string())
def table(m, base="R36_original"):
    out = []
    for gname, G in U.groupby("group"):
        meds = G.groupby("recording")[base].median()
        for c in C[1:]:
            if f"{m}_{c}" not in G: continue
            x = G[f"{m}_{c}"]; same = (x - G[f"{m}_original"]).abs() <= 5; tr = (x - G.ref).abs() <= 5; other = np.mean([[(abs(x[G.recording == a] - meds[b]) <= 5).mean() for b in meds.index if b != a] for a in meds.index])
            by = lambda s: s.groupby(G.recording).mean(); b = by(same.astype(float)); rng = np.random.default_rng(0); bs = [b.sample(frac=1, replace=True, random_state=int(i)).mean() for i in rng.integers(0, 1e9, 2000)]
            out.append(dict(group=gname, copy=c, same=round(100 * b.mean(), 1), lo=round(100 * np.percentile(bs, 2.5), 1), hi=round(100 * np.percentile(bs, 97.5), 1), luck=round(100 * other, 1), near_finger=round(100 * by(tr.astype(float)).mean(), 1), in_115_145=round(100 * by(x.between(115, 145).astype(float)).mean(), 1), median=round(x.median(), 1), share=round(G[f"{m}_{c}_share"].median(), 2), left=round(G[f"{m}_{c}_left"].median(), 2), videos=len(b), windows=len(G)))
    return pd.DataFrame(out)
for m in ("R36", "R27"): t = table(m); print("\n", m, "\n", t.to_string(index=False)); t.to_csv(f"{H}/table_{m}.csv", index=False)
print("\nper stuck video, median reading of 36 in the stuck windows\n", U[U.group == "stuck"].groupby("recording")[["ref"] + ["R36_" + c for c in C]].median().round(0).join(v[["light"]]).to_string())
print("\nper good video\n", U[U.group == "good"].groupby("recording")[["ref"] + ["R36_" + c for c in C]].median().round(0).join(v[["light"]]).to_string())
dbl = U[U.group == "stuck"]; q = (dbl.R36_original / 2 - dbl.ref).abs() <= 5; print("\nstuck windows that are doubles: %.0f%%" % (100 * q.mean())); print(pd.DataFrame({c: ((dbl["R36_" + c] - dbl.R36_original).abs() <= 5).groupby(q).mean().mul(100).round(0) for c in C[1:]}).to_string())
