# 37 and the half-and-half mix on DLCN, same windows, scores and intervals as in the test of 36 (score36.py). usage: score_dlcn37.py [--part]
import sys, os, warnings; sys.path[:0] = ["/tmp/w/h", "/tmp/w", "foml_v3/arpos_check_2026-12-23/scripts"]; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rppg_utils import *
V, PART, B, W = "foml_v3/", "--part" in sys.argv, 10000, "/tmp/w/dlcn/pred37"; pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)
D = pd.read_csv(V + "rhythmformer_36_2026-12-24/dlcn/windows.csv.gz", low_memory=False); D["win"] = D.win.astype(int); n0 = len(D); rows = []
for n in D.recording.unique():
    f = f"{W}/{n}.npz"
    if not os.path.exists(f): assert PART, f; continue
    d = np.load(f); st, L = window_starts(len(d["e37"]), 30.0); assert all(np.isfinite(d[k]).all() and d[k].std() > 0 for k in ("e37", "emix")), n
    rows += [{"recording": n, "win": i, "HR_R37": hr_from_signal(d["e37"][s:s + L], 30.0), "HR_MIX": hr_from_signal(d["emix"][s:s + L], 30.0)} for i, s in enumerate(st)]
D = D.merge(pd.DataFrame(rows), on=["recording", "win"], how="inner", validate="1:1"); assert PART or len(D) == n0, (len(D), n0)
print(f"{D.person_id.nunique()} people, {D.recording.nunique()} videos, {len(D)} of {n0} moments")
MS = ["R36", "R37", "MIX", "R27", "R31", "POS"]; S = [("all", D), ("good finger", D[D.finger == "ok"])] + [(g, D[D.light == g]) for g in ("FI&FP", "VI&FP", "FI&VP", "VI&VP")] + [(str(c), D[D.condition == c]) for c in sorted(D.condition.unique())]; S = [(s, d.reset_index(drop=True)) for s, d in S if len(d)]
R = pd.DataFrame([{"set": s, **evaluate(d, m, n_boot=B)} for s, d in S for m in MS]); P = pd.DataFrame([{"set": s, **paired_bootstrap(d, a, b, n_boot=B)} for s, d in S for a, b in (("R37", "R36"), ("R37", "R27"), ("MIX", "R36"), ("MIX", "R27"), ("R37", "MIX"))])
print(R.pivot(index="set", columns="method", values="MAE").loc[[s for s, _ in S], MS].round(2).to_string()); print(R[R.set == "all"][["method", "MAE", "MAE_lo", "MAE_hi", "RMSE", "r", "bias", "n_people", "n_windows"]].round(2).to_string(index=False)); print(P[["set", "compare", "diff", "lo", "hi"]].round(2).to_string(index=False))
E = pd.DataFrame({m: (D["HR_" + m] - D.HR_ref).abs() for m in MS}); b = pd.cut(D.HR_ref, [40, 60, 80, 100, 120, 240]); print(E.groupby(b, observed=True).mean().round(2).assign(n=E.groupby(b, observed=True).size()).to_string())
q = E.groupby(D.person_id).mean(); print(pd.DataFrame({"within 5 (%)": 100 * (E <= 5).mean(), "off >20 (%)": 100 * (E > 20).mean(), "read 110 to 150 while the heart is below 90 (%)": pd.Series({m: 100 * ((D.HR_ref < 90) & D["HR_" + m].between(110, 150)).mean() for m in MS}), "median person": q.median(), "37 or mix better than 36, people": pd.Series({m: (q[m] < q.R36 - .05).sum() for m in MS})}).round(2).to_string())
if not PART:
    O = V + "harder_videos_kaggle_2026-12-24/dlcn_37"; os.makedirs(O, exist_ok=True); D[["recording", "person_id", "win", "HR_ref", "HR_R27", "HR_R31", "HR_R36", "HR_R37", "HR_MIX", "light", "condition", "finger"]].to_csv(O + "/windows.csv.gz", index=False); R.to_csv(O + "/results.csv", index=False); P.to_csv(O + "/paired.csv", index=False)
