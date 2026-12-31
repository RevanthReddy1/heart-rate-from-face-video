# more numbers for part A from windows.csv.gz: per video counts, by lamp, how well "left" separates stuck from right
import os, numpy as np, pandas as pd; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = pd.read_csv(H + "/windows.csv.gz")
e = D.R36_original - D.ref; D["use"] = np.where(D.group == "stuck", (e > 15) & D.R36_original.between(110, 155), e.abs() <= 3); U = D[D.use].copy()
for c in ("flat", "photo_still", "photo", "nopulse", "placebo"):
    U["s_" + c] = (U["R36_" + c] - U.R36_original).abs() <= 5; U["h_" + c] = U["R36_" + c].between(110, 155)
V = U.groupby(["group", "light", "recording"]).agg(**{k: (k, "mean") for k in U.columns if k[:2] in ("s_", "h_")}, **{"left_" + c: ("R36_" + c + "_left", "median") for c in ("flat", "photo_still", "photo", "nopulse", "placebo")}, n=("win", "size")).reset_index()
print(V.round(2).to_string()); g = V.groupby("group")
print("\nvideos where at least half of the readings say 110 to 155:\n", g[[c for c in V if c[:2] == "h_"]].agg(lambda x: (x >= .5).sum()).to_string()); print("\nmean share of readings between 110 and 155:\n", g[[c for c in V if c[:2] == "h_"]].mean().round(2).to_string())
print("\nvideos where at least half of the readings stay:\n", g[[c for c in V if c[:2] == "s_"]].agg(lambda x: (x >= .5).sum()).to_string()); print("\nmedian strength left:\n", g[[c for c in V if c[:5] == "left_"]].median().round(2).to_string())
from scipy.stats import rankdata
def auc(x, y): r = rankdata(x); n1 = y.sum(); return (r[y].sum() - n1 * (n1 + 1) / 2) / n1 / (len(y) - n1)
y = (U.group == "stuck").to_numpy(); print("\nhow well one number separates stuck from right readings (0.5 = coin, 1 = perfect):", {"no pulse, strength left": round(auc(U.R36_nopulse_left, y), 3), "no pulse, difference in bpm": round(auc(-(U.R36_nopulse - U.R36_original).abs(), y), 3), "share of the main peak (present Not sure)": round(auc(-U.R36_original_share, y), 3), "difference to 27": round(auc((U.R27_original - U.R36_original).abs(), y), 3)})
print(U.groupby(["group", "light"])[["s_nopulse", "s_placebo", "h_nopulse"]].mean().round(2))
