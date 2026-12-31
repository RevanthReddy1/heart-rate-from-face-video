import os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = pd.read_csv(H + "/windows.csv.gz"); e = D.R36_original - D.ref
U = D[np.where(D.group == "stuck", (e > 15) & D.R36_original.between(110, 155), e.abs() <= 3)]; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
rows = [("original", "Real video"), ("flat", "1. Face invisible"), ("photo_still", "2a. Photo, no lamp"), ("photo", "2b. Photo with the lamp"), ("nopulse", "3. Video without the pulse"), ("placebo", "Control: wrong rhythm\ntaken out")]
per = lambda f: {g: x.groupby("recording").mean().mean() * 100 for g, x in f.groupby(U.group.values)}
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, facecolor="white"); col = {"stuck": "#257de0", "good": "#e8743b"}
for a, title, val in ((ax[0], "How often 36 says 110 to 155", lambda c: {g: U[U.group == g].assign(h=U["R36_" + c].between(110, 155)).groupby("recording").h.mean().mean() * 100 for g in col}),
                      (ax[1], "Strength left at the answer of the real video", lambda c: {g: 100 * U[U.group == g].groupby("recording")["R36_" + c + "_left"].median().median() for g in col})):
    for i, (c, name) in enumerate(rows):
        for k, g in enumerate(col): x = val(c)[g]; a.barh(i + (k - .5) * .36, x, .33, color=col[g], label={"stuck": "14 videos stuck near 130", "good": "14 videos read right"}[g] if i == 0 else None); a.text(x + 1.5, i + (k - .5) * .36, f"{x:.0f}%", va="center", color="#191919", fontsize=10)
    a.set_yticks(range(len(rows)), [r[1] for r in rows]); a.set_xlim(0, 115); a.set_xticks([0, 50, 100], ["0%", "50%", "100%"]); a.set_title(title, loc="left", fontsize=12, color="#191919"); a.grid(axis="x", color="#e7e7e7", lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors="#666666"); [s.set_visible(False) for s in a.spines.values()]
ax[0].invert_yaxis(); [t.set_color("#191919") for t in ax[0].get_yticklabels()]
fig.suptitle("Without the pulse, 36 still says about 130 in the stuck videos", x=.01, ha="left", fontsize=14, fontweight="bold", color="#191919"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower left", ncol=2, frameon=False, bbox_to_anchor=(.0, -.01)); fig.tight_layout(rect=(0, .05, 1, .97), w_pad=2.5); fig.savefig(H + "/part_a.png", dpi=170)
