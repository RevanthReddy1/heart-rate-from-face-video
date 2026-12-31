# chooses 16 stuck and 16 good DLCN videos from the saved readings of 36, with rules written before any copy was made
import os, pandas as pd, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv("foml_v3/rhythmformer_36_2026-12-24/dlcn/windows.csv.gz"); e = d.HR_R36 - d.HR_ref
d["stuck"] = (e > 15) & d.HR_R36.between(110, 155) & (d.finger == "ok"); d["right"] = e.abs() <= 3; d["e27"] = (d.HR_R27 - d.HR_ref).abs()
v = d.groupby(["recording", "person_id", "light"]).agg(ref=("HR_ref", "median"), r36=("HR_R36", "median"), r27=("HR_R27", "median"), stuck=("stuck", "mean"), right=("right", "mean"), n=("win", "size")).reset_index()
S, G = v[v.stuck >= .6], v[(v.right >= .95) & v.ref.between(55, 100)]
print("candidates stuck", S.light.value_counts().to_dict(), S.person_id.nunique(), "people | good", G.light.value_counts().to_dict())
def take(X, want, used=()):
    X = X.sample(frac=1, random_state=0); out, seen = [], set(used)
    for l, k in want.items():
        for _, r in X[X.light == l].iterrows():
            if k == 0: break
            if r.person_id in seen: continue
            out.append(r); seen.add(r.person_id); k -= 1
    return pd.DataFrame(out)
n = S.drop_duplicates("person_id").shape[0]; order = ["FI&FP", "VI&FP", "FI&VP", "VI&VP"]
s = take(S, {l: 4 for l in order}); more = S[~S.recording.isin(s.recording) & ~S.person_id.isin(s.person_id)].sample(frac=1, random_state=1).drop_duplicates("person_id").head(16 - len(s)); s = pd.concat([s, more])
g = take(G, s.light.value_counts().to_dict())
p = pd.concat([s.assign(group="stuck"), g.assign(group="good")]).round(3); p.to_csv(H + "/videos.csv", index=False); print(p.to_string(index=False))
