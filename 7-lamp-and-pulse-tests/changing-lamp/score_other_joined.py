# scores of the joined model on one other dataset. usage: score_other_joined.py DATASET [save]
import sys, os, glob, warnings; warnings.filterwarnings('ignore'); sys.path[:0] = ['/tmp/w']
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from new_model import read, strengths
from rppg_utils import *
from ftp import BPM, follow, pulse_map
V = 'foml_v3/'; DS = sys.argv[1]; OUT = V + 'new_model_other_datasets_2026-12-24/' + DS + '/'
SRC = dict(ubfc='rhythmformer_check_ubfc_2026-12-22', rppg10='rhythmformer_check_rppg10_2026-12-22', dlcn='rhythmformer_check_dlcn_2026-12-23', scamps='rhythmformer_check_scamps_2026-12-23', arpos='rhythmformer_rebuilt_face_2026-12-24')[DS]
SIDEW = dict(ubfc=('rhythmformer_side_trained_ubfc_2026-12-23/windows.csv.gz', None), rppg10=('rhythmformer_check_rppg10_2026-12-22/side_trained/windows.csv.gz', None), dlcn=('rhythmformer_check_dlcn_2026-12-23/side_trained_network/windows.csv.gz', None), scamps=('rhythmformer_check_scamps_2026-12-23/side_trained/windows.csv.gz', None), arpos=(None, None))[DS][0]
def ftp_line(e, fs):                                              # No. 8: follow_the_pulse.py, settings unchanged, on the scoring windows
    st, L = window_starts(len(e), fs); M = []
    for s in st: y = e[s:s + L]; p = np.abs(np.fft.rfft((y - y.mean()) * np.hanning(L), 8192)) ** 2; M.append(np.interp(BPM, np.fft.rfftfreq(8192, 1 / fs) * 60, p))
    M = np.array(M); return follow([M / M.sum(1, keepdims=True)])
def old_wave(n):
    if DS == 'dlcn': return np.load(V + SRC + '/signals.npz')[n][:, 0].astype(float), 30.
    if DS == 'arpos': z = np.load(f'{V}{SRC}/waves/kaggle/{n}.npz'); return z['est'].astype(float), 30.
    z = np.load(f'{V}{SRC}/waves/{n}.npz'); return z['est' if 'est' in z.files else 'rf'].astype(float), float(z['fs' if 'fs' in z.files else 'fps'])
def new_waves(n):
    if DS == 'rppg10': a, fs = old_wave(n); b = np.load(f'{V}{SRC}/side_trained/waves/{n}.npz')['est'].astype(float); return [a, b], fs, ''
    if DS == 'arpos': a, fs = old_wave(n); b = np.load(f'{OUT}waves/side/{n}.npz')['est'].astype(float); assert len(a) == len(b); return [a, b], fs, ''
    z = np.load(f'{OUT}waves/{n}.npz'); return [z[k].astype(float) for k in ('est_front', 'est_side', 'est_front_vote', 'est_side_vote') if k in z.files], float(z['fs']), str(z['problem'])
def one(a):
    n, wins = a
    try: W, fs, prob = new_waves(n)
    except FileNotFoundError: return None
    e, f0 = old_wave(n); assert abs(fs - f0) < 1e-3 and all(abs(len(w) - len(e)) <= 1 for w in W), (n, fs, f0, [len(w) for w in W], len(e))
    h, s = read(W, fs); l, _ = read(W, fs, live=True); g = ftp_line(e, fs); st, L = window_starts(len(e), fs)
    r = pd.DataFrame(dict(win=np.arange(len(h)), HR_JOINED=h, sure=s, HR_LIVE=l, networks=len(W)))
    r = r.merge(pd.DataFrame(dict(win=np.arange(len(g)), HR_No8=g, again=[hr_from_signal(e[x:x + L], fs) for x in st])), on='win', how='outer')
    for k, w in zip(('front', 'side', 'front_vote', 'side_vote'), W): q = strengths(w, fs); t = BPM[q.argmax(1)]; r['ALONE_' + k] = pd.Series(t).reindex(r.index)
    if DS == 'arpos': r['HR_SIDE'] = pd.Series([hr_from_signal(W[1][x:x + L], fs) for x in st]).reindex(r.index)
    if len(W) == 4: r['HR_TWO'] = pd.Series(read(W[:2], fs)[0]).reindex(r.index)
    return r[r.win.isin(wins)].assign(recording=n, problem=prob) if DS != 'arpos' else r.set_index('win').reindex(np.minimum(wins, len(h) - 1)).reset_index(drop=True).assign(win=wins, recording=n, problem=prob)
if __name__ == '__main__':
    D = pd.read_csv(f'{V}{SRC}/windows.csv.gz', low_memory=False); n0, r0 = len(D), D.recording.nunique()
    if DS == 'arpos': D = D.rename(columns={'HR_kaggle, rebuilt': 'HR_RF', 'HR_kaggle, rebuilt, followed': 'HR_No8saved', 'HR_forest': 'HR_FOREST'})
    if SIDEW: q = pd.read_csv(V + SIDEW, low_memory=False); D = D.merge(q[['recording', 'win', [c for c in q if c in ('HR_RF2', 'HR_SIDE', 'HR_RFSIDE', 'HR_NEW')][0]]].set_axis(['recording', 'win', 'HR_SIDE'], axis=1), on=['recording', 'win'])
    assert len(D) == n0
    with ProcessPoolExecutor(4) as ex: R = [x for x in ex.map(one, [(n, g.win.to_numpy()) for n, g in D.groupby('recording')]) if x is not None]
    X = pd.concat(R, ignore_index=True); D = D.merge(X, on=['recording', 'win'], how='inner'); print(f'== {DS}: {D.recording.nunique()} of {r0} recordings, {D.person_id.nunique()} people, {len(D)} of {n0} windows | networks per video', X.groupby('recording').networks.first().value_counts().to_dict(), '| no reading', int(D.HR_JOINED.isna().sum()))
    print('   earlier network read again: largest difference', round((D.again - D.HR_RF).abs().max(), 3)); assert D.HR_JOINED.notna().all()
    if (X.problem != '').any(): print(X[X.problem != ''].groupby('recording').problem.first().to_string())
    MS = ['JOINED', 'LIVE', 'RF'] + (['SIDE'] if 'HR_SIDE' in D else []) + ['No8'] + (['TWO'] if 'HR_TWO' in D and D.HR_TWO.notna().all() else []) + [m for m in ('FOREST', 'POS') if 'HR_' + m in D]
    S = [('all moments', D)]
    if 'finger' in D and DS in ('ubfc', 'dlcn'): S.append(('good finger', D[D.finger == 'ok']))
    if DS == 'scamps': S.append(('doubled rate corrected', D[D.HR_ref_clean.notna()].assign(HR_ref=lambda q: q.HR_ref_clean)))
    if DS == 'arpos': S.append(('corrected heart rates', D[D['corrected heart rate'].notna()].assign(HR_ref=lambda q: q['corrected heart rate'])))
    if DS == 'dlcn': S += [(g, D[D.light == g]) for g in ('FI&FP', 'VI&FP', 'FI&VP', 'VI&VP')] + [(c, D[D.condition == c]) for c in ('rest', 'after')]
    B = 5000; S = [(s, d.reset_index(drop=True)) for s, d in S]; T = pd.DataFrame([dict(set=s, **evaluate(d, m, n_boot=B)) for s, d in S for m in MS]); P = []
    for s, d in S:
        pp = pd.DataFrame({m: (d['HR_' + m] - d.HR_ref).abs() for m in MS}).groupby(d.person_id).mean()
        for m in [x for x in MS if x not in ('JOINED', 'LIVE')]: P.append(dict(set=s, **paired_bootstrap(d, 'JOINED', m, n_boot=B), better_for=int((pp.JOINED < pp[m]).sum()), of=len(pp)))
    P = pd.DataFrame(P); pd.set_option('display.width', 230); print(T[['set', 'method', 'MAE', 'MAE_lo', 'MAE_hi', 'RMSE', 'bias', 'n_people', 'n_windows']].round(2).to_string(index=False)); print(P[['set', 'compare', 'diff', 'lo', 'hi', 'better_for', 'of']].round(2).to_string(index=False))
    E = pd.DataFrame({m: (D['HR_' + m] - D.HR_ref).abs() for m in MS}); pp = E.groupby(D.person_id).mean(); print(pd.DataFrame({'within 5 (%)': 100 * (E <= 5).mean(), 'off >20 (%)': 100 * (E > 20).mean(), 'median': E.median(), 'median person': pp.median()}).round(2).T.to_string())
    band = pd.cut(D.HR_ref, [30, 60, 80, 100, 120, 240]); print(E.groupby(band, observed=True).mean().round(2).assign(n=E.groupby(band, observed=True).size()).to_string())
    k = pp.assign(d=pp.JOINED - pp.No8, true=D.groupby('person_id').HR_ref.mean()).sort_values('d'); print(k.round(2).iloc[np.r_[0:4, -4:0]].to_string())
    if 'HR_No8saved' in D: print('No. 8 again, largest difference to the saved readings:', round((D.HR_No8 - D.HR_No8saved).abs().max(), 3))
    print('each network alone, highest peak:', {c: round((D[c] - D.HR_ref).abs().groupby(D.person_id).mean().mean(), 2) for c in D if c.startswith('ALONE_')}); sq = D.sure >= D.sure.quantile(.1); print('surest 90%:', round(E.JOINED[sq].groupby(D.person_id[sq]).mean().mean(), 2))
    if 'save' in sys.argv: os.makedirs(OUT, exist_ok=True); D.drop(columns=['again']).to_csv(OUT + 'windows.csv.gz', index=False); T.to_csv(OUT + 'results.csv', index=False); P.to_csv(OUT + 'paired.csv', index=False)
