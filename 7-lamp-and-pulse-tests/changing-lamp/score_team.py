# final team with the mix against the final team of now, 120 validation people, same moments
import sys, numpy as np, pandas as pd, new_model as nm
F='foml_v3/'; S=F+'harder_videos_kaggle_2026-12-24/team_with_the_mix/'; D=pd.read_csv(F+'new_model_2026-12-24/results/validation_windows.csv.gz')[['name','person','cam','hr','clean']]; out=[]
from rppg_utils import *
def alone(e,fs): st,L=window_starts(len(e),fs); return np.array([hr_from_signal(e[s:s+L],fs) for s in st])
for n,g in D.groupby('name',sort=False):
    z=np.load(F+f'rf_val_waves_2026-12-23/fs36_steady@1/{n}.npz'); fs=float(z['fs']); a=z['est'].astype(float); b=np.load(S+f'val_waves_steady/{n}.npz')['est'].astype(float); w=np.load(F+f'own_methods_2026-12-23/val_waves/mot_wide/{n}.npz')['est'].astype(float); t=np.arange(len(a))/fs; w=np.interp(t,np.arange(len(w))/30.,w)
    r={'36 alone':alone(a,fs),'mix alone':alone(b,fs),'36 followed':nm.read([a],fs)[0],'mix followed':nm.read([b],fs)[0],'team now (36 + small)':nm.read([a,w],fs)[0],'new team (mix + small)':nm.read([b,w],fs)[0],'team now, live':nm.read([a,w],fs,True)[0],'new team, live':nm.read([b,w],fs,True)[0]}; out.append(g.assign(**r))
A=pd.concat(out); M=list(A.columns[5:]); A.to_csv(S+'readings.csv.gz',index=False); print(A.name.nunique(),'videos,',A.person.nunique(),'people,',len(A),'moments'); rows={}
def P(c,m): return (A[m]-A[c]).abs().groupby([A.cam,A.person]).mean().unstack(0)
for m in M: a,b=P('hr',m),P('clean',m); rows[m]={**a.mean().to_dict(),'mean':a.mean().mean(),**(b.mean().add_suffix(' ok') if 0 else b.mean().rename(lambda k:k+', good finger')).to_dict(),'mean, good finger':b.mean().mean(),'off by more than 10, %':100*((A[m]-A.hr).abs()>10).mean()}
T=pd.DataFrame(rows).T; print(T.round(2).to_string()); T.to_csv(S+'results.csv')
def boot(d,k=None):
    X=(d if k is None else d[[k]]).to_numpy(); f=lambda x: np.nanmean(np.nanmean(x,axis=0)); r=np.random.default_rng(0); B=[f(X[r.integers(0,len(X),len(X))]) for _ in range(10000)]; return f(X),*np.percentile(B,[2.5,97.5]),(np.nanmean(X,axis=1)<0).sum()
for x,y in (('new team (mix + small)','team now (36 + small)'),('mix followed','team now (36 + small)'),('mix alone','36 alone'),('mix followed','36 followed'),('new team, live','team now, live')):
    d=P('hr',x)-P('hr',y); print(f'{x} minus {y}:',' | '.join(f'{k or "all"} %+.3f [%+.3f, %+.3f] better for %d'%boot(d,k) for k in (None,'front','left','right')))
d=boot(P('hr','new team (mix + small)')-P('hr','team now (36 + small)')); print('RULE (at most +0.05):','PASSED' if d[0]<=.05 else 'NOT PASSED'); g=boot(P('clean','new team (mix + small)')-P('clean','team now (36 + small)')); print('good finger %+.3f [%+.3f, %+.3f] better for %d'%g)
s=A[A.clean<=72]; print('slow hearts (up to 72) read double, %:',{m:round(100*((s[m]/s.clean-2).abs()<.2).mean(),2) for m in M})
