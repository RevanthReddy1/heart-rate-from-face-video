# 37 and the mix, alone and with following, against the final team and No. 8 on DLCN, same moments
import sys, warnings; sys.path[:0]=["/tmp/w/h","/tmp/w","foml_v3/arpos_check_2026-12-23/scripts"]; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rppg_utils import *; from follow_the_pulse import BPM, follow, pulse_map
V='foml_v3/'; N=V+'harder_videos_kaggle_2026-12-24/dlcn_37/'
D=pd.read_csv(N+'windows.csv.gz'); t=pd.read_csv(V+'new_model_other_datasets_2026-12-24/final_team/dlcn/windows.csv.gz',usecols=['recording','win','HR_TEAM','HR_No8','HR_R36F','HR_SMALL','HR_ref']).rename(columns={'HR_ref':'ref2'}); D=D.merge(t,on=['recording','win'],validate='1:1'); assert len(D)==39718 and np.allclose(D.HR_ref,D.ref2)
def followed(e,fs):
    st,L=window_starts(len(e),fs); M=[]
    for s in st: y=e[s:s+L]; p=np.abs(np.fft.rfft((y-y.mean())*np.hanning(L),8192))**2; M.append(np.interp(BPM,np.fft.rfftfreq(8192,1/fs)*60,p))
    M=np.array(M); return follow([M/M.sum(1,keepdims=True)])
rows=[]
for n in D.recording.unique():
    d=np.load(f'/tmp/w/dlcn/pred37/{n}.npz'); a,b=followed(d['e37'],30.),followed(d['emix'],30.); rows+=[(n,i,x,y) for i,(x,y) in enumerate(zip(a,b))]
D=D.merge(pd.DataFrame(rows,columns=['recording','win','HR_R37F','HR_MIXF']),on=['recording','win'],validate='1:1',how='left'); assert D.HR_MIXF.notna().all()
MS=['R36','R36F','R37','R37F','MIX','MIXF','No8','SMALL','TEAM']; S=[('all',D),('good finger',D[D.finger=='ok'])]+[(g,D[D.light==g]) for g in ('FI&FP','VI&FP','FI&VP','VI&VP')]; S=[(s,d.reset_index(drop=True)) for s,d in S]
R=pd.DataFrame([{'set':s,**evaluate(d,m,n_boot=10000)} for s,d in S for m in MS]); print(R.pivot(index='set',columns='method',values='MAE').loc[[s for s,_ in S],MS].round(2).to_string()); print(R[R.set=='all'][['method','MAE','MAE_lo','MAE_hi','r','bias']].round(2).to_string(index=False))
P=pd.DataFrame([{'set':s,**paired_bootstrap(d,a,b,n_boot=10000)} for s,d in S[:2] for a,b in (('MIX','TEAM'),('R37','TEAM'),('MIXF','TEAM'),('R37F','TEAM'),('MIXF','No8'),('R37F','No8'),('MIXF','MIX'))]); print(P[['set','compare','diff','lo','hi']].round(2).to_string(index=False))
D.drop(columns='ref2').to_csv(N+'windows.csv.gz',index=False); R.to_csv(N+'against_the_final_team.csv',index=False); P.to_csv(N+'against_the_final_team_paired.csv',index=False)
