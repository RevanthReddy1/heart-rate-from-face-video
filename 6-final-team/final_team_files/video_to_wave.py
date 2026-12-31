"""One face video -> the pulse wave of our small network that uses colours and the tiny head movement (174,673 numbers, one network for front and side cameras).
Everything in one file. Made on 24 Dec 2026.

python video_to_wave.py <video> <true frames per second> <output folder> <name>
python video_to_wave.py --list <items.json> <output folder> [slot slots]      items: [{"name":..., "path":..., "fps":...}]
Writes <output folder>/mot_wide/<name>.npz with est (1780 values, 30 per second, starting at the first picture), fs=30, name.
Needs next to it: colours_and_movement.pt fl.task canon.npy tri.npy. Packages: numpy scipy pandas opencv mediapipe imageio-ffmpeg torch.
Videos must be 640 wide x 480 high like MCD. Give the TRUE frame rate (mcd_true_fps.csv), not the one in the file.
"""
import os,sys,json; os.environ.setdefault('GLOG_minloglevel','3')
import numpy as np,pandas as pd,cv2,imageio_ffmpeg,mediapipe as mp,torch,torch.nn as nn
from scipy import signal
from scipy.ndimage import uniform_filter1d as uf
from mediapipe.tasks import python as mpp; from mediapipe.tasks.python import vision
HERE=os.path.dirname(os.path.abspath(__file__)); cv2.setNumThreads(1); H,W=480,640; T_OUT=1780
SOS=signal.butter(3,[.7,4.],btype='bandpass',fs=30.,output='sos')
def band(x,ax=0): return signal.sosfiltfilt(SOS,signal.detrend(x,axis=ax),axis=ax)

# ---- 72 small face areas (8 columns x 9 rows on the face mesh), eyes and mouth left out
C=np.load(f'{HERE}/canon.npy'); T=np.load(f'{HERE}/tri.npy'); x0,y0=C.min(0); x1,y1=C.max(0); ce=C[T].mean(1)
LAB=(np.clip((ce[:,1]-y0)/(y1-y0)*9,0,8).astype(int)*8+np.clip((ce[:,0]-x0)/(x1-x0)*8,0,7).astype(int)+1).astype(np.uint8)
def ring(ids):
    h=cv2.convexHull((C[ids]*1000).astype(np.float32)); return np.array([cv2.pointPolygonTest(h,tuple(map(float,c*1000)),False)>=0 for c in ce])
for i,r in ((73,[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7]),(74,[263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249]),(75,[61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146])): LAB[ring(r)]=i
LB=np.where(LAB<=72,LAB,0); SG=np.sign(np.cross(np.c_[C[T[:,1]]-C[T[:,0]],np.zeros(len(T))],np.c_[C[T[:,2]]-C[T[:,0]],np.zeros(len(T))])[:,2])

def frames(path):
    g=imageio_ffmpeg.read_frames(path,pix_fmt='rgb24',output_params=['-fps_mode','passthrough']); m=next(g); w,h=m['size']; yield float(m['fps'])
    for k,b in enumerate(g):
        if k>=1800: break
        yield np.frombuffer(b,np.uint8).reshape(h,w,3)
    g.close()

def marks(path):
    """face points: found in every 4th picture, filled in between, average of 5"""
    lm=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpp.BaseOptions(model_asset_path=f'{HERE}/fl.task'),running_mode=vision.RunningMode.VIDEO,num_faces=1))
    it=frames(path); fps=next(it); P=[]; miss=0; nan=np.full((468,2),np.nan,np.float32)
    for k,f in enumerate(it):
        assert f.shape[:2]==(H,W),f.shape
        q=nan
        if k%4==0:
            r=lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=f),int(round(k*1000/fps)))
            if r.face_landmarks: q=np.array([(p.x*f.shape[1],p.y*f.shape[0]) for p in r.face_landmarks[0]],np.float32)[:468]
            else: miss+=1
        P.append(q)
    lm.close(); P=np.stack(P)
    if miss>=(len(P)+3)//4: raise RuntimeError('no face')
    return pd.DataFrame(P.reshape(len(P),-1)).interpolate(limit_direction='both').rolling(5,center=True,min_periods=1).mean().to_numpy(np.float32).reshape(P.shape)

def draw(p,a,b,lab):
    q=np.round((p-a)*8).astype(np.int32); t=p[T]; ar=(t[:,1,0]-t[:,0,0])*(t[:,2,1]-t[:,0,1])-(t[:,1,1]-t[:,0,1])*(t[:,2,0]-t[:,0,0]); vis=ar*SG>0; L=np.zeros((b[1]-a[1],b[0]-a[0]),np.uint8)
    for tr,l in zip(q[T[vis]],lab[vis]): cv2.fillConvexPoly(L,tr,int(l),shift=3)
    return L.ravel()

def votes2(P,path):
    """vote 2: change since 3 pictures ago (at most 3 steps), since 6 pictures ago (5 steps), and against the pixel's own average of one second (3 steps)"""
    n=len(P)
    O=np.zeros((n,3,73,3),np.float32); A=np.zeros((n,73),np.float32); M=np.zeros((n,73,3),np.float32); it=frames(path); next(it)
    x0,y0=np.maximum(np.floor(P.reshape(-1,2).min(0)).astype(int)-2,0); x1,y1=np.minimum(np.ceil(P.reshape(-1,2).max(0)).astype(int)+3,[W,H]); F=[]
    for k,f in enumerate(it):
        if k>=n: break
        F.append(f[y0:y1,x0:x1].copy())
    F=np.stack(F); n=min(n,len(F)); r=[0,0,np.zeros(F.shape[1:],np.int32)]
    for k in range(n):
        p=P[k]; a=np.maximum(np.floor(p.min(0)).astype(int)-2,[x0,y0]); b=np.minimum(np.ceil(p.max(0)).astype(int)+3,[x1,y1]); l=draw(p,a,b,LB); cnt=np.bincount(l,minlength=73); A[k]=cnt; d=np.maximum(cnt,1); s=(slice(a[1]-y0,b[1]-y0),slice(a[0]-x0,b[0]-x0)); c=F[k][s].astype(np.float32)
        av=lambda z:np.stack([np.bincount(l,z[...,j].ravel(),minlength=73)/d for j in range(3)],1); M[k]=av(c); u,v=max(k-15,0),min(k+16,n)
        while r[1]<v: r[2]+=F[r[1]]; r[1]+=1
        while r[0]<u: r[2]-=F[r[0]]; r[0]+=1
        O[k,2]=av(np.clip(c-r[2][s]/(v-u),-3,3))
        if k>=3: O[k,0]=av(np.clip(c-F[k-3][s],-3,3))
        if k>=6: O[k,1]=av(np.clip(c-F[k-6][s],-5,5))
    return O[:,:,1:],A[:,1:],M[:,1:]

def clock(s,fps):
    """from the pictures' times to 30 per second"""
    n=len(s); t=np.arange(T_OUT)/30.; tt=np.arange(n)/fps; i=np.minimum(np.searchsorted(tt,t,side='right')-1,n-2).clip(0); q=((t-tt[i])/(tt[i+1]-tt[i]))[:,None]; return s[i]*(1-q)+s[i+1]*q
def scale(x,al,eps=1e-12): return np.clip(x/(np.median(x[:,al].std(-1))+eps),-60,60)

def every4(P):
    """the face points of every 4th picture, straight lines in between"""
    p4=P[::4].astype(np.float16).astype(np.float32); n=len(P); i=np.minimum(np.arange(n)/4,len(p4)-1); j=i.astype(int); j1=np.minimum(j+1,len(p4)-1); w=(i-j)[:,None,None]; return (p4[j]*(1-w)+p4[j1]*w).astype(np.float32)

def head_movement(F,P,x0,y0):
    """how far the picture inside the face has moved since the first picture (optical flow, median), in picture points"""
    n=len(F); dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); cl=cv2.createCLAHE(3.,(4,4)); d=np.zeros((n,2),np.float32); g0=None
    for k in range(n):
        g=cl.apply(cv2.cvtColor(cv2.resize(F[k],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY))
        if g0 is not None: w=dis.calc(g0,g,None); m=np.zeros(g.shape,np.uint8); h=cv2.convexHull(((P[k]-[x0,y0])/2).astype(np.float32)); cv2.fillConvexPoly(m,h.astype(np.int32),1); d[k]=np.median(w[m>0],0)*2
        g0=g
    return np.cumsum(d,0)

def steady_mesh(P,fl,fps):
    """the mesh moves with the picture itself; its own shape, size and the rest only change slowly (3 s)"""
    ce=P.mean(1); Q=P-ce[:,None]; z=Q[...,0]+1j*Q[...,1]; ref=np.median(Q,0); ref=ref[:,0]+1j*ref[:,1]; a=(z*ref.conj()).sum(1)/(np.abs(ref)**2).sum(); sh=z/a[:,None]; sm=lambda x,s:uf(x,2*int(s*fps)+1,axis=0,mode='nearest'); smc=lambda x,s:sm(x.real,s)+1j*sm(x.imag,s)
    r=fl-sm(fl,4); z=smc(sh,3)*smc(a,3)[:,None]; return (np.stack([z.real,z.imag],2)+(sm(ce-r,3)+r)[:,None]).astype(np.float32)

def steady_colours(P,path,fps):
    n=len(P); it=frames(path); next(it); x0,y0=np.maximum(np.floor(P.reshape(-1,2).min(0)).astype(int)-12,0); x1,y1=np.minimum(np.ceil(P.reshape(-1,2).max(0)).astype(int)+13,[W,H]); F=[]
    for k,f in enumerate(it):
        if k>=n: break
        F.append(f[y0:y1,x0:x1].copy())
    F=np.stack(F); n=min(n,len(F)); P=P[:n]; fl=head_movement(F,P,x0,y0); S=steady_mesh(P,fl,fps); O=np.zeros((n,72,3),np.float32); A=np.zeros((n,72),np.uint16)
    for k in range(n):
        p=S[k]; a=np.clip(np.floor(p.min(0)).astype(int)-2,[x0,y0],[x1-10,y1-10]); b=np.minimum(np.ceil(p.max(0)).astype(int)+3,[x1,y1]); l=draw(p,a,b,LB); cnt=np.bincount(l,minlength=73); A[k]=cnt[1:]; c=F[k][a[1]-y0:b[1]-y0,a[0]-x0:b[0]-x0]; O[k]=np.stack([np.bincount(l,c[...,j].ravel(),minlength=73) for j in range(3)],1)[1:]/np.maximum(cnt,1)[1:,None]
    return O,A,fl

def logs(m,w,n,fps):
    """areas x colours: logarithm, 30 per second, only heart rhythms"""
    m=m.astype(float).copy(); m[w<20]=np.nan; t=np.arange(T_OUT)/30.; tt=np.arange(n)/fps; X=np.zeros((T_OUT,72,3)); bad=np.zeros(72,bool)
    for g in range(72):
        ok=np.isfinite(m[:,g,0])&(m[:,g].min(1)>1)
        if ok.mean()<.7: bad[g]=True; continue
        for j in range(3): X[:,g,j]=np.interp(t,tt[ok],np.log(m[ok,g,j]))
    x=band(X.reshape(T_OUT,-1)); x[:,np.repeat(bad,3)]=0; x=x.reshape(T_OUT,72,3).transpose(2,1,0); return np.clip(x/(np.median(x[:,~bad].std(-1))+1e-12),-60,60).astype(np.float16),bad

S1=signal.butter(3,[.7,4],btype='bandpass',fs=30,output='sos'); S2=signal.butter(3,[3,10],btype='bandpass',fs=30,output='sos')
def movement(f,fps):
    """sideways and up-down, slow band (0.7 to 4 per second) and fast band (3 to 10), each divided by its own size over 3 s, and how big the movement is"""
    t=np.arange(T_OUT)/30; tt=np.arange(len(f))/fps; m=np.stack([np.interp(t,tt,f[:,k]) for k in (0,1)]); o=[]
    for S in (S1,S2): b=signal.sosfiltfilt(S,m,axis=1); r=np.sqrt(uf(b**2,91,axis=1,mode='nearest')); o+=list(np.clip(b/(r+.003),-4,4)); lv=np.log2(np.sqrt((r**2).sum(0))+.01)
    return np.stack(o+[np.clip((lv+4)/2,-4,4)]).astype(np.float16)

def pixels(P,path):
    """how many picture points every area has in the plain mesh, 0 if it is hidden or black too often (decides which areas may vote)"""
    N=np.zeros((len(P),72)); ok=np.zeros((len(P),72),bool); it=frames(path); next(it)
    for k,f in enumerate(it):
        if k>=len(P): break
        p=P[k]; a=np.maximum(np.floor(p.min(0)).astype(int)-2,0); b=np.minimum(np.ceil(p.max(0)).astype(int)+3,[W,H]); l=draw(p,a,b,LAB); c=f[a[1]:b[1],a[0]:b[0]]; N[k]=np.bincount(l,minlength=80)[1:73]; m=np.stack([np.bincount(l,c[...,j].ravel(),minlength=80)[1:73] for j in range(3)]).min(0)/np.maximum(N[k],1); ok[k]=(N[k]>=20)&(m>1)
    return np.where(ok.mean(0)<.7,0,np.median(N,0)).astype(np.float32)

def inputs(path,fps):
    P0=marks(path); P=every4(P0); O,A,M=votes2(P,path); n=len(O); SM,SA,fl=steady_colours(P[:n],path,fps); s,_=logs(SM,SA.astype(float),len(SM),fps); mv=movement(fl,fps); cnt=pixels(P0,path)
    o=np.where((A>=20)[:,None,:,None],O,0); a=np.maximum((M*A[...,None]).sum(0)/np.maximum(A.sum(0),1)[:,None],1); o=o/a[None,None]; o[:,:2]=np.cumsum(o[:,:2],0); o=band(clock(o.reshape(n,-1),fps)).reshape(T_OUT,3,72,3).transpose(1,3,2,0); al=np.median(A,0)>40; v2=np.concatenate([scale(z,al) for z in o]).astype(np.float16)
    return s,v2,mv,cnt


# ---- the network
F_=nn.functional
class Comb(nn.Module):
    """makes the strongest rhythm of every 10 s stronger"""
    def __init__(s,L=300,hop=75,nf=1024): super().__init__(); s.L,s.hop,s.nf=L,hop,nf; s.b=nn.Parameter(torch.tensor(1.)); f=torch.fft.rfftfreq(nf,1/30.); s.register_buffer('m',((f>=.65)&(f<=4.2)).float()); s.register_buffer('h',torch.hann_window(L))
    def forward(s,p):
        B,T=p.shape; pad=s.L//2; q=F_.pad(p[:,None],(pad,pad+s.hop),mode='replicate')[:,0]; w=q.unfold(1,s.L,s.hop); z=torch.fft.rfft((w-w.mean(-1,keepdim=True))*s.h,s.nf); P=(z.abs()**2)*s.m; P=P/(P.amax(-1,keepdim=True)+1e-9); G=(P+1e-6)**s.b.clamp(.1,3)*s.m
        G=F_.avg_pool1d(G.reshape(-1,1,G.shape[-1]),5,1,2).reshape(G.shape); o=torch.fft.irfft(z*G,s.nf)[...,:s.L]*s.h; n=o.shape[1]; out=torch.zeros(B,(n-1)*s.hop+s.L,dtype=p.dtype); nor=torch.zeros(out.shape[1])
        idx=(torch.arange(n)[:,None]*s.hop+torch.arange(s.L)[None]).reshape(-1); out=out.index_add(1,idx,o.reshape(B,-1)); nor=nor.index_add(0,idx,(s.h**2).repeat(n)); out=(out/nor.clamp(min=.1))[:,pad:pad+T]; return out/(out.std(1,keepdim=True)+1e-6)
class Net(nn.Module):
    """the same small network looks at every area, gives it a weight, the weighted mean becomes the pulse"""
    def __init__(s,ch,w=24,w2=32):
        super().__init__(); c=lambda a,k:nn.Conv1d(a,a,5,padding=2*k,dilation=k); s.i=nn.Conv1d(ch,w,1); s.e=nn.ModuleList([c(w,k) for k in (1,2,4)]); s.a=nn.Conv1d(w,1,1); s.v=nn.Conv1d(w,w,1); s.j=nn.Conv1d(w,w2,1); s.b=nn.ModuleList([c(w2,k) for k in (1,2,4,8,16)]); s.o=nn.Conv1d(w2,1,1); s.c=Comb(); s.j2=nn.Conv1d(w2+2,w2,1); s.b2=nn.ModuleList([c(w2,k) for k in (1,2,4,8)]); s.o2=nn.Conv1d(w2,1,1)
    def forward(s,x,al):
        B,C,G,T=x.shape; h=s.i(x.transpose(1,2).reshape(B*G,C,T))
        for e in s.e: h=h+torch.relu(e(h))
        a=F_.avg_pool1d(s.a(h),91,1,45,count_include_pad=False).reshape(B,G,T).masked_fill(~al[:,:,None],-1e9).softmax(1); h=s.j((a[:,:,None]*s.v(h).reshape(B,G,-1,T)).sum(1))
        for b in s.b: h=h+torch.relu(b(h))
        p=s.o(h).squeeze(1); q=p/(p.std(1,keepdim=True)+1e-6); h=s.j2(torch.cat([h,q[:,None],s.c(q)[:,None]],1))
        for b in s.b2: h=h+torch.relu(b(h))
        return s.o2(h).squeeze(1)
NET=None
def load():
    global NET
    if NET is None: k=torch.load(f'{HERE}/colours_and_movement.pt',map_location='cpu'); NET=Net(k['i.weight'].shape[1],k['i.weight'].shape[0],k['j.weight'].shape[0]); NET.load_state_dict(k); NET.eval()
    return NET
@torch.no_grad()
def wave(path,fps):
    s,v,mv,cnt=inputs(path,fps); al=cnt>40; X=np.concatenate([s,v,np.broadcast_to(mv[:,None],(5,72,T_OUT))],0).astype(np.float32); X[:3]/=np.median(X[:3,al].std(-1))+1e-6; X=np.clip(X,-8,8); X[:,~al]=0
    return band(load()(torch.tensor(X[None]),torch.tensor(al[None]))[0].numpy().astype(float)).astype(np.float32)
if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='--list': items=json.load(open(sys.argv[2])); out=sys.argv[3]; items=items[int(sys.argv[4])::int(sys.argv[5])] if len(sys.argv)>4 else items
    else: items=[dict(name=sys.argv[4],path=sys.argv[1],fps=float(sys.argv[2]))]; out=sys.argv[3]
    os.makedirs(f'{out}/mot_wide',exist_ok=True)
    for it in items:
        f=f'{out}/mot_wide/{it["name"]}.npz'
        if os.path.exists(f): continue
        try: np.savez(f,est=wave(it['path'],float(it['fps'])),fs=30.,name=it['name']); print(it['name'],'done',flush=True)
        except Exception as e: print(it['name'],'FAILED',repr(e)[:200],flush=True)
