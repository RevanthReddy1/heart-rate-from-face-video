# calmer face outline that still moves with the head: the real movement is measured in the picture itself (optical flow inside the face),
# the outlines are put on top of each other with that movement taken out, a pixel stays if more than half of the frames within +-H s have it, then the outline is moved back
import sys, os, json, numpy as np, cv2
from scipy.ndimage import uniform_filter1d
from concurrent.futures import ProcessPoolExecutor
SIZE=72; P=24; C=SIZE+2*P; H=float(sys.argv[1]); O=sys.argv[2]; os.makedirs(O,exist_ok=True); cv2.setNumThreads(1)
def motion(v,m):
    g=[cv2.cvtColor(np.ascontiguousarray(f),cv2.COLOR_RGB2GRAY) for f in v]; cl=cv2.createCLAHE(3.,(4,4)); g=[cl.apply(x) for x in g]
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); d=np.zeros((len(v),2),np.float32)
    for t in range(1,len(v)):
        w=dis.calc(g[t-1],g[t],None); k=m[t-1]&m[t]
        if k.sum()>50: d[t]=np.median(w[k],axis=0)
    return np.cumsum(d,axis=0)
def one(it):
    n=it['name']; p='/tmp/w/faces/'+n; q=O+'/'+n; v=np.load(p+'.npy'); m=np.unpackbits(np.load(p+'_mask.npy'),axis=1,count=SIZE*SIZE).reshape(-1,SIZE,SIZE).astype(bool)
    pos=motion(v,m); h=int(H*it['fps']); slow=uniform_filter1d(pos,8*h+1,axis=0,mode='nearest'); r=np.clip(pos-slow,-P+1,P-1)      # only the movement within a few seconds matters
    # slow part: handled block by block through differences, r keeps it small enough for the canvas
    S=np.stack([cv2.warpAffine(x.astype(np.float32),np.float32([[1,0,P-a],[0,1,P-b]]),(C,C)) for x,(a,b) in zip(m,r)])
    A=uniform_filter1d(S,2*h+1,axis=0,mode='nearest')
    c=np.stack([cv2.warpAffine(x,np.float32([[1,0,a-P],[0,1,b-P]]),(SIZE,SIZE)) for x,(a,b) in zip(A,r)])>.5
    ar=c.sum((1,2)); bad=ar<.3*np.median(m.sum((1,2))); c[bad]=m[bad]
    if not os.path.lexists(q+'.npy'): os.symlink(p+'.npy',q+'.npy')
    np.save(q+'_mask.npy',np.packbits(c.reshape(len(c),-1),axis=1)); np.save(q+'_pos.npy',pos)
    f=lambda z:(np.abs(np.diff(z.astype(np.float32),axis=0)).sum((1,2))/np.maximum(z.sum((1,2))[1:],1)).mean(); iou=((m&c).sum((1,2))/np.maximum((m|c).sum((1,2)),1)).mean()
    return n,it['camera'],f(m),f(c),iou,np.abs(np.diff(pos,axis=0)).mean()
if __name__=='__main__':
    import pandas as pd
    V=json.load(open('/tmp/w/val_items.json')); 
    if len(sys.argv)>3: V=[i for i in V if i['name'] in sys.argv[3].split(',')]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(one,V))
    D=pd.DataFrame(R,columns=['name','cam','change','steady','iou','movement']); D.to_csv(O+'/change.csv',index=False); print(D.groupby('cam')[['change','steady','iou','movement']].mean().round(4)); 
    if len(D)<20: print(D.round(4).to_string())
