"""Gilbreth 计时循环图 2026：手部轨迹 -> 光轨版画。
加性累积（密度即亮度）+ 辉光；虚线间距编码速度；追踪丢失处留黑。"""
import numpy as np, cv2, sys, os

W,H = 1800,1012
LAST_GAIN = 1.0
# ramp floor is a visible ember, not black: slow dwell must still register
STOPS = np.array([[0x8a,0x24,0x06],[0xd8,0x33,0x08],[0xff,0x4d,0x1c],
                  [0xff,0x9c,0x66],[0xff,0xd9,0xc9]],np.float32)/255.0
def ramp(v):
    v=np.clip(v,0,1)*(len(STOPS)-1)
    i=np.floor(v).astype(int).clip(0,len(STOPS)-2); t=(v-i)[...,None]
    return (STOPS[i]*(1-t)+STOPS[i+1]*t)[...,::-1]

def accum(buf, mask, xy, ok, vn, col, alpha, chunk=8, thick=1):
    """按小时间块画进复用掩膜的 ROI，再加到 float 缓冲 -> 真加性累积，且快。"""
    n=len(xy)
    for s in range(1,n,chunk):
        e=min(s+chunk,n)
        segs=[(xy[i-1],xy[i],i) for i in range(s,e)
              if ok[i] and ok[i-1] and not ((i//2)%2==0 and vn[i]>0.42)]
        if not segs: continue
        P=np.array([p for sg in segs for p in sg[:2]])
        x0=max(int(P[:,0].min())-2,0); x1=min(int(P[:,0].max())+3,W)
        y0=max(int(P[:,1].min())-2,0); y1=min(int(P[:,1].max())+3,H)
        if x1<=x0 or y1<=y0: continue
        sub=mask[y0:y1, x0:x1]
        c=col[segs[len(segs)//2][2]]
        for p0,p1,_ in segs:
            cv2.line(sub,(int(round(p0[0]))-x0,int(round(p0[1]))-y0),
                          (int(round(p1[0]))-x0,int(round(p1[1]))-y0),255,thick,cv2.LINE_AA)
        buf[y0:y1, x0:x1] += (sub[:,:,None].astype(np.float32)/255.0)*alpha*c
        sub[:] = 0

def plate(npz, out, pts=((8,1.0),(0,0.5),(4,0.65)), alpha=0.9, furniture=True):
    d=np.load(npz, allow_pickle=True)
    task=str(d["task"]); cid=str(d["clip_id"]); t=d["t"]
    buf=np.zeros((H,W,3),np.float32); mask=np.zeros((H,W),np.uint8)
    seen_any=np.zeros(len(t),bool); njump=[0]
    for key in ("left","right"):
        A=d[key]; ok=~np.isnan(A[:,0,0]); seen_any|=ok
        if not ok.any(): continue
        for lidx,wgt in pts:
            xy=np.nan_to_num(np.stack([A[:,lidx,0]*W, A[:,lidx,1]*H],1))
            v=np.linalg.norm(np.diff(xy,axis=0,prepend=xy[:1]),axis=1)
            # 瞬移门限：单帧位移超过画面对角 12% 视为追踪跳变，不画且计数
            diag=np.hypot(W,H); jump=v>0.12*diag
            njump[0]+=int(np.sum(jump & ok))
            ok2=ok & ~jump
            vn=np.clip(v/(np.percentile(v[ok2],95)+1e-6),0,1) if ok2.any() else v*0
            accum(buf,mask,xy,ok2,vn,ramp(vn),alpha*wgt)
    # auto-exposure, as a photographer would choose exposure time per plate:
    # scale so the brightest 0.5% of accumulated density lands near full.
    lum = buf.max(axis=2)
    nz = lum[lum > 1e-6]
    gain = 1.0
    if nz.size:
        p995 = np.percentile(nz, 99.5)
        gain = float(np.clip(0.80/max(p995,1e-6), 0.25, 60.0))
    global LAST_GAIN; LAST_GAIN = gain
    buf = buf*gain
    img = buf + 0.5*cv2.GaussianBlur(buf,(0,0),3.0) + 0.85*cv2.GaussianBlur(buf,(0,0),15.0)
    img = 1.0-np.exp(-img*1.6)
    img = np.power(np.clip(img,0,1),0.9)
    o=(img*255).astype(np.uint8)
    o=np.clip(o.astype(np.float32)+np.random.default_rng(0).normal(0,2.4,(H,W,1)),0,255).astype(np.uint8)
    det=100*np.mean(seen_any)
    jpm=njump[0]/(t[-1]/60.0)/6.0
    if furniture:
        f=cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(o,task.upper().replace('-',' '),(44,H-84),f,0.95,(214,218,232),2,cv2.LINE_AA)
        cv2.putText(o,f"{cid}   |   {len(t)} SAMPLES @ 10 HZ   |   {t[-1]:.0f} S   |   HAND VISIBLE {det:.1f}%   |   TRACK JUMPS {jpm:.1f}/MIN",
                    (44,H-50),f,0.48,(132,134,140),1,cv2.LINE_AA)
        cv2.putText(o,"PLATE / CHRONOCYCLEGRAPH 2026    DASH SPACING = VELOCITY    GAPS = TRACKER BLIND",
                    (44,58),f,0.44,(132,134,140),1,cv2.LINE_AA)
        for k in range(0,W-88,100):
            cv2.line(o,(44+k,H-24),(44+k,H-16 if k%500 else H-11),(86,88,94),1)
        bar_y=H-8
        for i in range(len(seen_any)):
            x=44+int(i*(W-88)/len(seen_any))
            c=(180,190,210) if seen_any[i] else (28,30,34)
            cv2.line(o,(x,bar_y),(x,bar_y+5),c,1)
    cv2.imwrite(out,o,[cv2.IMWRITE_PNG_COMPRESSION,6])
    return det

if __name__=="__main__":
    for cid in sys.argv[1:]:
        det=plate(f"derived/landmarks/{cid}.npz", f"derived/plates/{cid}.png")
        print(f"plates/{cid}.png  手可见 {det:.1f}%")
