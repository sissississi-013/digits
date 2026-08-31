"""SPIKE: are work cycles automatically detectable from hand trajectories?
Tries (a) autocorrelation of the wrist path, (b) self-similarity + Foote novelty."""
import json, cv2, numpy as np, time, sys
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

D="/Users/sissi/wc-forge/data"
FPS_SAMPLE=10.0
MODEL="/Users/sissi/wc-forge/bench/hand_landmarker.task"

def extract(path, sample_fps=FPS_SAMPLE, max_s=None):
    cap=cv2.VideoCapture(path)
    src=cap.get(cv2.CAP_PROP_FPS) or 29.97
    step=max(1,int(round(src/sample_fps)))
    opts=vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL), num_hands=2,
        running_mode=vision.RunningMode.VIDEO, min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25, min_tracking_confidence=0.25)
    lm=vision.HandLandmarker.create_from_options(opts)
    ts=[]; feats=[]; i=0; kept=0
    while True:
        ok=cap.grab()
        if not ok: break
        if i%step:
            i+=1; continue
        ok,fr=cap.retrieve()
        if not ok: break
        t=i/src
        if max_s and t>max_s: break
        rgb=cv2.cvtColor(cv2.resize(fr,(640,360)),cv2.COLOR_BGR2RGB)
        r=lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),
                              int(round(kept*1000/sample_fps)))
        # feature: mean of both wrists+index tips in normalized image coords
        pts=[]
        for h in r.hand_landmarks:
            pts.append([h[0].x,h[0].y]); pts.append([h[8].x,h[8].y])
        feats.append(np.mean(pts,axis=0) if pts else [np.nan,np.nan])
        ts.append(t); kept+=1; i+=1
    cap.release(); lm.close()
    return np.array(ts), np.array(feats,dtype=float)

def fill(x):
    x=x.copy()
    for c in range(x.shape[1]):
        v=x[:,c]; m=np.isnan(v); idx=np.arange(len(v))
        if m.all(): v[:]=0
        elif m.any(): v[m]=np.interp(idx[m],idx[~m],v[~m])
        x[:,c]=v
    return x

def acorr(x,fs,lo,hi):
    x=x-x.mean(0)
    ac=sum(np.correlate(x[:,c],x[:,c],mode="full")[len(x)-1:] for c in range(x.shape[1]))
    ac/=ac[0]; lags=np.arange(len(ac))/fs
    m=(lags>=lo)&(lags<=hi); seg=ac[m]; lg=lags[m]
    ii=np.where((seg[1:-1]>seg[:-2])&(seg[1:-1]>seg[2:]))[0]+1
    if not len(ii): return None
    j=ii[np.argmax(seg[ii])]
    return float(lg[j]), float(seg[j])

def foote(x,fs,lo,hi):
    """Self-similarity matrix + checkerboard novelty -> boundaries -> median interval."""
    z=(x-x.mean(0))/(x.std(0)+1e-9)
    S=-np.linalg.norm(z[:,None,:]-z[None,:,:],axis=2)     # similarity
    L=int(2.0*fs)                                          # 2 s half-kernel
    K=np.outer(np.r_[-np.ones(L),np.ones(L)],np.r_[-np.ones(L),np.ones(L)])
    n=len(z); nov=np.zeros(n)
    for i in range(L,n-L):
        nov[i]=(S[i-L:i+L,i-L:i+L]*K).sum()
    nov=(nov-nov.min())/(np.ptp(nov)+1e-9)
    thr=np.percentile(nov,88)
    peaks=[]; mind=int(lo*fs)
    order=np.argsort(-nov)
    for i in order:
        if nov[i]<thr: break
        if all(abs(i-p)>=mind for p in peaks): peaks.append(i)
    peaks=np.sort(peaks)
    if len(peaks)<4: return None
    d=np.diff(peaks)/fs
    d=d[(d>=lo)&(d<=hi)]
    if len(d)<3: return None
    return float(np.median(d)), float(np.std(d)/max(np.median(d),1e-9)), len(peaks)

targets=[("zip-tape-bartacking",None),("oil-seal-pressing",None),
         ("register-ring-binding",None),("garment-folding-general",None)]
clips=[json.loads(l) for l in open(f"{D}/meta/clips.jsonl")]
print(f"{'task':26s} {'clip':22s} {'det%':>5s} | {'ac_per':>7s} {'ac_r':>5s} | {'foote_per':>9s} {'cv':>5s} {'npk':>4s} | {'sec':>5s}")
print("-"*108)
for task,_ in targets:
    done=0
    for c in clips:
        if c["canonical_task_id"]!=task or done>=2: continue
        import os
        p=f"{D}/{c['relative_path']}"
        if not os.path.exists(p): continue
        t0=time.perf_counter()
        ts,f=extract(p)
        det=100*np.mean(~np.isnan(f[:,0]))
        ff=fill(f)
        # light smoothing (0.5 s) so we chase gesture, not tremor
        w=int(0.5*FPS_SAMPLE); k=np.ones(w)/w
        sm=np.stack([np.convolve(ff[:,i],k,mode="same") for i in range(2)],axis=1)
        a=acorr(sm,FPS_SAMPLE,2.0,45.0)
        fo=foote(sm,FPS_SAMPLE,2.0,45.0)
        fa=(f"{a[0]:7.2f} {a[1]:5.2f}" if a else f"{'--':>7s} {'--':>5s}")
        ffo=(f"{fo[0]:9.2f} {fo[1]:5.2f} {fo[2]:4d}" if fo else f"{'--':>9s} {'--':>5s} {'--':>4s}")
        print(f"{task:26s} {c['clip_id']:22s} {det:5.1f} | {fa} | {ffo} | {time.perf_counter()-t0:5.0f}")
        done+=1
