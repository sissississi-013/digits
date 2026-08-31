"""SPIKE v3: does gyro-stabilised, hand-decomposed featurisation recover work cycles?
Compares 5 candidate features on clips whose camera has full calibration."""
import json, os, cv2, numpy as np, time
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
D="/Users/sissi/wc-forge/data"; FS=10.0
MODEL="/Users/sissi/wc-forge/bench/hand_landmarker.task"
clips={c["clip_id"]:c for c in (json.loads(l) for l in open(f"{D}/meta/clips.jsonl"))}
cal={r["camera_id"]:r for r in (json.loads(l) for l in open(f"{D}/meta/calibration.jsonl"))}

def head_angles(c, ts):
    """Integrate calibrated gyro -> cumulative yaw/pitch (rad) sampled at ts."""
    d=json.load(open(f"{D}/{c['imu_path']}"))
    t=np.asarray(d["t"]); g=np.asarray(d["gyro"])
    k=cal[c["camera_id"]]["gyro"]
    g=(np.asarray(k["M"]) @ (g-np.deg2rad(np.asarray(k["bias_dps"]))).T).T
    dt=np.gradient(t)
    ang=np.cumsum(g*dt[:,None],axis=0)          # small-angle cumulative rotation
    return np.stack([np.interp(ts,t,ang[:,i]) for i in range(3)],axis=1)

def extract(c):
    p=f"{D}/{c['relative_path']}"
    cap=cv2.VideoCapture(p); src=cap.get(cv2.CAP_PROP_FPS) or 29.97
    step=max(1,int(round(src/FS)))
    lm=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL), num_hands=2,
        running_mode=vision.RunningMode.VIDEO, min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25, min_tracking_confidence=0.25))
    ts=[]; L=[]; R=[]; i=0; kept=0
    while True:
        if not cap.grab(): break
        if i%step: i+=1; continue
        ok,fr=cap.retrieve()
        if not ok: break
        rgb=cv2.cvtColor(cv2.resize(fr,(640,360)),cv2.COLOR_BGR2RGB)
        r=lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),
                              int(round(kept*1000/FS)))
        hands={"Left":None,"Right":None}
        for h,hd in zip(r.hand_landmarks, r.handedness):
            hands[hd[0].category_name]=np.array([[q.x,q.y] for q in h])   # 21x2
        L.append(hands["Left"] if hands["Left"] is not None else np.full((21,2),np.nan))
        R.append(hands["Right"] if hands["Right"] is not None else np.full((21,2),np.nan))
        ts.append(i/src); kept+=1; i+=1
    cap.release(); lm.close()
    return np.array(ts), np.array(L), np.array(R)

def fill(x):
    s=x.shape; f=x.reshape(len(x),-1).copy()
    for c in range(f.shape[1]):
        v=f[:,c]; m=np.isnan(v); idx=np.arange(len(v))
        if m.all(): v[:]=0
        elif m.any(): v[m]=np.interp(idx[m],idx[~m],v[~m])
        f[:,c]=v
    return f.reshape(s)

def smooth(x,sec=0.4):
    w=max(1,int(sec*FS)); k=np.ones(w)/w
    f=x.reshape(len(x),-1)
    return np.stack([np.convolve(f[:,i],k,mode="same") for i in range(f.shape[1])],1)

def acorr_r(x,lo=1.5,hi=45):
    x=x-x.mean(0)
    ac=sum(np.correlate(x[:,c],x[:,c],"full")[len(x)-1:] for c in range(x.shape[1]))
    if ac[0]<=0: return None
    ac/=ac[0]; lg=np.arange(len(ac))/FS
    m=(lg>=lo)&(lg<=hi); seg,l2=ac[m],lg[m]
    ii=np.where((seg[1:-1]>seg[:-2])&(seg[1:-1]>seg[2:]))[0]+1
    if not len(ii): return None
    j=ii[np.argmax(seg[ii])]
    return float(l2[j]), float(seg[j])

# 2 clips each from 4 tasks, requiring full calibration
tasks=["zip-tape-bartacking","oil-seal-pressing","register-ring-binding","garment-folding-general"]
sel=[]
for tk in tasks:
    n=0
    for c in clips.values():
        if (c["canonical_task_id"]==tk and c["calibration_status"]=="intrinsics_and_gyro"
            and os.path.exists(f"{D}/{c['relative_path']}") and n<2):
            sel.append(c); n+=1
print(f"clips with full calib available locally: {len(sel)}")
hdr=f"{'task':24s} {'clip':20s} | " + " | ".join(f"{k:>16s}" for k in
     ["raw_pos","STAB_pos","hand_SHAPE","speed","aperture"])
print(hdr); print("-"*len(hdr))
for c in sel:
    ts,L,R=extract(c)
    ha=head_angles(c,ts)
    Lf,Rf=fill(L),fill(R)
    fx=cal[c["camera_id"]]["intrinsics"]["fx"]; fy=cal[c["camera_id"]]["intrinsics"]["fy"]
    res={}
    # 1 raw wrist positions (both hands)
    res["raw_pos"]=smooth(np.concatenate([Lf[:,0],Rf[:,0]],1))
    # 2 gyro-STABILISED: image px -> angle, minus integrated head rotation
    ang=lambda W: np.stack([ (W[:,0]-0.5)*640/fx - ha[:,1],
                             (W[:,1]-0.5)*360/fy - ha[:,0] ],1)
    res["STAB_pos"]=smooth(np.concatenate([ang(Lf[:,0]),ang(Rf[:,0])],1))
    # 3 hand SHAPE: landmarks minus wrist, scale-normalised (translation invariant)
    def shape(H):
        c0=H-H[:,0:1]
        s=np.linalg.norm(c0,axis=2).max(1,keepdims=True)[:,:,None]+1e-6
        return (c0/s).reshape(len(H),-1)
    res["hand_SHAPE"]=smooth(np.concatenate([shape(Lf),shape(Rf)],1))
    # 4 speed magnitude of both wrists
    sp=lambda W: np.linalg.norm(np.gradient(W,axis=0),axis=1)[:,None]
    res["speed"]=smooth(np.concatenate([sp(Lf[:,0]),sp(Rf[:,0])],1))
    # 5 grip aperture thumb(4)-index(8)
    ap=lambda H: np.linalg.norm(H[:,4]-H[:,8],axis=1)[:,None]
    res["aperture"]=smooth(np.concatenate([ap(Lf),ap(Rf)],1))
    out=[]
    for k in ["raw_pos","STAB_pos","hand_SHAPE","speed","aperture"]:
        r=acorr_r(res[k])
        out.append(f"{r[0]:6.2f}s r={r[1]:5.2f}" if r else f"{'--':>16s}")
    print(f"{c['canonical_task_id']:24s} {c['clip_id']:20s} | " + " | ".join(out))
