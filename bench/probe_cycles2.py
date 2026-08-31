"""SPIKE v2: gravity-aligned head attitude (drift-free) as the cycle signal."""
import json, numpy as np
from collections import Counter
D="/Users/sissi/wc-forge/data"
clips={c["clip_id"]:c for c in (json.loads(l) for l in open(f"{D}/meta/clips.jsonl"))}
cal={r["camera_id"]:r for r in (json.loads(l) for l in open(f"{D}/meta/calibration.jsonl"))}

def lowpass(x, fs, fc):
    # simple zero-phase moving average cascade ~ butterworth-ish, no scipy dep needed
    w=max(1,int(fs/fc))
    k=np.ones(w)/w
    for _ in range(2):
        x=np.convolve(np.pad(x,(w,w),mode="edge"),k,mode="same")[w:-w]
    return x

def attitude(cid):
    c=clips[cid]; d=json.load(open(f"{D}/{c['imu_path']}"))
    t=np.asarray(d["t"]); a=np.asarray(d["accl"]); g=np.asarray(d["gyro"])
    fs=1.0/np.median(np.diff(t))
    if c["camera_id"] in cal:
        k=cal[c["camera_id"]]["gyro"]; M=np.asarray(k["M"])
        bias=np.deg2rad(np.asarray(k["bias_dps"]))
        g=(M@(g-bias).T).T
        a=(M@a.T).T          # same axis map brings accel into camera frame too
    # gravity direction = heavily low-passed accel (0.4 Hz) -> tilt, drift-free
    gv=np.stack([lowpass(a[:,i],fs,0.4) for i in range(3)],axis=1)
    n=np.linalg.norm(gv,axis=1,keepdims=True); n[n<1e-6]=1e-6
    gvn=gv/n
    # in camera frame: z ~ optical axis (forward), y ~ down-ish. pitch = angle of
    # optical axis below horizon; roll = head tilt about optical axis.
    pitch=np.degrees(np.arcsin(np.clip(gvn[:,2],-1,1)))
    roll =np.degrees(np.arctan2(gvn[:,0],gvn[:,1]))
    yawrate=np.degrees(g[:,1])          # rotation about the down axis
    return t,fs,pitch,roll,yawrate,np.linalg.norm(g,axis=1)

def acorr_period(x,fs,lo,hi):
    x=x-x.mean()
    if x.std()<1e-9: return None
    ac=np.correlate(x,x,mode="full")[len(x)-1:]; ac/=ac[0]
    lags=np.arange(len(ac))/fs
    m=(lags>=lo)&(lags<=hi)
    seg=ac[m]; lg=lags[m]
    # need a real local maximum, not a boundary hit
    interior=np.where((seg[1:-1]>seg[:-2])&(seg[1:-1]>seg[2:]))[0]+1
    if len(interior)==0: return None
    j=interior[np.argmax(seg[interior])]
    return float(lg[j]), float(seg[j])

want=["buttonhole-stitching","zip-tape-bartacking","garment-folding-general","oil-seal-pressing",
      "garment-button-attachment","garment-carton-packing","garment-pair-folding",
      "garment-label-attachment","axle-shaft-cutting","metal-grinding","cnc-machine-operation",
      "plaster-ceiling-tile","garment-iron-press","water-filtration-bottle-filling"]
print(f"{'task':34s} {'clip':22s} | {'pitch:per':>9s} {'r':>5s} | {'roll:per':>8s} {'r':>5s} | {'pitch_rng':>9s} {'pitch_sd':>8s}")
print("-"*118)
for task in want:
    got=0
    for cid,c in clips.items():
        if c["canonical_task_id"]!=task or got>=2: continue
        t,fs,pitch,roll,yr,gm=attitude(cid)
        # smooth to ~1.5 Hz so we chase posture, not jitter; search 1.5-40 s cycles
        ps=lowpass(pitch,fs,1.5); rs=lowpass(roll,fs,1.5)
        pp=acorr_period(ps,fs,1.5,40); rr=acorr_period(rs,fs,1.5,40)
        f=lambda v:(f"{v[0]:9.2f} {v[1]:5.2f}" if v else f"{'--':>9s} {'--':>5s}")
        print(f"{task:34s} {cid:22s} | {f(pp)} | {f(rr)} | {np.ptp(ps):9.1f} {ps.std():8.2f}")
        got+=1
