"""VALIDATION SPIKE: does calibrated head gyro reveal repetitive work cycles?"""
import json, numpy as np, os
D="/Users/sissi/wc-forge/data"
clips={c["clip_id"]:c for c in (json.loads(l) for l in open(f"{D}/meta/clips.jsonl"))}
cal={r["camera_id"]:r for r in (json.loads(l) for l in open(f"{D}/meta/calibration.jsonl"))}
print(f"clips={len(clips)} calibrated_cameras={len(cal)}")
n_cal=sum(1 for c in clips.values() if c["camera_id"] in cal)
print(f"clips whose camera HAS calibration: {n_cal}/{len(clips)}  ({100*n_cal/len(clips):.0f}%)")
from collections import Counter
print("calibration_status:", Counter(c["calibration_status"] for c in clips.values()))

def load(cid, apply_cal=True):
    c=clips[cid]; d=json.load(open(f"{D}/{c['imu_path']}"))
    t=np.asarray(d["t"],dtype=np.float64)
    g=np.asarray(d["gyro"],dtype=np.float64)   # rad/s, camera-native unreoriented
    a=np.asarray(d["accl"],dtype=np.float64)
    used=False
    if apply_cal and c["camera_id"] in cal:
        k=cal[c["camera_id"]]["gyro"]
        bias=np.deg2rad(np.asarray(k["bias_dps"]))   # bias given in dps, gyro in rad/s
        M=np.asarray(k["M"])
        g=(M @ (g-bias).T).T                          # -> camera frame
        used=True
    return t,g,a,used

def dominant_period(t,g,lo=0.4,hi=25.0):
    """Autocorrelation of gyro-magnitude envelope -> dominant cycle period."""
    fs=1.0/np.median(np.diff(t))
    mag=np.linalg.norm(g,axis=1)
    # smooth to an envelope (~0.15 s box) and remove DC
    w=max(1,int(0.15*fs)); env=np.convolve(mag,np.ones(w)/w,mode="same")
    x=env-env.mean()
    ac=np.correlate(x,x,mode="full")[len(x)-1:]
    ac/=ac[0]
    lags=np.arange(len(ac))/fs
    m=(lags>=lo)&(lags<=hi)
    if not m.any(): return None
    i=np.argmax(ac[m]); per=lags[m][i]; strength=ac[m][i]
    return per,strength,fs,float(np.mean(mag)),float(np.percentile(mag,95))

# pick tasks expected repetitive vs not
want=["buttonhole-stitching","zip-tape-bartacking","garment-folding-general",
      "oil-seal-pressing","garment-button-attachment","binding-pre-fold-stitching",
      "cnc-machine-operation","metal-grinding","garment-quality-checking",
      "axle-shaft-cutting","garment-carton-packing","plaster-ceiling-tile"]
print(f"\n{'task':32s} {'clip':22s} {'per_s':>6s} {'acorr':>6s} {'fs':>6s} {'mean|w|':>8s} {'p95':>6s} cal")
print("-"*100)
rows=[]
for task in want:
    got=0
    for cid,c in clips.items():
        if c["canonical_task_id"]!=task or got>=2: continue
        t,g,a,used=load(cid)
        r=dominant_period(t,g)
        if r is None: continue
        per,st,fs,mn,p95=r
        rows.append((task,per,st))
        print(f"{task:32s} {cid:22s} {per:6.2f} {st:6.3f} {fs:6.1f} {mn:8.3f} {p95:6.2f} {'Y' if used else 'n'}")
        got+=1
