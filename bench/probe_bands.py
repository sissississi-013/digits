"""高频到底有没有机器信号？分频段能量对照。"""
import json, numpy as np
from scipy import signal as sg
D="/Users/sissi/wc-forge/data"
clips=[json.loads(l) for l in open(f"{D}/meta/clips.jsonl")]
cal={r["camera_id"]:r for r in (json.loads(l) for l in open(f"{D}/meta/calibration.jsonl"))}
BANDS=[(0.2,1.5),(1.5,5),(5,15),(15,40),(40,95)]

def bands(c):
    d=json.load(open(f"{D}/{c['imu_path']}"))
    t=np.asarray(d["t"],float); g=np.asarray(d["gyro"],float); a=np.asarray(d["accl"],float)
    fs=1.0/np.median(np.diff(t))
    out={}
    for nm,x in (("gyro",g),("accl",a)):
        f,P=sg.welch(np.linalg.norm(x,axis=1),fs=fs,nperseg=4096)
        tot=np.trapz(P[(f>=0.2)&(f<=95)],f[(f>=0.2)&(f<=95)])
        out[nm]=[100*np.trapz(P[(f>=lo)&(f<hi)],f[(f>=lo)&(f<hi)])/max(tot,1e-15) for lo,hi in BANDS]
    return fs,out

MACH=["lathe-machine-operation","cnc-machine-operation","milling-machine-operation",
      "axle-shaft-cutting","metal-grinding","plastic-moulding-machine-operation",
      "garment-stitching-overlock","buttonhole-stitching","zip-tape-bartacking","drilling"]
HAND=["garment-folding-general","garment-pair-folding","garment-carton-packing",
      "garment-inside-out","garment-hanger-place","fabric-layering","garment-quality-checking"]
hdr=f"{'工种':34s} {'fs':>6s} | " + " ".join(f"{lo}-{hi}Hz".rjust(9) for lo,hi in BANDS)
print("陀螺仪能量分布 (%)"); print(hdr); print("-"*len(hdr))
agg={"M":[],"H":[]}
for grp,lst in (("M",MACH),("H",HAND)):
    for tk in lst:
        for c in clips:
            if c["canonical_task_id"]!=tk: continue
            fs,o=bands(c)
            print(f"{('[机]' if grp=='M' else '[手]')+tk:34s} {fs:6.1f} | " +
                  " ".join(f"{v:9.2f}" for v in o["gyro"]))
            agg[grp].append(o["gyro"]); break
    print()
M=np.array(agg["M"]); H=np.array(agg["H"])
print(f"{'机台类 平均':34s} {'':6s} | " + " ".join(f"{v:9.2f}" for v in M.mean(0)))
print(f"{'纯手工 平均':34s} {'':6s} | " + " ".join(f"{v:9.2f}" for v in H.mean(0)))
print(f"{'差值 (机-手)':34s} {'':6s} | " + " ".join(f"{v:+9.2f}" for v in M.mean(0)-H.mean(0)))
print("\n最高频段 40-95Hz 的绝对量级检查（是否只是噪声底）:")
for grp,lst in (("M",MACH[:3]),("H",HAND[:3])):
    for tk in lst:
        for c in clips:
            if c["canonical_task_id"]!=tk: continue
            d=json.load(open(f"{D}/{c['imu_path']}"))
            g=np.asarray(d["gyro"],float); t=np.asarray(d["t"],float)
            fs=1.0/np.median(np.diff(t))
            f,P=sg.welch(np.linalg.norm(g,axis=1),fs=fs,nperseg=4096)
            hi=(f>=40)&(f<=95)
            print(f"  {tk:34s} P(40-95Hz) 中位={np.median(P[hi]):.3e}  P(1-3Hz) 中位={np.median(P[(f>=1)&(f<=3)]):.3e}  比值={np.median(P[(f>=1)&(f<=3)])/max(np.median(P[hi]),1e-20):.0f}x")
            break
