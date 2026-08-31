"""A1 决定性检验：5-15Hz 机器耦合指标，跑全部 424 clip。"""
import json, numpy as np
from scipy import signal as sg
from collections import defaultdict
D="/Users/sissi/wc-forge/data"
clips=[json.loads(l) for l in open(f"{D}/meta/clips.jsonl")]
cal={r["camera_id"]:r for r in (json.loads(l) for l in open(f"{D}/meta/calibration.jsonl"))}

def coupling(c):
    d=json.load(open(f"{D}/{c['imu_path']}"))
    t=np.asarray(d["t"],float); g=np.asarray(d["gyro"],float)
    if len(t)<4096: return None
    if c["camera_id"] in cal:
        k=cal[c["camera_id"]]["gyro"]
        g=(np.asarray(k["M"])@(g-np.deg2rad(np.asarray(k["bias_dps"]))).T).T
    fs=1.0/np.median(np.diff(t))
    f,P=sg.welch(np.linalg.norm(g,axis=1),fs=fs,nperseg=4096)
    sel=lambda lo,hi:np.trapz(P[(f>=lo)&(f<hi)],f[(f>=lo)&(f<hi)])
    tot=sel(0.2,95)
    if tot<=0: return None
    return 100*sel(5,15)/tot

per=defaultdict(list)
skipped=0
for c in clips:
    v=coupling(c)
    if v is None: skipped+=1; continue
    per[c["canonical_task_id"]].append(v)
rows=sorted(((np.mean(v),np.std(v),len(v),k) for k,v in per.items()), reverse=True)
print(f"处理 {sum(len(v) for v in per.values())}/424 clip (跳过 {skipped})\n")
print(f"{'#':>3s} {'工种':36s} {'5-15Hz耦合%':>11s} {'sd':>6s} {'n':>3s}")
print("-"*66)
for i,(m,s,n,k) in enumerate(rows,1):
    print(f"{i:3d} {k:36s} {m:11.2f} {s:6.2f} {n:3d}")
vals=np.array([m for m,_,_,_ in rows])
print(f"\n跨工种范围: {vals.min():.2f}% .. {vals.max():.2f}%  ({vals.max()/vals.min():.1f}x)")
# 组内一致性 vs 组间差异 = 这个指标可不可靠
allv=np.concatenate([np.array(v) for v in per.values()])
within=np.mean([np.std(v) for v in per.values() if len(v)>1])
between=np.std([np.mean(v) for v in per.values()])
print(f"组间标准差 {between:.2f} / 组内标准差 {within:.2f} = {between/within:.2f}  (>1 表示工种差异大于同工种内部波动)")
