"""A2 原型：把工人头骨上传来的振动升频成可听声音。
数据集没有音轨 —— 这是从 200Hz 惯性数据里重建一个被删掉的模态。"""
import json, numpy as np, os
from scipy.io import wavfile
from scipy import signal as sg

D="/Users/sissi/wc-forge/data"; OUT="/Users/sissi/wc-forge/derived/audio"
clips=[json.loads(l) for l in open(f"{D}/meta/clips.jsonl")]
cal={r["camera_id"]:r for r in (json.loads(l) for l in open(f"{D}/meta/calibration.jsonl"))}

SPEED=32          # 时间压缩倍数 -> 音高同步上移；2.5Hz -> 80Hz
SR_OUT=44100
HP=1.5            # Hz, 低于此为人的姿态动作

def load(c):
    d=json.load(open(f"{D}/{c['imu_path']}"))
    t=np.asarray(d["t"],float); g=np.asarray(d["gyro"],float); a=np.asarray(d["accl"],float)
    if c["camera_id"] in cal:
        k=cal[c["camera_id"]]["gyro"]; M=np.asarray(k["M"])
        g=(M@(g-np.deg2rad(np.asarray(k["bias_dps"]))).T).T
        a=(M@a.T).T
    fs=1.0/np.median(np.diff(t))
    return t,g,a,fs

def machine_band(x,fs,hp=HP):
    b,a=sg.butter(4,hp/(fs/2),btype="high")
    return sg.filtfilt(b,a,x,axis=0)

def spectrum(x,fs):
    f,P=sg.welch(np.linalg.norm(x,axis=1),fs=fs,nperseg=2048)
    return f,P

def sonify(c,tag):
    t,g,a,fs=load(c)
    # 机器频段：用陀螺仪（旋转振动）+ 加速度（线振动）合成
    gm=machine_band(g,fs); am=machine_band(a,fs)
    x=np.linalg.norm(gm,axis=1)/ (np.std(np.linalg.norm(gm,axis=1))+1e-9) \
      + 0.6*np.linalg.norm(am,axis=1)/(np.std(np.linalg.norm(am,axis=1))+1e-9)
    x=x-x.mean()
    # 时间压缩 SPEED 倍 == 采样率视作 fs*SPEED，再重采样到 44.1k
    fs_eff=fs*SPEED
    n_out=int(len(x)*SR_OUT/fs_eff)
    y=sg.resample(x,n_out)
    y=y/ (np.max(np.abs(y))+1e-9) * 0.9
    # 轻微去直流 + 淡入淡出
    fade=int(0.01*SR_OUT)
    y[:fade]*=np.linspace(0,1,fade); y[-fade:]*=np.linspace(1,0,fade)
    p=f"{OUT}/{tag}__{c['clip_id']}.wav"
    wavfile.write(p,SR_OUT,(y*32767).astype(np.int16))
    f,P=spectrum(machine_band(g,fs),fs)
    band=(f>=HP)&(f<=95)
    peak=f[band][np.argmax(P[band])]
    # 机器能量占比：>1.5Hz 能量 / 总能量
    tot=np.trapz(P[(f>=0.2)&(f<=95)],f[(f>=0.2)&(f<=95)])
    mac=np.trapz(P[band],f[band])
    return p,len(y)/SR_OUT,peak,100*mac/max(tot,1e-12),np.max(P[band])

want=["lathe-machine-operation","cnc-machine-operation","milling-machine-operation",
      "axle-shaft-cutting","metal-grinding","garment-stitching-overlock",
      "buttonhole-stitching","zip-tape-bartacking",
      "garment-folding-general","garment-pair-folding","garment-carton-packing"]
print(f"{'工种':32s} {'峰值Hz':>7s} {'机器能量%':>9s} {'时长s':>6s}  标定")
print("-"*74)
rows=[]
for tk in want:
    for c in clips:
        if c["canonical_task_id"]!=tk: continue
        p,dur,peak,pct,pk=sonify(c,tk)
        print(f"{tk:32s} {peak:7.2f} {pct:9.1f} {dur:6.1f}  {'Y' if c['camera_id'] in cal else 'n'}")
        rows.append((tk,peak,pct)); break
print("\n=== 对照检验：机器类 vs 纯手工类 ===")
mach=[r for r in rows if any(k in r[0] for k in ["lathe","cnc","milling","axle","grinding","stitch","bartack"])]
hand=[r for r in rows if any(k in r[0] for k in ["folding","packing"])]
print(f"机器/机台类 平均机器能量占比: {np.mean([r[2] for r in mach]):.1f}%  (n={len(mach)})")
print(f"纯手工类   平均机器能量占比: {np.mean([r[2] for r in hand]):.1f}%  (n={len(hand)})")
