"""Calibrated IMU access: gyro in camera frame, gravity-aligned attitude, band energy."""
import json, functools, numpy as np
from scipy import signal as sg
from . import DATA

@functools.lru_cache(maxsize=1)
def _tables():
    clips={c["clip_id"]:c for c in (json.loads(l) for l in open(f"{DATA}/meta/clips.jsonl"))}
    cal={r["camera_id"]:r for r in (json.loads(l) for l in open(f"{DATA}/meta/calibration.jsonl"))}
    return clips, cal

def clip_meta(clip_id):
    return _tables()[0][clip_id]

def calib(clip_id):
    """Calibration record for this clip's camera, or None."""
    clips, cal = _tables()
    return cal.get(clips[clip_id]["camera_id"])

@functools.lru_cache(maxsize=8)
def _nominal_focal():
    """Median fx, fy across the calibrated fleet — fallback for uncalibrated cameras."""
    _, cal = _tables()
    fx=np.median([r["intrinsics"]["fx"] for r in cal.values()])
    fy=np.median([r["intrinsics"]["fy"] for r in cal.values()])
    return float(fx), float(fy)

def focal(clip_id, img_w=1920, img_h=1080):
    """(fx, fy, is_calibrated) scaled to the requested image size."""
    k=calib(clip_id)
    if k is None:
        fx,fy=_nominal_focal(); ok=False
        sw,sh=1920,1080
    else:
        i=k["intrinsics"]; fx,fy=i["fx"],i["fy"]; sw,sh=i["image_size"]; ok=True
    return fx*img_w/sw, fy*img_h/sh, ok

def load(clip_id, apply_calib=True):
    """Returns dict with t, gyro (rad/s), accl (m/s^2), fs, calibrated flag.

    When calibrated, gyro has bias removed and both gyro and accl are mapped into
    the camera frame by the shipped axis matrix M. Note the data card's warning:
    apply to *raw* stored samples minus bias; never apply a GPMF ORIN remap first.
    """
    c=clip_meta(clip_id)
    d=json.load(open(f"{DATA}/{c['imu_path']}"))
    t=np.asarray(d["t"],np.float64)
    g=np.asarray(d["gyro"],np.float64)
    a=np.asarray(d["accl"],np.float64)
    k=calib(clip_id); used=False
    if apply_calib and k is not None:
        M=np.asarray(k["gyro"]["M"])
        bias=np.deg2rad(np.asarray(k["gyro"]["bias_dps"]))   # bias in dps, gyro in rad/s
        g=(M @ (g-bias).T).T
        a=(M @ a.T).T
        used=True
    fs=1.0/np.median(np.diff(t)) if len(t)>1 else float(c["imu_rate_hz"])
    return dict(t=t, gyro=g, accl=a, fs=fs, calibrated=used,
                time_offset_ms=(k["gyro"]["time_offset_ms"] if k else 0.0))

def _lp(x, fs, fc, passes=2):
    w=max(1,int(fs/fc)); k=np.ones(w)/w
    for _ in range(passes):
        x=np.convolve(np.pad(x,(w,w),mode="edge"),k,mode="same")[w:-w]
    return x

def attitude(clip_id):
    """Gravity-aligned head pitch/roll in degrees — drift-free (accelerometer only)."""
    d=load(clip_id); a=d["accl"]; fs=d["fs"]
    gv=np.stack([_lp(a[:,i],fs,0.4) for i in range(3)],axis=1)
    n=np.linalg.norm(gv,axis=1,keepdims=True); n[n<1e-6]=1e-6
    u=gv/n
    pitch=np.degrees(np.arcsin(np.clip(u[:,2],-1,1)))
    roll =np.degrees(np.arctan2(u[:,0],u[:,1]))
    return d["t"], pitch, roll

def head_rotation_rate(clip_id, at_t):
    """|angular velocity| (rad/s) of the head, resampled onto `at_t`."""
    d=load(clip_id)
    mag=np.linalg.norm(d["gyro"],axis=1)
    # anti-alias before decimating 200 Hz -> 10 Hz
    mag=_lp(mag, d["fs"], 4.0)
    off=d["time_offset_ms"]/1000.0
    return np.interp(at_t, d["t"]-off, mag)

def band_energy(clip_id, bands=((0.2,1.5),(1.5,5),(5,15),(15,40),(40,95))):
    """Fraction (%) of gyro-magnitude power in each band, over 0.2-95 Hz."""
    d=load(clip_id)
    if len(d["t"])<4096: return None
    f,P=sg.welch(np.linalg.norm(d["gyro"],axis=1), fs=d["fs"], nperseg=4096)
    sel=lambda lo,hi: np.trapz(P[(f>=lo)&(f<hi)], f[(f>=lo)&(f<hi)])
    tot=sel(0.2,95)
    if tot<=0: return None
    return [100*sel(lo,hi)/tot for lo,hi in bands]
