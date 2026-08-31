"""Export per-clip hand traces as compact uint16 binaries for the browser.

Layout, little-endian uint16: 42 tracks per frame —
  tracks  0..20 = LEFT hand  MediaPipe landmarks 0..20
  tracks 21..41 = RIGHT hand MediaPipe landmarks 0..20
Each track is (x, y). 0xFFFF in x means "not detected on this frame".
Quantisation: q = round((v + Q_OFF) / Q_SPAN * 65534), so v = q/65534*Q_SPAN - Q_OFF.

All 21 points per hand are shipped so the browser can draw the real hand skeleton —
five fingers, articulated — rather than a stand-in for a hand.
"""
import glob, json, os, numpy as np

Q_OFF, Q_SPAN = 0.25, 1.5
NA = 0xFFFF
HANDS = ("left","right")
NL = 21
NTRACK = len(HANDS)*NL

def quant(v):
    return np.clip(np.round((v+Q_OFF)/Q_SPAN*65534.0), 0, 65534).astype(np.uint16)

os.makedirs("app/traces", exist_ok=True)
os.makedirs("app/data", exist_ok=True)
index={}
for p in sorted(glob.glob("derived/landmarks/*.npz")):
    d=np.load(p, allow_pickle=True)
    cid=str(d["clip_id"]); n=len(d["t"])
    out=np.full((n,NTRACK,2), NA, np.uint16)
    for hi,hand in enumerate(HANDS):
        A=d[hand]
        for li in range(NL):
            ok=~np.isnan(A[:,li,0]) & ~np.isnan(A[:,li,1])
            t=hi*NL+li
            out[ok,t,0]=quant(A[ok,li,0]); out[ok,t,1]=quant(A[ok,li,1])
    out.tofile(f"app/traces/{cid}.bin")
    index[cid]=dict(frames=int(n), tracks=NTRACK, duration_s=float(d["t"][-1]))
json.dump(dict(q_off=Q_OFF, q_span=Q_SPAN, na=NA, n_landmarks=NL, hands=list(HANDS),
               # trails use the five fingertips + wrist of each hand; the skeleton at the
               # playhead uses all 21
               trail_landmarks=[0,4,8,12,16,20],
               bones=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],
                      [10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],
                      [18,19],[19,20],[0,17]],
               clips=index), open("app/data/traces.json","w"))
tot=sum(os.path.getsize(f"app/traces/{c}.bin") for c in index)
print(f"wrote {len(index)} traces, {tot/1e6:.1f} MB total, "
      f"{tot/max(len(index),1)/1e3:.0f} kB per clip, {NTRACK} tracks each")
