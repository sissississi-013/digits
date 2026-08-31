"""Verify the cached landmarks land on the hands in the frame they claim to.

Renders one real frame with its own landmark row drawn on top, straight from the npz,
with no video element and no playback in the loop.
"""
import numpy as np, cv2, sys, json
D="/Users/sissi/wc-forge/data"
BONES=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
       [9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]]
cid=sys.argv[1]; t_want=float(sys.argv[2]) if len(sys.argv)>2 else 56.0
clips={c["clip_id"]:c for c in (json.loads(l) for l in open(f"{D}/meta/clips.jsonl"))}
d=np.load(f"derived/landmarks/{cid}.npz", allow_pickle=True)
t=d["t"]; i=int(np.argmin(np.abs(t-t_want)))
print(f"clip {cid}  requested t={t_want}s  nearest sample #{i} at t={t[i]:.3f}s")

cap=cv2.VideoCapture(f"{D}/{clips[cid]['relative_path']}")
cap.set(cv2.CAP_PROP_POS_MSEC, float(t[i])*1000.0)
ok,fr=cap.read(); cap.release()
assert ok, "failed to read frame"
fr=cv2.resize(fr,(1280,720))
H,W=fr.shape[:2]
print(f"frame read, drawn at {W}x{H}")

for hand,col in (("left",(90,200,255)),("right",(120,255,160))):
    A=d[hand][i]
    if np.isnan(A[0,0]): print(f"  {hand}: not detected on this frame"); continue
    px=[(int(round(A[l,0]*W)), int(round(A[l,1]*H))) for l in range(21)]
    print(f"  {hand}: wrist=({A[0,0]:.3f},{A[0,1]:.3f})  index_tip=({A[8,0]:.3f},{A[8,1]:.3f})")
    for a,b in BONES: cv2.line(fr,px[a],px[b],col,2,cv2.LINE_AA)
    for l in range(21):
        tip = l in (4,8,12,16,20)
        cv2.circle(fr,px[l],5 if tip else 3,(255,255,255) if tip else col,-1,cv2.LINE_AA)
cv2.putText(fr,f"{cid}  sample #{i}  t={t[i]:.2f}s",(16,28),
            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1,cv2.LINE_AA)
out=f"bench/frames/align_{cid}_{t[i]:.0f}s.png"
cv2.imwrite(out,fr); print("wrote",out)
