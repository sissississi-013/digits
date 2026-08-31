"""Cache per-clip hand landmarks + head attitude once. Parallel over clips.
Writes derived/landmarks/<clip_id>.npz  (idempotent: skips existing)."""
import json, os, sys, cv2, numpy as np, time
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision

D="/Users/sissi/wc-forge/data"; OUT="/Users/sissi/wc-forge/derived/landmarks"
MODEL="/Users/sissi/wc-forge/bench/hand_landmarker.task"
FS=10.0

def run(c):
    dst=f"{OUT}/{c['clip_id']}.npz"
    if os.path.exists(dst): return "skip"
    p=f"{D}/{c['relative_path']}"
    if not os.path.exists(p): return "novid"
    cap=cv2.VideoCapture(p); src=cap.get(cv2.CAP_PROP_FPS) or 29.97
    step=max(1,int(round(src/FS)))
    lm=vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL), num_hands=2,
        running_mode=vision.RunningMode.VIDEO, min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25, min_tracking_confidence=0.25))
    ts=[]; L=[]; R=[]; sc=[]; i=0; kept=0
    while True:
        if not cap.grab(): break
        if i%step: i+=1; continue
        ok,fr=cap.retrieve()
        if not ok: break
        rgb=cv2.cvtColor(cv2.resize(fr,(640,360)),cv2.COLOR_BGR2RGB)
        r=lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),
                              int(round(kept*1000/FS)))
        h={"Left":None,"Right":None}; s={"Left":0.0,"Right":0.0}
        for hl,hd in zip(r.hand_landmarks,r.handedness):
            nm=hd[0].category_name
            h[nm]=np.array([[q.x,q.y,q.z] for q in hl],dtype=np.float32)
            s[nm]=float(hd[0].score)
        L.append(h["Left"]  if h["Left"]  is not None else np.full((21,3),np.nan,np.float32))
        R.append(h["Right"] if h["Right"] is not None else np.full((21,3),np.nan,np.float32))
        sc.append([s["Left"],s["Right"]]); ts.append(i/src); kept+=1; i+=1
    cap.release(); lm.close()
    np.savez_compressed(dst, t=np.array(ts,np.float32), left=np.array(L),
                        right=np.array(R), score=np.array(sc,np.float32),
                        clip_id=c["clip_id"], task=c["canonical_task_id"],
                        camera_id=c["camera_id"], calib=c["calibration_status"] or "none")
    return "ok"

if __name__=="__main__":
    shard,nshard=int(sys.argv[1]),int(sys.argv[2])
    clips=[json.loads(l) for l in open(f"{D}/meta/clips.jsonl")]
    clips=[c for c in clips if os.path.exists(f"{D}/{c['relative_path']}")]
    clips.sort(key=lambda c:c["clip_id"])
    mine=[c for k,c in enumerate(clips) if k%nshard==shard]
    t0=time.time(); n={}
    for j,c in enumerate(mine,1):
        r=run(c); n[r]=n.get(r,0)+1
        print(f"[shard {shard}] {j}/{len(mine)} {r} {c['clip_id']} {n} {time.time()-t0:.0f}s",flush=True)
