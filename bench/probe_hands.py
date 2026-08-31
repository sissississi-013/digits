"""SPIKE: hand-detection yield on real World Context egocentric fisheye footage."""
import json, cv2, numpy as np, time, sys
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
D="/Users/sissi/wc-forge/data"
prev=[json.loads(l) for l in open(f"{D}/meta/ui_previews.jsonl")]
by_task={}
for p in prev: by_task.setdefault(p["canonical_task_id"],[]).append(p)

opts=vision.HandLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path="/Users/sissi/wc-forge/bench/hand_landmarker.task"),
    num_hands=2, running_mode=vision.RunningMode.VIDEO,
    min_hand_detection_confidence=0.25, min_hand_presence_confidence=0.25,
    min_tracking_confidence=0.25)

tasks=["buttonhole-stitching","garment-button-attachment","garment-folding-general",
       "oil-seal-pressing","zip-tape-bartacking","metal-grinding","garment-label-attachment",
       "garment-carton-packing","cnc-machine-operation","garment-iron-press",
       "fabric-cutting-scissor","register-ring-binding"]
print(f"{'task':32s} {'frames':>6s} {'any':>6s} {'2hand':>6s} {'yield%':>7s} {'fps':>6s}")
print("-"*72)
tot=[0,0,0]
for tk in tasks:
    if tk not in by_task: print(f"{tk} MISSING"); continue
    p=by_task[tk][0]
    cap=cv2.VideoCapture(f"{D}/{p['relative_path']}")
    lm=vision.HandLandmarker.create_from_options(opts)
    n=nany=n2=0; t0=time.perf_counter()
    while True:
        ok,fr=cap.read()
        if not ok: break
        rgb=cv2.cvtColor(fr,cv2.COLOR_BGR2RGB)
        img=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
        r=lm.detect_for_video(img,int(round(n*1000/30)))
        k=len(r.hand_landmarks)
        n+=1; nany+= (k>=1); n2+= (k>=2)
    dt=time.perf_counter()-t0
    cap.release(); lm.close()
    print(f"{tk:32s} {n:6d} {nany:6d} {n2:6d} {100*nany/max(n,1):7.1f} {n/max(dt,1e-9):6.1f}")
    tot[0]+=n; tot[1]+=nany; tot[2]+=n2
print("-"*72)
print(f"{'TOTAL':32s} {tot[0]:6d} {tot[1]:6d} {tot[2]:6d} {100*tot[1]/max(tot[0],1):7.1f}")
