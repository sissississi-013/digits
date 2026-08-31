"""One full clip per remaining task, so the instrument covers all 50 trades."""
import json, os, sys
sys.path.insert(0,"/Users/sissi/wc-forge")
from pull import copy_one, log, DST
clips=[json.loads(l) for l in open(f"{DST}/meta/clips.jsonl")]
have={c["canonical_task_id"] for c in clips
      if os.path.exists(f"{DST}/{c['relative_path']}")}
best={}
for c in clips:
    tk=c["canonical_task_id"]
    if tk in have or c["quality_status"]!="pass": continue
    # prefer a clip whose camera is calibrated, then lowest index
    key=(0 if c["calibration_status"]=="intrinsics_and_gyro" else 1, c["task_clip_index"])
    if tk not in best or key<best[tk][0]: best[tk]=(key,c)
sel=[v[1] for v in best.values()]
log(f"=== breadth pull: {len(sel)} tasks, {sum(c['bytes'] for c in sel)/1e9:.1f} GB ===")
counts={}
for i,c in enumerate(sel,1):
    r=copy_one(c["relative_path"], c["bytes"]); counts[r]=counts.get(r,0)+1
    log(f"[{i}/{len(sel)}] {r} {c['canonical_task_id']} {counts}")
    if r=="nomount": break
log(f"=== breadth done: {counts} ===")
