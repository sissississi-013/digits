"""Pull full 1080p clips for a focused task subset, disconnect-tolerant."""
import json, sys
sys.path.insert(0,"/Users/sissi/wc-forge")
from pull import copy_one, log, DST

TASKS = ["zip-tape-bartacking","oil-seal-pressing","register-ring-binding",
         "garment-folding-general","buttonhole-stitching","metal-grinding"]

clips=[json.loads(l) for l in open(f"{DST}/meta/clips.jsonl")]
sel=[c for c in clips if c["canonical_task_id"] in TASKS and c["quality_status"]=="pass"]
sel.sort(key=lambda c:(c["canonical_task_id"],c["task_clip_index"]))
gb=sum(c["bytes"] for c in sel)/1e9
log(f"=== subset pull: {len(sel)} clips, {len(TASKS)} tasks, {gb:.1f} GB ===")
counts={}
for i,c in enumerate(sel,1):
    r=copy_one(c["relative_path"], c["bytes"])
    counts[r]=counts.get(r,0)+1
    log(f"[{i}/{len(sel)}] {r} {c['canonical_task_id']}/{c['clip_id']} {counts}")
    if r=="nomount": break
log(f"=== subset done: {counts} ===")
