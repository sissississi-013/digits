"""Compute metrics for every cached clip -> derived/metrics.json. Re-runnable."""
import json, glob, os, numpy as np
from wcforge.metrics import for_clip

rows=[]
for p in sorted(glob.glob("derived/landmarks/*.npz")):
    d=np.load(p, allow_pickle=True)
    try:
        rows.append(for_clip(str(d["clip_id"]), d))
    except Exception as e:
        print("FAIL", p, type(e).__name__, e)
os.makedirs("derived", exist_ok=True)
json.dump(rows, open("derived/metrics.json","w"), indent=1)
os.makedirs("app/data", exist_ok=True)
# task-level aggregate for the ledger
import collections, statistics
by=collections.defaultdict(list)
for r in rows: by[r["task"]].append(r)
agg=[]
def med(v):
    v=[x for x in v if x is not None]
    return statistics.median(v) if v else None
for task,rs in by.items():
    agg.append(dict(task=task, n=len(rs),
        visible_frac=med([r["visible_frac"] for r in rs]),
        tracker_per_visible_min=med([r["tracker_per_visible_min"] for r in rs]),
        body_coupling=med([r["body_coupling"] for r in rs]),
        cycle_r=med([r["cycle_r"] for r in rs]),
        workspace_pct=med([r["workspace_pct"] for r in rs]),
        wrong_hand_rate=med([r.get("wrong_hand_rate") for r in rs]),
        skeleton_stability_cv=med([r.get("skeleton_stability_cv") for r in rs]),
        head_pitch_range=med([r["head_pitch_range"] for r in rs]),
        clips=[r["clip_id"] for r in rs]))
# fold in the benchmark outcome so the cheap metrics and the expensive result
# sit in one table and can be compared directly
fc={}
if os.path.exists("derived/forecast.json"):
    fc=json.load(open("derived/forecast.json"))
for a in agg:
    f=fc.get(a["task"])
    if not f:
        a["skill"]=None; a["skill_sd"]=None; a["train_state"]="not run"
    elif f.get("insufficient"):
        a["skill"]=None; a["skill_sd"]=None; a["train_state"]="insufficient"
        a["n_train_available"]=f.get("n_train_available")
    else:
        a["skill"]=f["skill_mean"]; a["skill_sd"]=f.get("skill_sd")
        a["train_state"]="scored"; a["n_seeds"]=f.get("n_seeds", len(f.get("skills",[])))
agg.sort(key=lambda a:a["task"])
json.dump(dict(clips=rows, tasks=agg), open("app/data/metrics.json","w"))
print(f"wrote derived/metrics.json + app/data/metrics.json  {len(rows)} clips / {len(agg)} tasks")
if rows:
    for k in ["visible_frac","tracker_per_visible_min","body_coupling","cycle_r","workspace_pct"]:
        v=np.array([r[k] for r in rows if r[k] is not None],float)
        print(f"  {k:26s} n={len(v):3d}  min={v.min():8.3f}  med={np.median(v):8.3f}  max={v.max():8.3f}")
