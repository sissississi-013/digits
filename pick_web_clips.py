"""Choose the clips that go online: span the interesting range, stay under budget."""
import json, os, numpy as np
m=json.load(open("app/data/metrics.json"))
cl={c["clip_id"]:c for c in m["clips"]}
by={}
for c in m["clips"]:
    t=c["task"]
    if t not in by or c["visible_frac"]>by[t]["visible_frac"]: by[t]=c
tasks=list(by.values())
def has(c,k): return c.get(k) is not None
picks={}
def add(c,why):
    if c and c["clip_id"] not in picks: picks[c["clip_id"]]=why
srt=lambda k,rev: sorted([c for c in tasks if has(c,k)], key=lambda c:c[k], reverse=rev)
# the contrasts the demo is built on
add(srt("tracker_per_visible_min",False)[0], "cleanest trajectories")
add(srt("tracker_per_visible_min",True)[0],  "worst trajectories")
add(srt("visible_frac",True)[0],             "hands almost always visible")
add(srt("visible_frac",False)[0],            "hands rarely visible")
add(srt("body_coupling",True)[0],            "body takes the machine's vibration")
add(srt("body_coupling",False)[0],           "operator never touches the process")
add(srt("workspace_pct",True)[0],            "hands roam widest")
add(srt("workspace_pct",False)[0],           "hands barely move")
for c in srt("wrong_hand_rate",True)[:2]:    add(c, "tracked hand is not the wearer's")
add(srt("cycle_r",True)[0],                  "most periodic (still below 0.5)")
# fill up with a spread of scored trades
for c in sorted(tasks, key=lambda c: -(c.get("visible_frac") or 0)):
    if len(picks)>=15: break
    add(c, "coverage")
out=[{"clip_id":k,"task":cl[k]["task"],"why":v} for k,v in picks.items()]
json.dump(out, open("derived/web_clips.json","w"), indent=1)
print(f"{len(out)} clips chosen for the web build:")
for o in out: print(f"  {o['task']:34s} {o['clip_id']:22s} {o['why']}")
