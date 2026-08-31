import os, subprocess, sys, json
from time import perf_counter as pc
D="/Volumes/WC14/WORLD_CONTEXT_EXPLORER_V3"
v=sorted(os.listdir(f"{D}/videos/axle-shaft-cutting"))
v=[x for x in v if x.endswith(".mp4")][0]
p=f"{D}/videos/axle-shaft-cutting/{v}"
print("clip:",p, f"{os.path.getsize(p)/1e6:.0f} MB")

n=400*1024*1024
t=pc(); got=0
with open(p,"rb") as f:
    while got<n:
        b=f.read(8*1024*1024)
        if not b: break
        got+=len(b)
dt=pc()-t
print(f"RAW READ: {got/1e6:.0f} MB in {dt:.2f}s = {got/1e6/dt:.0f} MB/s")

# decode 1 fps of full 300s clip to raw, measure
t=pc()
r=subprocess.run(["ffmpeg","-v","error","-i",p,"-vf","fps=1,scale=384:-1","-f","null","-"],capture_output=True)
print(f"DECODE fps=1 scale384 whole 300s clip: {pc()-t:.1f}s  (rc={r.returncode}) {r.stderr[:200].decode()}")

t=pc()
r=subprocess.run(["ffmpeg","-v","error","-i",p,"-vf","fps=4,scale=384:-1","-f","null","-"],capture_output=True)
print(f"DECODE fps=4 scale384 whole 300s clip: {pc()-t:.1f}s (rc={r.returncode})")

t=pc()
r=subprocess.run(["ffmpeg","-v","error","-hwaccel","videotoolbox","-i",p,"-vf","fps=4,scale=384:-1","-f","null","-"],capture_output=True)
print(f"DECODE fps=4 w/ videotoolbox: {pc()-t:.1f}s (rc={r.returncode}) {r.stderr[:200].decode()}")
