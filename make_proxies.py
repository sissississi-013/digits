"""480x270 faststart proxies for the footage layer. Hardware-encoded, resumable.

Sized so one clip per trade fits comfortably inside a Vercel Pro static deploy while
still being legible as a verification layer behind the trails."""
import glob, json, os, subprocess, sys
D="/Users/sissi/wc-forge/data"; OUT="/Users/sissi/wc-forge/app/video"
os.makedirs(OUT, exist_ok=True)
clips={c["clip_id"]:c for c in (json.loads(l) for l in open(f"{D}/meta/clips.jsonl"))}
want=[os.path.basename(p)[:-4] for p in sorted(glob.glob("derived/landmarks/*.npz"))]
# shard N M  -> take every M-th starting at N, so several can run in parallel
if len(sys.argv)>2 and sys.argv[1]=="shard":
    n,m=int(sys.argv[2]),int(sys.argv[3])
    want=[c for i,c in enumerate(want) if i%m==n]
elif len(sys.argv)>1:
    want=[c for c in want if c in sys.argv[1:]]
todo=[c for c in want if not os.path.exists(f"{OUT}/{c}.mp4")
      and os.path.exists(f"{D}/{clips[c]['relative_path']}")]
# demo-critical clips first: the two verified contaminations, then the curated set
PRIORITY=["clip_v2t74hm2xttqe","clip_qjsx5cwhxuxwi","clip_322c7pdpympec",
          "clip_djubridoxc7gg","clip_366tluynubfim","clip_3ehh7nbm5rnhw"]
try:
    PRIORITY += [o["clip_id"] for o in json.load(open("derived/web_clips.json"))]
except Exception: pass
rank={c:i for i,c in enumerate(PRIORITY)}
todo.sort(key=lambda c: rank.get(c, 10_000))
print(f"{len(todo)} proxies to build ({len(want)-len(todo)} already present)")
for i,cid in enumerate(todo,1):
    src=f"{D}/{clips[cid]['relative_path']}"; dst=f"{OUT}/{cid}.mp4"; tmp=dst+".part"
    r=subprocess.run(["ffmpeg","-v","error","-y","-i",src,
        "-vf","scale=480:270","-c:v","libx264","-crf","30","-preset","veryfast","-pix_fmt","yuv420p",
        "-movflags","+faststart","-an","-f","mp4", tmp], capture_output=True)
    if r.returncode==0 and os.path.getsize(tmp)>1000:
        os.replace(tmp,dst)
        print(f"[{i}/{len(todo)}] {cid} {os.path.getsize(dst)/1e6:.1f} MB", flush=True)
    else:
        if os.path.exists(tmp): os.remove(tmp)
        print(f"[{i}/{len(todo)}] FAIL {cid} {r.stderr[:160].decode()}", flush=True)
tot=sum(os.path.getsize(f"{OUT}/{f}") for f in os.listdir(OUT) if f.endswith(".mp4"))
print(f"total proxy size {tot/1e6:.0f} MB")
