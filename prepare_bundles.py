"""Materialise per-trade forecasting windows so they can be shipped to Modal."""
import glob, json, os, numpy as np
from collections import defaultdict
from wcforge.forecast import clip_windows, L, DIM

os.makedirs("derived/bundles", exist_ok=True)
by=defaultdict(list)
for p in sorted(glob.glob("derived/landmarks/*.npz")):
    d=np.load(p, allow_pickle=True)
    w=clip_windows(d)
    if w is None: continue
    X,Y,starts,scale=w
    by[str(d["task"])].append((str(d["clip_id"]), X, Y, starts, len(d["t"]), scale))

summary={}
for task, clips in by.items():
    X=np.concatenate([c[1] for c in clips],0)
    Y=np.concatenate([c[2] for c in clips],0)
    starts=np.concatenate([c[3] for c in clips],0)
    cix=np.concatenate([np.full(len(c[3]), i, np.int32) for i,c in enumerate(clips)],0)
    nf=np.array([c[4] for c in clips], np.int32)
    np.savez_compressed(f"derived/bundles/{task}.npz", X=X, Y=Y, starts=starts,
                        clip_ix=cix, clip_nframes=nf,
                        clip_ids=np.array([c[0] for c in clips]),
                        scales=np.array([c[5] for c in clips], np.float32))
    summary[task]=dict(n_windows=int(len(X)), n_clips=len(clips))
json.dump(summary, open("derived/bundles/_summary.json","w"), indent=1)
tot=sum(os.path.getsize(f"derived/bundles/{t}.npz") for t in by)
print(f"{len(by)} trades, {sum(s['n_windows'] for s in summary.values())} windows, "
      f"{tot/1e6:.1f} MB on disk")
