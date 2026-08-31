"""Self-supervised hand-motion forecasting: the downstream task the audit is judged against.

Given 2.0 s of hand trajectory, predict where the hand is 0.5 s later. This is the
minimal form of what an imitation policy does — predict the next action — so per-trade
forecast skill is a direct, learned measure of how learnable that trade's motion is.

Everything is reported as *skill over a constant-velocity baseline*, so a trade whose
hands barely move cannot win by default.
"""
import numpy as np

L, H = 20, 5          # 2.0 s of context at 10 Hz, 0.5 s horizon
TRACKS = 3            # index tip, wrist, thumb tip of the better-seen hand
DIM = TRACKS*2

def clip_windows(npz):
    """Returns (X, Y, starts, scale) for one clip, or None if too little clean data.

    X: (n, L, DIM) context, centred on the last context sample and scaled by the clip's
       own 95th-percentile step so trades with large motions are not advantaged.
    Y: (n, DIM) displacement from that last sample to the sample H steps later.
    """
    best, bok = None, -1.0
    for hand in ("left","right"):
        A=npz[hand]; ok=~np.isnan(A[:,0,0])
        if ok.mean()>bok: bok, best = ok.mean(), hand
    A=npz[best]
    P=np.stack([A[:,8,:2], A[:,0,:2], A[:,4,:2]], axis=1)      # (n,3,2)
    valid=~np.isnan(P[:,:,0]).any(axis=1)
    n=len(P)
    if n < L+H+50: return None

    step=np.linalg.norm(np.diff(P[:,0,:],axis=0,prepend=P[:1,0,:]),axis=1)
    sv=step[valid & np.roll(valid,1)]
    scale=float(np.percentile(sv,95)) if sv.size>20 else 0.0
    if not np.isfinite(scale) or scale<=1e-6: return None

    # only windows whose context AND target are fully valid
    starts=[]
    for s in range(0, n-(L+H)):
        if valid[s:s+L].all() and valid[s+L+H-1]:
            starts.append(s)
    if len(starts) < 60: return None
    starts=np.asarray(starts)

    ctx=np.stack([P[s:s+L] for s in starts])                   # (m,L,3,2)
    anchor=ctx[:,-1:,:,:]                                       # (m,1,3,2)
    tgt=np.stack([P[s+L+H-1] for s in starts])[:,None,:,:]      # (m,1,3,2)
    X=((ctx-anchor)/scale).reshape(len(starts),L,DIM).astype(np.float32)
    Y=((tgt-anchor)/scale).reshape(len(starts),DIM).astype(np.float32)
    return X, Y, starts, scale

def baseline(X):
    """Constant-velocity extrapolation from the last 3 context samples."""
    v=(X[:,-1,:]-X[:,-4,:])/3.0
    return v*H

def temporal_split(starts, n_frames, fracs=(0.6,0.2)):
    """Split window start indices by time: first 60% train, next 20% val, last 20% test."""
    a=int(n_frames*fracs[0]); b=int(n_frames*(fracs[0]+fracs[1]))
    tr=starts< a
    va=(starts>=a)&(starts< b)
    te=starts>=b
    return tr, va, te
