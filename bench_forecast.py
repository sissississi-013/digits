"""Train one identical small forecaster per trade; report skill over the
constant-velocity baseline. Runs locally (MPS/CPU) or inside Modal."""
import glob, json, os, sys, numpy as np, torch, torch.nn as nn
from collections import defaultdict
from wcforge.forecast import clip_windows, baseline, temporal_split, L, DIM

DEV = "mps" if torch.backends.mps.is_available() else "cpu"

# Every trade trains on exactly this many windows. Without it, skill would track how
# much data a trade happens to have rather than how learnable its motion is.
TRAIN_BUDGET = 300
MIN_TEST = 60

class Net(nn.Module):
    """Same architecture and hyper-parameters for every trade. Differences in the
    result must come from the data, not from tuning."""
    def __init__(self, hid=128):
        super().__init__()
        self.f=nn.Sequential(nn.Flatten(), nn.Linear(L*DIM,hid), nn.GELU(),
                             nn.Linear(hid,hid), nn.GELU(), nn.Linear(hid,DIM))
    def forward(self,x): return self.f(x)

def med_err(pred, Y):
    return float(np.median(np.linalg.norm(pred-Y, axis=1)))

def run_trade(bundles, seed, epochs=60, bs=256, lr=2e-3):
    """bundles: list of (X, Y, starts, n_frames) — one per clip of this trade."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr=[];Ytr=[];Xva=[];Yva=[];Xte=[];Yte=[]
    for X,Y,starts,nf in bundles:
        tr,va,te = temporal_split(starts, nf)
        for m,(xs,ys) in zip((tr,va,te),((Xtr,Ytr),(Xva,Yva),(Xte,Yte))):
            if m.any(): xs.append(X[m]); ys.append(Y[m])
    if not Xtr or not Xte or not Xva: return None
    cat=lambda a: np.concatenate(a,0)
    Xtr,Ytr,Xva,Yva,Xte,Yte = cat(Xtr),cat(Ytr),cat(Xva),cat(Yva),cat(Xte),cat(Yte)
    if len(Xtr) < TRAIN_BUDGET or len(Xte) < MIN_TEST:
        return dict(insufficient=True, n_train_available=int(len(Xtr)),
                    n_test_available=int(len(Xte)))
    # equal training budget for every trade
    rng=np.random.default_rng(seed)
    sel=rng.choice(len(Xtr), TRAIN_BUDGET, replace=False)
    Xtr, Ytr = Xtr[sel], Ytr[sel]

    net=Net().to(DEV); opt=torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    xt=torch.tensor(Xtr,device=DEV); yt=torch.tensor(Ytr,device=DEV)
    xv=torch.tensor(Xva,device=DEV); yv=torch.tensor(Yva,device=DEV)
    best=(1e9,None)
    for ep in range(epochs):
        net.train(); perm=torch.randperm(len(xt),device=DEV)
        for i in range(0,len(xt),bs):
            idx=perm[i:i+bs]
            loss=nn.functional.smooth_l1_loss(net(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            vl=float(nn.functional.smooth_l1_loss(net(xv), yv))
        if vl<best[0]: best=(vl,{k:v.detach().clone() for k,v in net.state_dict().items()})
    if best[1] is not None: net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad():
        pred=net(torch.tensor(Xte,device=DEV)).cpu().numpy()
    e_model=med_err(pred, Yte)
    e_base =med_err(baseline(Xte), Yte)
    return dict(skill=1.0-e_model/max(e_base,1e-9), err_model=e_model, err_base=e_base,
                n_train=int(len(Xtr)), n_test=int(len(Xte)), val_loss=best[0])

def build():
    """Group prepared windows by trade."""
    by=defaultdict(list); meta={}
    for p in sorted(glob.glob("derived/landmarks/*.npz")):
        d=np.load(p, allow_pickle=True)
        w=clip_windows(d)
        if w is None: continue
        X,Y,starts,scale=w
        by[str(d["task"])].append((X,Y,starts,len(d["t"])))
        meta.setdefault(str(d["task"]),[]).append(dict(clip=str(d["clip_id"]),
            n_windows=int(len(starts)), scale=scale))
    return by, meta

if __name__=="__main__":
    seeds=[int(x) for x in (sys.argv[1].split(",") if len(sys.argv)>1 else [0,1,2])]
    by, meta = build()
    print(f"device={DEV}  trades with usable windows: {len(by)}")
    out={}
    for task in sorted(by):
        raw=[r for r in (run_trade(by[task], s) for s in seeds) if r]
        insuff=[r for r in raw if r.get("insufficient")]
        runs=[r for r in raw if not r.get("insufficient")]
        if not runs:
            navail=insuff[0]["n_train_available"] if insuff else 0
            ntest=insuff[0]["n_test_available"] if insuff else 0
            out[task]=dict(insufficient=True, n_train_available=navail,
                           n_test_available=ntest, n_clips=len(by[task]),
                           clips=meta.get(task,[]))
            print(f"  {task:34s} INSUFFICIENT  clean windows: train={navail} test={ntest}")
            continue
        sk=np.array([r["skill"] for r in runs])
        out[task]=dict(skill_mean=float(sk.mean()), skill_sd=float(sk.std()),
                       skills=[float(x) for x in sk],
                       err_model=float(np.mean([r["err_model"] for r in runs])),
                       err_base=float(np.mean([r["err_base"] for r in runs])),
                       n_train=TRAIN_BUDGET, n_test=runs[0]["n_test"],
                       n_train_available=int(runs[0]["n_train"]),
                       n_clips=len(by[task]), clips=meta[task])
        print(f"  {task:34s} skill={sk.mean():+.3f} ±{sk.std():.3f}  "
              f"err {out[task]['err_model']:.3f} vs base {out[task]['err_base']:.3f}  "
              f"n_tr={runs[0]['n_train']}")
    json.dump(out, open("derived/forecast.json","w"), indent=1)
    ok=[t for t,v in out.items() if not v.get("insufficient")]
    bad=[t for t,v in out.items() if v.get("insufficient")]
    print(f"\nwrote derived/forecast.json  {len(ok)} scored, {len(bad)} insufficient")
    if ok:
        sk=np.array([out[t]["skill_mean"] for t in ok])
        print(f"skill: min={sk.min():+.3f} med={np.median(sk):+.3f} max={sk.max():+.3f}")
