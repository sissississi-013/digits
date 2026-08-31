"""Fan the forecasting benchmark out over Modal: every (trade x seed) in parallel.

Locally this is ~1000 sequential trainings. On Modal it is ~1000 tiny CPU containers
running at once, which is the only reason to reach for a GPU cloud at this data scale —
the model is small; the *statistics* are what need the parallelism.
"""
import json, os, sys
import modal

app = modal.App("wc-trainability")

image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("torch==2.9.0", "numpy")
         .add_local_dir("derived/bundles", "/bundles", copy=True)
         .add_local_dir("wcforge", "/root/wcforge", copy=True))

@app.function(image=image, cpu=2.0, memory=2048, timeout=900,
              max_containers=60, retries=1)
def train_one(task: str, seed: int, budget: int = 300, min_test: int = 60):
    import numpy as np, torch, torch.nn as nn
    sys.path.insert(0, "/root")
    from wcforge.forecast import baseline, temporal_split, L, DIM

    d = np.load(f"/bundles/{task}.npz", allow_pickle=True)
    X, Y, starts, cix, nf = d["X"], d["Y"], d["starts"], d["clip_ix"], d["clip_nframes"]

    tr = np.zeros(len(X), bool); va = np.zeros(len(X), bool); te = np.zeros(len(X), bool)
    for i in range(len(nf)):
        m = cix == i
        a, b, c = temporal_split(starts[m], int(nf[i]))
        tr[m] = a; va[m] = b; te[m] = c
    if tr.sum() < budget or te.sum() < min_test:
        return dict(task=task, seed=seed, insufficient=True,
                    n_train_available=int(tr.sum()), n_test_available=int(te.sum()))

    rng = np.random.default_rng(seed)
    tri = np.nonzero(tr)[0]; tri = rng.choice(tri, budget, replace=False)
    Xtr, Ytr = X[tri], Y[tri]
    Xva, Yva = X[va], Y[va]
    Xte, Yte = X[te], Y[te]

    torch.manual_seed(seed)
    net = nn.Sequential(nn.Flatten(), nn.Linear(L*DIM,128), nn.GELU(),
                        nn.Linear(128,128), nn.GELU(), nn.Linear(128,DIM))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    xt=torch.tensor(Xtr); yt=torch.tensor(Ytr)
    xv=torch.tensor(Xva); yv=torch.tensor(Yva)
    best=(1e9,None)
    for ep in range(60):
        net.train(); perm=torch.randperm(len(xt))
        for i in range(0,len(xt),256):
            idx=perm[i:i+256]
            loss=nn.functional.smooth_l1_loss(net(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): vl=float(nn.functional.smooth_l1_loss(net(xv), yv))
        if vl<best[0]: best=(vl,{k:v.clone() for k,v in net.state_dict().items()})
    if best[1]: net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad(): pred=net(torch.tensor(Xte)).numpy()
    med=lambda p: float(np.median(np.linalg.norm(p-Yte,axis=1)))
    em, eb = med(pred), med(baseline(Xte))
    return dict(task=task, seed=seed, insufficient=False,
                skill=1.0-em/max(eb,1e-9), err_model=em, err_base=eb,
                n_train=int(budget), n_test=int(te.sum()),
                n_train_available=int(tr.sum()), val_loss=best[0])

@app.local_entrypoint()
def main(seeds: int = 20):
    summary = json.load(open("derived/bundles/_summary.json"))
    tasks = sorted(summary)
    jobs = [(t, s) for t in tasks for s in range(seeds)]
    print(f"dispatching {len(jobs)} runs ({len(tasks)} trades x {seeds} seeds)")
    out = list(train_one.starmap(jobs))

    by = {}
    for r in out:
        by.setdefault(r["task"], []).append(r)
    res = {}
    import statistics
    for t, rs in by.items():
        ok = [r for r in rs if not r["insufficient"]]
        if not ok:
            res[t] = dict(insufficient=True,
                          n_train_available=rs[0]["n_train_available"],
                          n_test_available=rs[0]["n_test_available"],
                          n_clips=summary[t]["n_clips"])
            continue
        sk = [r["skill"] for r in ok]
        res[t] = dict(insufficient=False, skill_mean=statistics.fmean(sk),
                      skill_sd=(statistics.stdev(sk) if len(sk)>1 else 0.0),
                      skills=sk, n_seeds=len(sk),
                      err_model=statistics.fmean([r["err_model"] for r in ok]),
                      err_base=statistics.fmean([r["err_base"] for r in ok]),
                      n_train=ok[0]["n_train"], n_test=ok[0]["n_test"],
                      n_train_available=ok[0]["n_train_available"],
                      n_clips=summary[t]["n_clips"])
    json.dump(res, open("derived/forecast.json","w"), indent=1)
    good=[t for t,v in res.items() if not v["insufficient"]]
    print(f"wrote derived/forecast.json — {len(good)} scored, {len(res)-len(good)} insufficient")
    if good:
        sk=[res[t]["skill_mean"] for t in good]
        print(f"skill: min={min(sk):+.3f} median={statistics.median(sk):+.3f} max={max(sk):+.3f}")
