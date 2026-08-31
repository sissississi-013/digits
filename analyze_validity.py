"""Does the cheap audit predict the expensive outcome?

The audit computes four metrics in seconds without training anything. The benchmark
trains an identical small forecaster per trade. This asks whether the first predicts
the second — which is the difference between a plausible proxy and a validated one.

Rank (Spearman) correlation, because n is small and nothing here is expected linear.
Bootstrap confidence intervals, because with ~20-50 trades a bare r is not a claim.
"""
import json, numpy as np, sys

CHEAP = [("visible_frac","Hands visible", +1),
         ("tracker_per_visible_min","Trajectory breaks", -1),
         ("body_coupling","Body-borne vibration", 0),
         ("workspace_pct","Hand workspace", 0),
         ("wrong_hand_rate","Not the wearer's hand", -1),
         ("cycle_r","Cycle strength", +1)]
B = 10000

def rank(a):
    a=np.asarray(a,float); o=a.argsort(); r=np.empty(len(a),float)
    r[o]=np.arange(len(a),dtype=float)
    # average ties
    _,inv,cnt=np.unique(a,return_inverse=True,return_counts=True)
    for i,c in enumerate(cnt):
        if c>1:
            m=inv==i; r[m]=r[m].mean()
    return r

def spearman(x,y):
    rx,ry=rank(x),rank(y)
    rx=rx-rx.mean(); ry=ry-ry.mean()
    d=np.sqrt((rx**2).sum()*(ry**2).sum())
    return float((rx*ry).sum()/d) if d>0 else 0.0

def boot_ci(x,y,B=B,seed=0):
    rng=np.random.default_rng(seed); n=len(x); out=np.empty(B)
    for b in range(B):
        i=rng.integers(0,n,n)
        out[b]=spearman(np.asarray(x)[i], np.asarray(y)[i])
    return float(np.percentile(out,2.5)), float(np.percentile(out,97.5))

fc=json.load(open("derived/forecast.json"))
met={t["task"]:t for t in json.load(open("app/data/metrics.json"))["tasks"]}

scored={t:v for t,v in fc.items() if not v.get("insufficient")}
insuff={t:v for t,v in fc.items() if v.get("insufficient")}
print(f"trades scored: {len(scored)}   insufficient clean windows: {len(insuff)}\n")

# ---- 1. can the cheap metrics predict WHETHER a trade yields a trainable set at all?
print("=== 1. Predicting whether a trade yields enough clean windows to train on ===")
allt=[t for t in fc if t in met]
y=np.array([0.0 if t in insuff else 1.0 for t in allt])
gate=[]
for k,lab,_ in CHEAP:
    x=[met[t][k] for t in allt]
    if any(v is None for v in x): print(f"  {lab:24s} (missing values, skipped)"); continue
    r=spearman(x,y); lo,hi=boot_ci(x,y)
    print(f"  {lab:24s} rho={r:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  n={len(allt)}")
    gate.append(dict(metric=k,label=lab,rho=r,ci=[lo,hi],excludes_zero=not (lo<0<hi)))

# ---- 2. among trainable trades, do the cheap metrics predict HOW WELL it trains?
print("\n=== 2. Predicting forecast skill among trades that do train ===")
ts=[t for t in scored if t in met]
sk=np.array([scored[t]["skill_mean"] for t in ts])
print(f"  skill: n={len(ts)}  min={sk.min():+.3f}  median={np.median(sk):+.3f}  max={sk.max():+.3f}")
rows=[]
for k,lab,_ in CHEAP:
    x=[met[t][k] for t in ts]
    if any(v is None for v in x): print(f"  {lab:24s} (missing values, skipped)"); continue
    r=spearman(x,sk); lo,hi=boot_ci(x,sk)
    sig = "" if (lo<0<hi) else "  *"
    print(f"  {lab:24s} rho={r:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]{sig}")
    rows.append(dict(metric=k,label=lab,rho=r,ci=[lo,hi],
                     excludes_zero=not (lo<0<hi)))

# ---- 3. within-trade reliability: is skill even a stable quantity?
print("\n=== 3. Is skill stable across seeds? ===")
sds=np.array([scored[t]["skill_sd"] for t in ts])
spread=sk.max()-sk.min()
print(f"  mean within-trade sd across seeds: {sds.mean():.3f}")
print(f"  between-trade spread:              {spread:.3f}")
print(f"  ratio: {spread/max(sds.mean(),1e-9):.1f}x  (>3 means trade differences exceed seed noise)")

json.dump(dict(n_scored=len(scored), n_insufficient=len(insuff),
               n_seeds=int(np.median([len(scored[t].get("skills",[1])) for t in ts])),
               skill={t:scored[t]["skill_mean"] for t in ts},
               skill_min=float(sk.min()), skill_max=float(sk.max()),
               skill_median=float(np.median(sk)),
               correlations=rows, correlations_gate=gate,
               seed_sd_mean=float(sds.mean()), between_spread=float(spread)),
          open("app/data/validity.json","w"), indent=1)
print("\nwrote app/data/validity.json")
