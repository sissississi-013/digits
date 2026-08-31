"""Batch-render plates into app/plates/. Idempotent; safe to re-run as extraction fills in."""
import glob, os, sys, json, numpy as np
import render_plate as rp
rp.W, rp.H = 1400, 788
os.makedirs("app/plates", exist_ok=True)
os.makedirs("app/data", exist_ok=True)
gains={}
n=0
for p in sorted(glob.glob("derived/landmarks/*.npz")):
    cid=os.path.basename(p)[:-4]
    out=f"app/plates/{cid}.png"
    if os.path.exists(out) and "--force" not in sys.argv: continue
    res = rp.plate(p, out, furniture=False); n+=1
    gains[cid] = rp.LAST_GAIN
    print("rendered", out, f"{os.path.getsize(out)/1e3:.0f} kB", flush=True)
# carry the per-plate exposure gain to the browser so the animated canvas
# matches the static plate's brightness instead of guessing at it
old={}
if os.path.exists("app/data/exposure.json"):
    old=json.load(open("app/data/exposure.json"))
old.update(gains)
json.dump(old, open("app/data/exposure.json","w"))
print(f"done, {n} new plates, {len(old)} exposure gains")
