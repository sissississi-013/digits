"""Per-clip trainability metrics. Every number here is measured, none is assumed."""
import numpy as np
from . import LM_FPS
from .imu import band_energy, attitude, clip_meta
from .jumps import classify, REF_W, REF_H

def periodicity(npz, lo=1.5, hi=45.0):
    """Best interior autocorrelation peak of the two-hand wrist path.

    Reported honestly: across every method tried, real factory work does not show
    clean global periodicity. r below ~0.5 means no usable cycle clock.
    """
    feats=[]
    for k in ("left","right"):
        A=npz[k]; ok=~np.isnan(A[:,0,0])
        if ok.mean()<0.3: continue
        xy=np.stack([A[:,0,0]*REF_W, A[:,0,1]*REF_H],1)
        for c in range(2):
            v=xy[:,c].copy(); m=np.isnan(v); idx=np.arange(len(v))
            if m.all(): continue
            if m.any(): v[m]=np.interp(idx[m],idx[~m],v[~m])
            feats.append(v)
    if not feats: return None, None
    X=np.stack(feats,1); X=X-X.mean(0)
    w=max(1,int(0.4*LM_FPS)); ker=np.ones(w)/w
    X=np.stack([np.convolve(X[:,i],ker,mode="same") for i in range(X.shape[1])],1)
    ac=sum(np.correlate(X[:,c],X[:,c],"full")[len(X)-1:] for c in range(X.shape[1]))
    if ac[0]<=0: return None,None
    ac/=ac[0]; lag=np.arange(len(ac))/LM_FPS
    m=(lag>=lo)&(lag<=hi); seg,lg=ac[m],lag[m]
    ii=np.where((seg[1:-1]>seg[:-2])&(seg[1:-1]>seg[2:]))[0]+1
    if not len(ii): return None,None
    j=ii[np.argmax(seg[ii])]
    return float(lg[j]), float(seg[j])

def workspace(npz):
    """Area of the 1-sigma covariance ellipse of hand position, as % of frame area.

    Image-space only. MediaPipe world landmarks give hand *shape*, not metric wrist
    translation, so this is deliberately not reported in centimetres.
    """
    pts=[]
    for k in ("left","right"):
        A=npz[k]; ok=~np.isnan(A[:,0,0])
        if ok.sum()<50: continue
        pts.append(np.stack([A[ok,0,0],A[ok,0,1]],1))
    if not pts: return None, None
    P=np.concatenate(pts,0)
    C=np.cov(P.T)
    ev=np.linalg.eigvalsh(C)
    ev=np.clip(ev,1e-12,None)
    area=float(np.pi*np.sqrt(ev[0]*ev[1]))*100.0     # normalized frame area -> %
    aniso=float(np.sqrt(ev[1]/ev[0]))                # elongation of the envelope
    return area, aniso

def ribbon(npz, bins=300):
    """Per-second hand visibility, 0-100. Drives the visibility ribbon in the UI."""
    ok=(~np.isnan(npz["left"][:,0,0])) | (~np.isnan(npz["right"][:,0,0]))
    idx=np.linspace(0,len(ok),bins+1).astype(int)
    return [int(round(100*ok[idx[i]:max(idx[i+1],idx[i]+1)].mean())) for i in range(bins)]

def for_clip(clip_id, npz):
    c=clip_meta(clip_id)
    j=classify(clip_id, npz)
    be=band_energy(clip_id)
    per_s, per_r = periodicity(npz)
    ws, aniso = workspace(npz)
    stab, stab_hands = skeleton_stability(npz)
    wrong, wrong_hands = wrong_hand_rate(npz)
    t,pitch,roll = attitude(clip_id)
    return dict(
        clip_id=clip_id, task=c["canonical_task_id"], camera_id=c["camera_id"],
        sequence_id=c["sequence_id"], repetition_id=c["independent_repetition_id"],
        calibration_status=c["calibration_status"] or "none",
        calibrated=bool(j["calibrated"]),
        duration_s=float(c["duration_s"]),
        # 1 observability
        visible_frac=j["visible_frac"], visible_frac_both=j["visible_frac_both"],
        # 2 trajectory continuity (gyro-disambiguated)
        tracker_per_visible_min=j["tracker_per_visible_min"],
        fast_per_visible_min=j["fast_per_visible_min"],
        camera_per_min=j["camera_per_min"],
        n_camera=sum(h["n_camera"] for h in j["hands"].values()),
        n_tracker=sum(h["n_tracker"] for h in j["hands"].values()),
        n_fast=sum(h["n_fast"] for h in j["hands"].values()),
        # 3 body-transmitted vibration
        band_lo=be[0] if be else None, band_mid=be[1] if be else None,
        body_coupling=be[2] if be else None, band_hi=be[3] if be else None,
        band_vhi=be[4] if be else None,
        # 4 periodicity (expected to be weak — that is the finding)
        cycle_s=per_s, cycle_r=per_r,
        # 5 workspace envelope
        workspace_pct=ws, workspace_aniso=aniso,
        # 6 skeleton stability (bone-length CV). Stability, NOT correctness — see docstring.
        skeleton_stability_cv=stab, skeleton_hands=stab_hands,
        # 7 tracked hand is not the wearer's own (other person, or a bare-forearm false positive)
        wrong_hand_rate=wrong, wrong_hands=wrong_hands,
        # head posture
        head_pitch_range=float(np.ptp(pitch)), head_pitch_sd=float(pitch.std()),
        # UI payload
        ribbon=ribbon(npz),
        tracker_at=[float(i/LM_FPS) for hand in j["hands"].values()
                    for i in hand["idx_tracker"]],
    )


BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),
         (9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]

def skeleton_stability(npz):
    """Temporal stability of the predicted hand skeleton — NOT its correctness.

    A real hand has fixed bone lengths, so we normalise each bone by that frame's hand
    scale (wrist -> middle-finger MCP) and take the coefficient of variation over time.

    IMPORTANT, and the reason this is not called "articulation reliability": a detector
    that falls back on a canonical flat-hand template when it cannot resolve the fingers
    produces a very *stable* skeleton, and therefore scores well here. We verified this
    by eye — the clip with the best score (clip_djubridoxc7gg, CV 0.172) is one where the
    fingers are visibly drawn splayed flat over a pinch grip. Low CV means "the detector
    is confident and consistent", which may mean it is right or may mean it has given up.
    Nothing in this project validates finger-level pose; all claims are about hand
    *position*, which frame inspection shows is reliable.
    """
    out={}
    for hand in ("left","right"):
        A=npz[hand]
        ok=~np.isnan(A[:,:,0]).any(axis=1)
        if ok.sum() < 100: continue
        P=A[ok][:,:,:2]
        scale=np.linalg.norm(P[:,9,:]-P[:,0,:], axis=1)          # wrist -> middle MCP
        good=scale>1e-4
        if good.sum() < 100: continue
        P=P[good]; scale=scale[good]
        cvs=[]
        for a,b in BONES:
            l=np.linalg.norm(P[:,a,:]-P[:,b,:], axis=1)/scale
            m=l.mean()
            if m>1e-6: cvs.append(l.std()/m)
        if cvs: out[hand]=float(np.median(cvs))
    if not out: return None, None
    # report the better hand, and how many hands were measurable
    return float(min(out.values())), len(out)


def wrong_hand_rate(npz):
    """Share of tracked frames where the hand is not the wearer's own reaching hand.

    On a head-mounted downward camera the wearer's forearms enter from the bottom of the
    frame, so wrist -> fingertip points broadly away from the bottom edge. A hand whose
    fingers point back toward the bottom is not reaching from the wearer's body.

    Two causes verified by frame inspection, both fatal for imitation learning:

      * a second worker across the bench, facing the wearer. clip_v2t74hm2xttqe
        (register-ring-binding, 95%; the whole trade sits at 88% over 9 clips) tracks a
        colleague's hands, and fits them correctly. The detector is not failing, it is
        tracking the wrong person.
      * a false positive on bare skin. clip_qjsx5cwhxuxwi (bottle-cleaning, 50%) has the
        wearer's own hands in frame but in blue rubber gloves; the detector misses them
        and fits a hand to the exposed forearm instead. Gloves defeat hand tracking.

    Either way the resulting trajectory is not the wearer's manipulation. Returns
    (rate over the hand with the lower rate, n_hands). Lower is better.
    """
    out={}
    for hand in ("left","right"):
        A=npz[hand]
        ok=(~np.isnan(A[:,0,0])) & (~np.isnan(A[:,12,0]))
        if ok.sum() < 100: continue
        v=A[ok][:,12,:2]-A[ok][:,0,:2]
        n=np.linalg.norm(v,axis=1)
        keep=n>1e-4
        if keep.sum() < 100: continue
        # image y grows downward; v[:,1] > 0 means fingers point toward the bottom edge
        out[hand]=float((v[keep,1] > 0).mean())
    if not out: return None, None
    return float(min(out.values())), len(out)
