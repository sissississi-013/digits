"""Decompose hand-trajectory discontinuities into CAMERA / TRACKER_FAIL / FAST_MOTION.

A raw "the hand moved a long way between two 10 Hz samples" event has three possible
causes, and lumping them together makes the metric indefensible:

  CAMERA       the head rotated, so the whole image moved. Predicted from the
               calibrated gyro: a rotation of dtheta shifts image points by ~f*dtheta px.
  TRACKER_FAIL the detector lost the hand and re-acquired it somewhere else. Signature
               is a *round trip*: the position leaves and comes back within a few samples.
  FAST_MOTION  a genuine fast reach. Large residual displacement, no round trip.
"""
import numpy as np
from . import LM_FPS
from .imu import focal, head_rotation_rate

REF_W, REF_H = 640, 360          # landmarks were extracted at this size

def _px(A, lidx):
    return np.stack([A[:,lidx,0]*REF_W, A[:,lidx,1]*REF_H], 1)

def classify(clip_id, npz, lidx=8, jump_px=None, return_frac=0.5, window=3):
    """Returns per-hand dict of event index arrays plus counts and rates.

    jump_px defaults to 12% of the image diagonal (~88 px at 640x360).
    return_frac: a round trip counts if the path comes back within this fraction
                 of the jump distance. window: how many samples it may take.
    """
    t = npz["t"].astype(np.float64)
    if jump_px is None:
        jump_px = 0.12*np.hypot(REF_W, REF_H)
    fx, fy, calibrated = focal(clip_id, REF_W, REF_H)
    f = 0.5*(fx+fy)
    w = head_rotation_rate(clip_id, t)                 # rad/s at each sample
    cam_px = f * (w / LM_FPS)                          # predicted image shift per sample

    out = {"calibrated": calibrated, "jump_px": float(jump_px),
           "duration_min": float(t[-1]-t[0])/60.0, "hands": {}}
    for hand in ("left","right"):
        A = npz[hand]
        ok = ~np.isnan(A[:,0,0])
        xy = np.nan_to_num(_px(A, lidx))
        d  = np.linalg.norm(np.diff(xy, axis=0, prepend=xy[:1]), axis=1)
        valid = ok & np.roll(ok,1); valid[0]=False
        resid = np.maximum(0.0, d - cam_px)

        big      = valid & (d > jump_px)
        camera   = big & (resid <= jump_px)             # head rotation explains it
        residual = big & (resid >  jump_px)

        tracker = np.zeros_like(residual)
        fast    = np.zeros_like(residual)
        for i in np.nonzero(residual)[0]:
            origin = xy[i-1]
            back = False
            for k in range(1, window+1):
                j = i+k
                if j >= len(xy) or not ok[j]: break
                if np.linalg.norm(xy[j]-origin) < return_frac*d[i]:
                    back = True; break
            (tracker if back else fast)[i] = True

        mins = max(out["duration_min"], 1e-9)
        vis_mins = max(ok.sum()/(LM_FPS*60.0), 1e-9)   # minutes the hand was actually seen
        out["hands"][hand] = dict(
            visible_frac = float(ok.mean()), visible_min = float(vis_mins),
            n_camera = int(camera.sum()), n_tracker = int(tracker.sum()),
            n_fast = int(fast.sum()),
            camera_per_min = camera.sum()/mins,
            tracker_per_min = tracker.sum()/mins,
            fast_per_min = fast.sum()/mins,
            tracker_per_visible_min = tracker.sum()/vis_mins,
            fast_per_visible_min = fast.sum()/vis_mins,
            idx_camera = np.nonzero(camera)[0], idx_tracker = np.nonzero(tracker)[0],
            idx_fast = np.nonzero(fast)[0],
        )
    h = out["hands"]
    out["tracker_per_min"] = sum(h[k]["tracker_per_min"] for k in h)
    out["camera_per_min"]  = sum(h[k]["camera_per_min"]  for k in h)
    out["fast_per_min"]    = sum(h[k]["fast_per_min"]    for k in h)
    # normalised by time the hand was actually visible: a clip where the hand is
    # almost never seen must not score well simply for lack of opportunity
    tv = sum(h[k]["n_tracker"] for k in h)
    vm = sum(h[k]["visible_min"] for k in h)
    out["tracker_per_visible_min"] = tv/max(vm,1e-9)
    out["fast_per_visible_min"] = sum(h[k]["n_fast"] for k in h)/max(vm,1e-9)
    ok_any = (~np.isnan(npz["left"][:,0,0])) | (~np.isnan(npz["right"][:,0,0]))
    out["visible_frac"] = float(ok_any.mean())
    out["visible_frac_best_hand"] = float(max(h[k]["visible_frac"] for k in h))
    out["visible_frac_both"] = float(((~np.isnan(npz["left"][:,0,0])) &
                                     (~np.isnan(npz["right"][:,0,0]))).mean())
    return out
