# Validation findings (measured, chronological)

## ✅ Data is secured — the flash drive is now expendable
Local on internal SSD at `/Users/sissi/wc-forge/data` (21 GB):
- **424/424 IMU sidecars** (1.4 GB) — the complete motion corpus
- **424/424 thumbnails**, **300/300 ui-previews** (247 MB), full `meta/`
- **98 full 1080p clips covering ALL 50 trades**: 9 clips each for
  zip-tape-bartacking, oil-seal-pressing, register-ring-binding,
  garment-folding-general, buttonhole-stitching, metal-grinding (54 clips),
  plus 1 clip for each of the other 44 trades.
The WC14 drive dropped off the USB bus **5 separate times** during ingest. The resumable
puller (`pull.py`) recovered from every one automatically. Do not plan any further drive reads.

## ✅ Hand detection works on this footage
2,875 real frames across 12 tasks, MediaPipe 0.10.21, 640x360:
**85.3% overall yield, ~31 fps on the M2 CPU.**
Per task: zip-tape-bartacking 100%, oil-seal-pressing 98%, register-ring-binding 97%,
cnc-machine-operation 97%, metal-grinding 96%, garment-folding-general 95%,
garment-iron-press 95%, garment-label-attachment 85%, fabric-cutting-scissor 72%,
garment-carton-packing 68%, garment-button-attachment 65%, **buttonhole-stitching 57%**.
On full 5-min clips: 83-97%.

## ❌ NEGATIVE: head gyro does NOT reveal work cycles
Envelope autocorrelation of calibrated gyro magnitude collapsed to the search floor (0.40 s)
on 20 of 24 clips — it locks onto jitter/machine vibration, not work.
axle-shaft-cutting showed strong 0.40 s periodicity (r=0.73-0.76) = **machine vibration at
~2.5 Hz**, which is interesting but is not a human work cycle.
Matches the documented ego-IMU blind spot: *blind when the head is still and only the arms move.*

## ✅ Gravity-aligned head attitude IS usable (drift-free)
Low-passing the calibrated accelerometer at 0.4 Hz gives a gravity vector, hence absolute
head pitch/roll with **no integration drift**. Measured pitch swing per clip: **15-60 deg**,
sd 1.7-14.2 deg. Autocorrelation of attitude gives plausible 8-40 s periods but only
r = 0.02-0.43 — a real posture signal, not a reliable clock.

## ❌ NEGATIVE (v1): cycle detection from mean hand image position
8 full clips, feature = mean of both wrists + index tips in raw normalized image coords.
- Autocorrelation: r = 0.08-0.64 (only 1 of 8 above 0.4)
- Foote self-similarity novelty: interval **CV = 0.91-3.49** (CV > 1 == arbitrary)
**Diagnosis (my error, not the data's):** on a head-mounted camera, image position =
hand motion + camera motion, so every head turn injects fake hand movement. Collapsing both
hands into one point also destroys the left/right phase structure that bench work is built on.

## → v3 experiment in flight: gyro-stabilised, hand-decomposed features
Comparing 5 features on clips with `calibration_status=intrinsics_and_gyro`:
1. `raw_pos` — both wrists, raw image coords (the failing baseline)
2. `STAB_pos` — **image px -> angle via fisheye fx/fy, minus integrated calibrated gyro
   rotation** => hands in a head-stabilised frame. This is the calibration payoff.
3. `hand_SHAPE` — 21 landmarks minus wrist, scale-normalised (translation-invariant grip pose)
4. `speed` — wrist speed magnitude per hand
5. `aperture` — thumb(4)-index(8) distance per hand
Metric: strongest interior autocorrelation peak in 1.5-45 s.

## Environment gotchas (cost me time; recorded so they cost nothing again)
- **`mediapipe==1.0.1` is BROKEN on macOS arm64** — aborts in `DrishtiMetalHelper`
  ("Service is unavailable") in BOTH IMAGE and VIDEO running modes. **Pin `0.10.21`.**
- `detect_for_video` needs strictly increasing ms timestamps: `int(round(i*1000/fps))`.
- The Claude session's cwd is on the failing drive, so shell calls break when it drops.
  Work from `/Users/sissi/wc-forge`.
- Hand positions are **image-space only**. MediaPipe world landmarks are hand *shape* with
  origin at the hand centroid — there is no metric wrist translation. No "travelled N metres".
