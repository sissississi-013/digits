# Build card — DIGITS

*Fingers, and numbers.* A trainability audit of human hand work.

**Track:** Visualization · **Team:** solo · **Event:** Berkeley Robotics Hackathon

---

## What existed before the hackathon

- **The dataset**: `WORLD_CONTEXT_HACKATHON_V3_PUBLIC` 3.1.1 — 50 tasks, 424 clips, 35.3 h of
  1080p egocentric video, 424 IMU sidecars at ~200 Hz, camera calibration for 9 of 36 cameras.
  The release also ships its **own compiled Svelte explorer** (Explore / Wall / Task views), a
  `worldcontext` Python package (lazy frame + IMU access, selections, leakage-safe splits), a
  localhost server, and four example scripts. **None of that is my work and none of it is reused
  in this project** beyond reading the published `meta/*.jsonl` tables.
- **MediaPipe Hand Landmarker** (Google, pretrained, `hand_landmarker.task` float16).
- Libraries: NumPy, SciPy, OpenCV, MediaPipe 0.10.21.
- Typefaces: Zilla Slab, IBM Plex Mono, IBM Plex Serif (OFL), self-hosted.

## What I added during the event

Everything under `wc-forge/`:

| File | What it does |
|---|---|
| `pull.py`, `pull_subset.py`, `pull_breadth.py` | Disconnect-tolerant, resumable ingest (see failure note below) |
| `extract_landmarks.py` | Sharded landmark caching, 10 Hz, idempotent, 4 workers |
| `wcforge/imu.py` | Calibrated IMU: gyro→camera axis map, bias removal, time offset; drift-free gravity-aligned head attitude; Welch band energy |
| `wcforge/jumps.py` | **The core contribution.** Decomposes hand-path discontinuities into CAMERA / TRACKER_FAIL / FAST_MOTION using the calibrated gyroscope |
| `wcforge/metrics.py` | Five per-clip metrics + the visibility ribbon payload |
| `render_plate.py` | Plate renderer: true additive accumulation, velocity-encoded dashes, bloom, per-plate auto-exposure |
| `app/trace.js` | Browser-side plate: additive canvas accumulation, velocity-encoded dashes, 21-point skeleton at the playhead, external-clock playback |
| `serve.py` | Static server **with HTTP Range support** — Python's `http.server` ignores Range, which silently breaks video seeking |
| `make_proxies.py` | 640x360 hardware-encoded faststart proxies for the footage layer |
| `wcforge/forecast.py`, `bench_forecast.py`, `modal_bench.py` | The benchmark: equal-budget per-trade forecasting, locally or fanned out over Modal |
| `analyze_validity.py` | Rank correlation + bootstrap intervals: does the cheap audit predict the expensive outcome? |
| `bench/verify_align.py` | Draws one real frame with its own landmark row, to check claims about the tracker against pixels |
| `app/` | The instrument: comparison bench with Plate / Ghost / Footage layers, scrubbable visibility ribbon, sortable trade ledger, validation section, footnotes |

## The central claim, and the evidence

**Claim.** This corpus was collected so machines could learn industrial hand work. How much of it
is actually legible to a machine varies enormously between trades, and it is measurable.

1. **Hand observability spans 31%–99%** across trades measured. Buttonhole stitching yields a hand
   in 57% of frames on the 8-second previews and 78% on the full clip; plaster ceiling tile, 31%.
   A trade at the bottom cannot yield hand trajectories however much you record.
2. **Trajectory continuity is a separate axis from observability.** Oil-seal pressing is visible
   95–98% of the time yet breaks 17–21×/visible-minute; metal hole cleaning breaks 0.9×. The
   ranking only became defensible after normalising by *visible* time — before that, trades whose
   hands are barely seen scored best for lack of opportunity.
3. **Body-borne vibration (5–15 Hz gyro energy) separates trades by 28.4×** across all 424 clips,
   with between-trade spread 1.91× the within-trade spread. Verified by eye at both ends: axle
   shaft cutting (26.4%) is a man seated on the floor holding a part in bare hands against a
   powered spindle; CNC operation (2.5%) is an operator loading parts into a rigid enclosed
   machine that holds the workpiece itself.
4. **No clip has a usable work cycle.** Best autocorrelation across every clip measured is
   **r = 0.47**; the median is 0.16. Three independent methods were tried — gyro envelope
   autocorrelation, hand-path autocorrelation, and self-similarity with a checkerboard novelty
   kernel (Foote), the last giving interval coefficients of variation of 0.91–3.49, i.e. noise.
   Real factory work is not cleanly periodic.

**Why the gyroscope matters.** A raw "the hand jumped" count is indefensible, because a head turn
moves the whole image. Predicting the image shift from the calibrated gyro (`f·Δθ`, f ≈ 226 px at
640 px wide) and subtracting it splits the events into **camera 7.9% / tracker failure 41.9% /
genuine fast motion 50.2%**. The release ships an axis matrix, bias and time offset for 9 cameras
and states its own accuracy honestly (~5–7 px RMS, 5 "good", 4 "fair", 1 discarded); applying it
raised hand-path autocorrelation from 0.23 to 0.53–0.66 on the clips where it worked.

## Two findings that came from checking the tracker against the footage

Adding a Footage layer — the real clip behind the trails, with the 21-point skeleton drawn at
the playhead — turned the plate from a picture into something checkable. Two data-quality
problems surfaced immediately that no aggregate statistic had shown:

**1. In some trades the tracked hand is not the wearer's.** On a head-mounted downward camera
the wearer's forearms enter from the bottom of the frame, so wrist→fingertip must point away
from the bottom edge. Measuring how often it does not gives a 0–95% spread across trades, with a
median of 2.8%. Two trades are outliers, and frame inspection shows two different causes:

  - **register-ring-binding, 88% across all 9 clips.** The tracker is following a *second worker*
    standing across the workbench facing the wearer, and fitting that person's hands correctly.
    It is not failing; it is tracking the wrong person. That trade's hand data is unusable for
    imitation learning however clean it looks.
  - **bottle-cleaning, 50%.** The wearer's own hands are in frame but in blue rubber gloves. The
    detector misses them entirely and fits a hand to the exposed bare forearm instead.
    **Gloves defeat hand tracking** — a concrete constraint on which trades can be captured this way.

**2. Hand position is reliable; finger articulation is not.** Wrists and overall hand position
land correctly under inspection. Finger pose often does not — fingers are drawn splayed where the
real hand is curled around a workpiece. **No metric in this project validates finger-level pose,
and none of the metrics use grip shape**; every one is built from hand position.

A failed attempt is worth recording because it is a trap: we first tried to score articulation by
bone-length constancy, reasoning that a real hand has fixed bones. It ranks the *worst* clip best
(clip_djubridoxc7gg, CV 0.172, the one with visibly splayed fingers over a pinch grip). A detector
that falls back on a canonical hand template is extremely *stable*, so stability rewards exactly
the failure mode it was meant to catch. The number is retained as **skeleton stability**, which is
what it measures, and is not presented as reliability.

Also corrected in passing: I claimed from a browser screenshot that the detector was producing
anatomically flipped hands. The data refutes it — for that clip the wrist sits at y=0.484 and the
index tip at y=0.290, so the fingers point up, and the flip rate is 0.1%. I had misread the fan
direction in a small overlay. The verification script `bench/verify_align.py` exists because of it.

## Limitations, failures, unfinished work

- **The cycle-alignment design failed.** The project began as "stack 60 repetitions of one
  operation and show that no two are alike." Three methods found no reliable periodicity, so that
  centrepiece was cut. It is now reported as finding #4 rather than hidden.
- **Sonification failed and was cut.** I tried to reconstruct factory sound from the 200 Hz
  inertial signal, since the release has no audio track. The high band is empty: 40–95 Hz holds
  0.00–0.03% of gyro energy, 10⁵–10⁶× below 1–3 Hz. The GoPro-class IMU is internally low-passed
  and GPMF timestamps are reconstructed per ~1 s packet. There is no machine sound to recover.
  A first attempt "worked" only because I band-passed above 1.5 Hz and was really measuring human
  motion — the control test (machine trades 60.8% vs hand trades 59.2%) exposed it.
- **My first machine-coupling interpretation was wrong.** I expected 5–15 Hz to mean "a machine is
  running". It does not: CNC (#40) and injection moulding (#48) rank low. It means *the worker's
  body is transmitting a vibrating process*. Corrected after checking video at both extremes.
- **Everything is image-space.** MediaPipe world landmarks give hand *shape* with origin at the
  hand, not metric wrist translation, and monocular metric depth is not temporally consistent. No
  distance is claimed in centimetres.
- **Coverage is partial.** Metrics currently cover the clips whose landmarks finished extracting;
  the ledger states the count. Calibration exists for 200/424 clips — the rest use the fleet-median
  focal length and are labelled `fleet-median focal` in the UI. All clips are egocentric, so there
  is no second viewpoint to validate any of this against.
- **Plate brightness is not comparable between plates** (per-plate auto-exposure). Compare numbers.
- **Not attempted:** the SO-101 arm. Solo with ~24 h, an assembled-but-never-driven arm, a
  documented 50-episode floor for a working policy and no zero-shot VLA for a 5-DoF arm, this
  would have consumed the entire budget for no Visualization credit.

## A hardware failure worth recording

The supplied USB flash drive **left the USB bus entirely** (device absent from `diskutil`, not
merely unmounted) **five times** under sustained sequential read, at ~129 MB/s. `pull.py` throttles
reads, checkpoints per file, verifies size against the published manifest, and waits for remount,
so ingest survived every drop. All analysis and the demo run from the internal SSD with the drive
unplugged.

## External code, models, data, assets

MediaPipe Hand Landmarker (Apache-2.0, pretrained) · NumPy · SciPy · OpenCV · Zilla Slab and IBM
Plex (OFL) · World Context hackathon release under its `TERMS_OF_USE.md`. No clip pixels are
reproduced in the deliverable — only derived trajectories and aggregate measurements.
