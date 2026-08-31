# DIGITS

**Fingers, and numbers.**

> Thirty-five hours of industrial hand work were recorded so that machines could learn to do it.
> This measures how much of it is actually legible to a machine — and the plates are the
> measurement, not a picture of it.

Built at the Berkeley Robotics Hackathon on the World Context hackathon release
(`WORLD_CONTEXT_HACKATHON_V3_PUBLIC` 3.1.1 — 50 industrial trades, 424 clips, 35.3 h of
egocentric video, 424 IMU sidecars at ~200 Hz).

See **[BUILD_CARD.md](BUILD_CARD.md)** for what existed beforehand, what was added, the central
claim with evidence, and the failures.

## Run it

```sh
uv venv --python 3.12 .venv
VIRTUAL_ENV=$PWD/.venv uv pip install "mediapipe==0.10.21" opencv-python-headless scipy numpy
.venv/bin/python -m http.server 8899 --directory app
# open http://127.0.0.1:8899/
```

The page reads only `app/data/metrics.json` and `app/plates/*.png`. **It needs no network, no
GPU, and not the flash drive.**

## Rebuild the derived data

```sh
.venv/bin/python pull.py 1                       # IMU + thumbnails + previews (~1.7 GB)
.venv/bin/python pull_subset.py                  # full clips for six repetitive trades
.venv/bin/python pull_breadth.py                 # one clip for every remaining trade
for s in 0 1 2 3; do .venv/bin/python -u extract_landmarks.py $s 4 & done   # ~4 min/clip
.venv/bin/python build_metrics.py                # -> app/data/metrics.json
.venv/bin/python render_all_plates.py            # -> app/plates/*.png
```

Every step is idempotent and resumable.

## What it measures

| Metric | Meaning |
|---|---|
| **Hands visible** | share of sampled frames with a hand detected at all |
| **Trajectory breaks** | implausible hand jumps per *visible* minute, after subtracting the image shift predicted by the calibrated gyroscope |
| **Body-borne vibration** | share of head-sensor rotational energy at 5–15 Hz — whether the worker's own body transmits a running process |
| **Hand workspace** | area of the 1σ covariance ellipse of hand position, as % of frame |
| **Cycle strength** | best repeat correlation in the hand path, 1.5–45 s. **Every clip measured is below 0.5** |

## The core idea

A raw count of "the hand jumped a long way" is indefensible on a head-mounted camera, because a
head turn moves the whole image. The release ships a gyroscope-to-camera axis matrix, bias, and
time offset for 9 of its 36 cameras. Using it to predict the image shift (`f·Δθ`) and subtracting
it splits jump events into three named causes:

```
camera motion   7.9%      the head turned
tracker failure 41.9%     the detector lost the hand and re-acquired it elsewhere
genuine motion  50.2%     a real fast reach
```

Only the middle one is a data-quality defect, and it is the one the audit reports.

## Layout

```
wcforge/imu.py        calibrated IMU, gravity-aligned attitude, band energy
wcforge/jumps.py      gyro-disambiguated jump classification
wcforge/metrics.py    the five metrics + visibility ribbon
render_plate.py       plate renderer (additive accumulation, auto-exposure)
app/                  the instrument
notes/                measured findings, benchmarks, ingest logs
research/             literature review that shaped the design
```

## Terms

The dataset is used under its own `TERMS_OF_USE.md`. No clip pixels are reproduced here — only
derived trajectories and aggregate measurements. **Please do not attempt to identify, track, or
profile anyone recorded in this footage.**
