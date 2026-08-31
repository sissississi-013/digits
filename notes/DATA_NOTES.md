# World Context Data — verified facts (measured, not assumed)

Package: `WORLD_CONTEXT_HACKATHON_V3_PUBLIC` v3.1.1, schema 2.0.0, released 2026-08-29.
Mount: `/Volumes/WC14/WORLD_CONTEXT_EXPLORER_V3` (exFAT, 115 GiB volume, 91 GiB used, 24 GiB free).

## Scale
| thing | value |
|---|---|
| tasks | 50 |
| clips | 424 (~300.0 s each) |
| total video | 35.3 h, 89 GB on disk (~95.5 GB stated) |
| video | H.264 High, 1920x1080, 29.97 fps, ~6 Mbps, yuvj420p full range, **no audio** |
| UI previews | 300 clips, 640x360, ~8 s, faststart (`ui-previews/`) |
| thumbnails | 424 JPGs (69 MB total) |
| IMU | 424 JSON sidecars, 1.4 GB total, ~201.6 Hz, accel (m/s^2) + gyro (rad/s) |
| IMU samples/clip | ~60,474 |

## Task mix (important for framing)
~25 of 50 tasks are **garment/apparel** work (stitching, folding, hemming, bartacking, labeling,
packing, ironing). The rest is light industrial metalwork and machine operation
(lathe, milling, CNC, drilling, grinding, axle shaft cutting, oil seal pressing),
plus bottle/filter/notebook assembly and plaster ceiling tile.
This is **garment-factory and machine-shop labor**, 6-9 clips per task, 30-45 min per task.

## Clip metadata (meta/clips.jsonl) — per-clip fields worth using
`clip_id, sequence_id, independent_repetition_id, canonical_task_id, task_clip_index,
sequence_clip_index/count, sequence_start_s/end_s, collection_group_id, camera_id, viewpoint,
duration_s, frames, fps, relative_path, thumbnail_path, imu_path, imu_rate_hz, imu_samples,
quality_status, quality_flags, is_contiguous_with_previous/next, calibration_status,
content_flags`

- 241 opaque sequences, 137 independent repetition groups, 36 camera ids, 6 collection groups.
- `is_contiguous_with_*` + `sequence_start_s` let you stitch clips back into longer continuous
  recordings — several tasks form 6-9 x 5 min = up to 45 min of continuous work.
- Split on `independent_repetition_id` (or `sequence_id`) — never randomly on clips.

## IMU sidecar schema (`world-context-imu-public-2`)
`t` (clip-relative seconds, gyro-native timestamps reconstructed from GPMF packets),
`accl` [n][3], `gyro` [n][3], `units`, `axes` ("camera-native axis order; not reoriented"),
`coordinate_frame` = `camera_native_unreoriented`, `time_origin` = `clip_start`,
`sampling` (gyro verbatim; accel linearly interpolated onto gyro grid), `quality_flags`, `stats`.
Known gap: `clip_niryrodh42oqs` has IMU only for first ~57 s of 300 s.

## Camera calibration (`meta/calibration.jsonl`) — THE UNDER-USED ASSET
9 of 36 cameras have records. GoPro-class fisheye:
- `intrinsics`: `opencv_fisheye_kannala_brandt`, fx/fy/cx/cy + 4 k coeffs, **~145 deg horizontal FOV**.
- `gyro`: 3x3 axis map `M` (gyro -> camera frame), `bias_dps`, `time_offset_ms` (~5.9 ms).
  Note: "applies_to: raw stored gyro samples minus bias_dps; never apply the GPMF ORIN remap first".
- quality: 5 cameras "good", 4 "fair", 1 discarded (clips marked `uncalibrated`). RMS ~5-7 px.
- NOT calibrated: camera-to-IMU translation, rolling shutter, accel bias, metric scale.

=> With M, bias and time offset we can integrate gyro into **metrically meaningful head/camera
rotation** in the camera frame at 200 Hz for every clip of those 9 cameras, and undistort frames
properly. This is real, calibrated 3-DoF head motion for hours of skilled work, essentially free
(no GPU). Rotation only — no translation, no scale.

## What already ships in the package (must be disclosed as pre-existing)
- `app/` — a **compiled Svelte offline explorer** (2.5 MB, dark theme, DM Sans + Monofonto).
  Has Explore / Wall / Task views; Wall plays the 300 8-second previews as an ambient grid.
  So "a grid of playing video tiles" and "a task browser" ALREADY EXIST. Do not rebuild them.
- `worldcontext/` — Python package: `Dataset.open()`, `clip.frame(t)`, `clip.imu(start,end)`,
  `clip.preview`, `data.select(...)`, `selection.windows(seconds, stride_s)`, `.split(by=...)`,
  `write_lock()`, `export_metadata()` (json/jsonl/csv/parquet). Lazy decode, no duplication.
- `launch/serve.py|serve.js` — localhost static server with byte-range support (port 8765+).
- `examples/` — inspect_dataset.py, export_metadata.py, make_split.py, use_calibration.py.
- Python 3.12 pinned via uv; extras: `tables` (parquet), `torch` (PyTorch 2.11).

## Hardware reality (this laptop)
- **Apple M2, 8 cores (4P+4E), 16 GB unified memory. No NVIDIA GPU.** MPS only.
- Internal disk: 926 GiB volume, **79 GiB free** -> cannot hold the 89 GB of video.
- Tooling present: ffmpeg 8.0.1, node v25.0.0, uv 0.9.5, python3.14 (project pins 3.12).
- No SO-101 serial device currently attached (`/dev/cu.*` shows only Bluetooth audio).

## Measured throughput (before the drive dropped)
- Raw sequential read off WC14: **~129 MB/s**.
- `ffmpeg` decode of a full 300 s 1080p clip at `fps=1, scale=384`: **16.6 s** (~18x realtime).
  => A full-corpus 1 fps pass over 424 clips is roughly 2 hours single-threaded, less in parallel,
  but it is I/O bound at ~89 GB / 129 MB/s = ~12 min of pure reading minimum.

## CRITICAL RISK: the drive self-ejected
During a sustained 400 MB read benchmark the volume disappeared **and the physical device left
the bus** (`disk10` absent from `diskutil list`, not merely unmounted). Requires physical reseat.
Implications for the design:
1. Any plan that streams 89 GB off this drive repeatedly is fragile.
2. Do **one** resilient, resumable ingest pass that writes small derived artifacts to the
   internal SSD, then never touch the drive again during the demo.
3. Ingest must checkpoint per clip and survive a mid-run disconnect.
4. The live demo must run entirely from internal-SSD artifacts, with the drive unplugged.
