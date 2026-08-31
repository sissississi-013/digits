# Measured on THIS machine (Apple M2, 8-core, 16 GB, macOS 25.2, no NVIDIA GPU)

## Environment that works
- `uv venv --python 3.12 /Users/sissi/wc-forge/.venv` -> Python 3.12.12 arm64. OK.
- ffmpeg 8.0.1, node v25.0.0, uv 0.9.5 already installed.

## MediaPipe: version matters
- **`mediapipe==1.0.1` is BROKEN on macOS arm64.** Hard crash in BOTH `RunningMode.IMAGE` and
  `RunningMode.VIDEO`:
  `F graph_service.h:139] Check failed: service_ Service is unavailable.`
  in `-[DrishtiMetalHelper initWithCalculatorContext:]` <- `TensorsToDetectionsCalculator::Open()`.
  i.e. the Metal GPU service is unavailable and it aborts instead of falling back.
- **`mediapipe==0.10.21` works.** PIN THIS.
- Model: `hand_landmarker.task` float16, 7.5 MB, from
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

## MediaPipe hand landmarker throughput (CPU/XNNPACK, num_hands=2)
| input | fps | ms/frame |
|---|---|---|
| 640x360 | **74.2** | 13.5 |
(Measured on synthetic noise, which forces the full detector every frame — i.e. a pessimistic
"no hand tracked" path. Real footage with a tracked hand is typically faster in VIDEO mode.)

**Budget implication:** at 10 fps sampling, one 300 s clip = 3000 frames ≈ **40 s**.
- 60-clip subset  -> ~40 min single-process; ~10 min across 4 workers.
- all 424 clips   -> ~4.7 h single-process; ~1.2 h across 4 workers.
So corpus-wide hand tracking IS affordable locally. No Modal needed for this.

**Gotcha:** `detect_for_video` requires **strictly monotonically increasing** timestamps in ms.
Reusing or repeating a timestamp raises `ValueError: Input timestamp must be monotonically
increasing.` Derive from frame index: `ts_ms = int(round(frame_idx * 1000 / sample_fps))`.

## Storage / IO (measured before the drive dropped)
- Sequential read off WC14 (exFAT USB): **~129 MB/s**.
- `ffmpeg -i clip.mp4 -vf fps=1,scale=384:-1 -f null -`: **16.6 s** for a full 300 s 1080p clip
  (~18x realtime). Decode, not IO, dominates at low sample rates.
- Whole corpus is 89 GB => **~12 min of pure sequential reading minimum** at 129 MB/s.

## THE HARDWARE RISK (reproduced once, unresolved)
Under a sustained ~400 MB read the WC14 volume vanished **and the physical device left the USB
bus** — `disk10` absent from `diskutil list`, not merely unmounted. Recovery requires a physical
reseat. As of this writing the drive has not come back.

**Design consequences (non-negotiable):**
1. One resilient, **resumable, per-clip-checkpointed** ingest pass. Never a second full pass.
2. All derived artifacts land on the internal SSD (79 GB free) and are small.
3. The live demo must run with the drive **unplugged**.
4. Copy the ~2.6 GB of cheap assets first (`meta/` 3.6 MB, `imu/` 1.4 GB, `thumbnails/` 69 MB,
   `ui-previews/` ~233 MB) before touching the 89 GB of 1080p video. Those alone unlock a lot.
