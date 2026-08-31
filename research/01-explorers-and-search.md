# Research 1 — Egocentric corpus explorers, video search, segmentation, IMU indexing

## Reusable components (ranked, all install-in-an-afternoon)
1. **Apple Embedding Atlas** — MIT, `pip install embedding-atlas`, WebGPU renderer for millions of
   points, WASM UMAP, density contours, automatic cluster labeling, real-time NN search,
   cross-filtering, embeddable React/Svelte components + Jupyter widget.
   https://apple.github.io/embedding-atlas/ · https://github.com/apple/embedding-atlas
2. **Rerun** — Apache-2.0/MIT, `pip install rerun-sdk`. Synchronized multi-rate timeline
   (video + scalars + 3D + transforms), native AND WASM web viewer, programmatic Blueprints.
   Log video via `AssetVideo` + per-frame `VideoFrameReference` (streams the mp4, no frame dump).
   Gotchas: codec support differs native vs browser (test our H.264 in hour one); viewer slows
   with too many entities; `VideoFrameReference` incompatible with newer `VideoStream` archetype.
   https://rerun.io/docs/reference/video
3. **MLX embeddings + LanceDB** — on Apple Silicon prefer MLX over PyTorch-MPS.
   `mlx-embeddings` supports `mlx-community/siglip-so400m-patch14-384`.
   PyTorch-MPS reference point: ViT-B-16-SigLIP2-512 ~11 img/s on M1 Pro; SigLIP2 unusually slow
   on MPS. Budget: 1 fps + ~30 img/s batched => 1 h video ≈ 2 min embed; 35 h ≈ 70-120 min.
   https://github.com/Blaizzy/mlx-embeddings · https://www.lancedb.com/
4. **Lighthouse** — Apache-2.0, text→time-span moment retrieval, 8 models (Moment-DETR, QD-DETR,
   CG-DETR, UVCOM, TR-DETR, EaTR, TaskWeave, R2-Tuning), downloadable weights, Gradio demo,
   CPU/GPU inference API. https://github.com/line/lighthouse
5. **FiftyOne** — Apache-2.0, embeddings panel + lasso→filter + `compute_similarity()` + CLIP
   NL search. **Cliff:** frame-level fields live in MongoDB, blow past BSON limits on long video;
   frame queries do full collection scans (issue #1740). Model clips-as-samples, not frames.

Also: **EgoExo Forge** (rerun-io) = reference Rerun layout across ego datasets — steal the layout.
**LeRobot dataset visualizer** — its "flag anomalous episodes (low movement, jerky, outlier length)
and emit a ready-to-run CLI command" pattern is the most copyable idea in robotics viz.

## The ecosystem's actual state
Every existing ego-video browser is a **per-sequence previewer** (Aria Dataset Explorer, Ego4D
notebooks, VISOR-VIS, LeRobot viewer). **Nobody ships a good cross-corpus browser.**

## Segmentation on cut-free egocentric video
- Supervised TAD (**ActionFormer**, **TriDet** MIT w/ EPIC-KITCHENS checkpoints, **OpenTAD**)
  consumes pre-extracted features but the released weights expect specific SlowFast/I3D features —
  swapping in CLIP features means retraining. **CUDA only, no MPS path.**
- **Verdict: embedding change-point detection + optimal-transport temporal smoothing beats any
  pretrained TAD model installable in a day.** Cosine distance between adjacent windows,
  `ruptures` PELT, or a self-similarity matrix + Foote novelty kernel (music-structure trick).
- **TransNetV2 / shot-boundary nets are near-useless here** — tuned for cuts; ego video has none.
- Training-free recipe worth copying: frame × candidate-label similarity matrix from a VLM, then
  optimal transport with a temporal prior (open-vocab zero-shot action segmentation,
  arxiv.org/html/2602.21406).
- **Granularity prior: Ego-Exo4D keystep segments average ~11.95 s** (1088 takes, 87 h,
  76,057 segments, 289 classes). Use ~12 s as the natural step length.

## IMU / head motion literature (this is the leverage)
- **EgoDistill** (NeurIPS 2023) — reconstruct ego video features from head motion + sparse frames,
  **200x fewer GFLOPs**. IMU is a free proxy for visual dynamics between sampled frames.
- **"How You Move Your Head Tells What You Do"** (arxiv 2110.01680) — some action clips classified
  correctly from head motion **alone**.
- **Estimating visual attention from a head-mounted IMU** (ISWC 2015) — head IMU estimates
  temporal AND spatial visual attention during wearer-object interaction. This citation
  legitimizes "head motion as an attention/effort signal."
- **IMU2CLIP** — IMU projected into CLIP space; text→motion retrieval. CC-BY-NC, checkpoints not
  clearly published, needs Ego4D preprocessing. **Read the paper, don't plan on the repo.**
- **COMODO** — video→IMU cross-modal distillation so a tiny IMU encoder inherits video semantics.
- **Documented failure mode:** ego IMU is blind when the head is still and only the arms move —
  *extremely* common in bench/craft work. Plan for it: IMU gates coarse regimes; vision does fine
  detail. **But the blind spot is itself a signal — still head + moving hands = fine manipulation.**

## UI/UX patterns with real pedigree
- **Scented widgets** (Willett/Heer/Agrawala, InfoVis 2007) — embed viz *inside* controls;
  users made **up to 2x more unique discoveries**. Implication: the scrubber must BE a data display.
- **Video Digests** (Pavel et al.) — chapter hierarchy + text summary + representative keyframe.
- **Content-aware dynamic timeline** (UIST 2010) — non-uniform time axis stretching high-interest
  regions. Best-in-class for "hours in one screen."
- **UrbanClipAtlas** (CGF 2026, arxiv 2604.15225) — closest published system; clip→VLM caption→
  semantic index→knowledge graph→**grounded visual verification of the retrieval**.
- **Scribby** (arxiv 2606.14762) — timeline segments colored by cosine similarity to query;
  cheapest legible "semantic scrubbing" visual.
- **VisAug** — auto storyboard panels + zigzag compact timeline + threshold color coding.

## CLICHÉS TO AVOID (assume these all get built)
- CLIP frames + text box + ranked thumbnail list. **This is the default project.**
- A UMAP of frame embeddings colored by nothing meaningful, with hover thumbnails.
  Pretty screenshot, zero insight. If we build a map, clusters must be *nameable*.
- VLM-captions-everything → RAG chatbot over video. Slow, hallucinatory, unverifiable at scale.
- "AI coach" critiquing worker technique with no ground truth. Judges will ask how it was
  validated; also ethically off-key for labor footage.
- Loading data into a stock Rerun viewer and screenshotting it. Table stakes, not a project.
- Auto-highlight reel set to music. Lands for 20 s, then reads as a video editor.

## THREE UNDER-EXPLORED GAPS (the openings)
1. **Cross-video, cross-worker STEP ALIGNMENT as the primary UI object.** Nothing lets you say
   "show me all 46 instances of *this* step across 40 workers, time-warped onto a common axis,
   ranked by deviation." Ingredients all exist. Payoff = *skill made visible as variation*.
   Assessed by the researcher as **the strongest project shape found.**
2. **IMU as the cheap index over the whole corpus, video as the expensive detail view.** Every
   explorer indexes pixels. An explorer whose corpus-scale visual is an IMU-derived
   effort/rhythm/stillness texture — hundreds of hours legible in one screen, sub-second to
   compute — is clever and nobody's obvious project.
3. **Scented, semantically-dense timeline widgets for hours-long video.** 2007 paper shows 2x
   discovery gains; nobody applies it to video corpora. (Audio suggestion N/A — our dataset has
   **no audio track**, so the CLAP/tool-sound idea is dead on arrival here.)
