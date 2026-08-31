# Research 2 — What makes a data artifact about labor LAND

## THE SPINE (the thesis almost no hackathon team will find)
**This footage was not made to be looked at.** Egocentric video + IMU of skilled work exists to
train machines to do that work. That is precisely Harun Farocki's **operational image**: "images
without a social goal, not for edification, not for reflection"
(Eye/Machine, 2000-03, harunfarocki.de/installations/2000s/2000/eye-machine.html).

The defensible move: **take an operational corpus and force it to be contemplative** — and note
that the *same instrument* that once extracted efficiency from workers (Gilbreth, 1913) now
extracts *policy* from them. Original, and it lands, because the viewer feels implicated.

Reinforced by our data: ~25 of 50 tasks are garment work. The garment industry is the archetypal
site of time-and-motion study. Frank & Lillian Gilbreth's method was invented on exactly this
kind of bench work.

## THE HISTORICAL HOOK: Gilbreth cyclegraph / chronocyclegraph (1912-17)
Lamps strapped to the worker's fingers, long exposure, luminous trails on a **gridded black
ground**. The *chrono*cyclegraph **interrupted the light so dashes encoded velocity — dash spacing
= speed**. They then bent **wire sculptures** matching the light trail so apprentices could
physically feel the "one best way."
- https://dataphys.org/list/wire-models-of-factory-worker-movements/
- https://we-make-money-not-art.com/the_chronocyclegraph/
- https://issues.org/tracing-roots-motion-capture-gilbreth/
- MIT chapter: https://web.mit.edu/allanmc/www/TheGilbreths.pdf
- Critical reading: Elizabeth Stephens, *Efficiency and the Productive Body*, Body & Society 2024,
  https://journals.sagepub.com/doi/10.1177/1357034X241262176 — the Gilbreths' images made the
  worker's body legible **as a machine**.
- The **18 therbligs**: search, find, select, grasp, hold, transport loaded, transport empty,
  position, pre-position, assemble, disassemble, use, release load, inspect, plan, unavoidable
  delay, avoidable delay, rest. **Usable as a color key.**

=> "It's a 1913 visualization language that maps 1:1 onto modern hand landmarks."
This is the highest-value historical hook in scope.

## Canon — the exact formal move to steal from each
- **Marey** (chronophotography, "la méthode graphique"): the radical step was *reducing the body to
  points and lines* (black suit, white strips) so overlapping exposures stayed legible.
  **STEAL: abstract before you accumulate. Raw frame-stacking is mud; keypoint-stacking is a diagram.**
- **Muybridge**: the grid. Time as a *typographic layout* problem — indexed, numbered, comparable.
- **Farocki, *Workers Leaving the Factory* (1995)**: **the supercut as taxonomy** — one gesture
  across a century of cinema, proving the camera was always at the factory gate and never inside.
  Plus *soft montage* (two screens arguing with each other).
  **STEAL: cluster the corpus by GESTURE, not by trade, and play the cluster simultaneously.**
- **Sekula, *Fish Story*** (105 photos + 26 texts, 9 chapters): refuses beautification AND
  victimization; insists captions and economics are part of the artwork.
  **STEAL: long-form text next to the image at EQUAL WEIGHT. The most common failure of data art
  about labor is that it has no words in it.**
- **Akerman, *Jeanne Dielman***: real-time duration as politics; the whole gesture, uncut.
  **STEAL: one element must refuse compression — one un-sped, un-cut task, start to finish.**
- **Burtynsky/Baichwal, *Manufactured Landscapes***: 8-min lateral tracking shot, then cut to the
  still of the same room. **STEAL: motion -> freeze. Earn a still image by traveling to it.**
- **Steyerl, *How Not to Be Seen***: resolution targets, calibration charts; machine-readability as
  content. **STEAL: show the bounding boxes, confidence scores, dropped frames. The apparatus IS
  the subject.** (We have real calibration data + a real IMU dropout to show.)
- **Josh Begley** (*Best of Luck with the Wall*, 200k satellite tiles; *Prison Map*, 4,916
  facilities): **exhaustive enumeration, deadpan presentation.** Clinical surface, emotional
  subtext. "All of them, in order" is legitimate and very cheap.

## Verified ffmpeg temporal ops (argument ranges checked)
- `tmix=frames=N:weights="..."` — true frame averaging, **N up to 1024**. Long-exposure video.
- `tblend=all_mode=lighten|difference|grainextract` — **`lighten` keeps the brightest pixel =
  Gilbreth light trail**; `difference`/`grainextract` = frame-difference energy.
- `tmedian=radius=R:percentile=p` — radius up to 127. **percentile 0.5 removes the worker and
  leaves the empty workshop**; 0.99 keeps only the anomaly. Cheapest "that's an idea" filter here.
- `tile=layout=WxH:margin=:padding=` — Muybridge grid out of the box. Also `xstack`, `mix`
  (up to 32767 inputs), `deflicker`, `minterpolate=mi_mode=mci`.
- Slit-scan: http://oioiiooixiii.blogspot.com/2017/11/ffmpeg-temporal-slice-stacking-effect.html ·
  https://github.com/zzkt/slitscan · https://cnrlwlss.github.io/Slitscan/
- Movie barcodes: https://github.com/Wazzabeee/movie-barcodes (k-means or mean color per frame).
- Datamoshing: only justified if the point is "**P-frame motion vectors are already a model of
  labor / free optical flow**". Otherwise reads as a 2010 music video.

## Motion extraction notes
- **MediaPipe Hand Landmarker** — 21 3D landmarks/hand, fast enough for hundreds of hours if
  subsampled. https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python
- Optical flow: OpenCV Farneback (cheap, dense, CPU) vs torchvision RAFT (`raft_large`/`raft_small`,
  dims divisible by 8, inputs in [-1,1]).
  **DO NOT use `flow_to_image`'s rainbow wheel — ugliest cliché in the space.** Integrate flow
  into trails instead.
- Depth: **Video Depth Anything** for temporal consistency (Depth Anything V2 alone flickers).
- **4DGaussians / gsplat: budget 2 days minimum and it usually looks like fog. Time sink.**
- Web: three.js (`Points`/`InstancedMesh`/custom trail shader), deck.gl for GPU scatter of millions
  of trajectory points, Observable Plot for small multiples.

## Interactive craft to study
- **Living Archive, Studio Wayne McGregor x Google Arts & Culture** — closest existing precedent:
  ~500k moments of movement from 25 years of archive, skeletonized, embedded, **UMAP'd into a
  browsable similarity space**, then used generatively.
  https://experiments.withgoogle.com/living-archive-wayne-mcgregor
  **Lesson: archive-as-latent-space works when a practitioner uses it as a TOOL, not as a screensaver.**
- **Bird Sounds** (Kyle McDonald/Manny Tan) — t-SNE of thousands of clips; **the interaction IS the
  design: hover = instant playback, zero latency.** https://experiments.withgoogle.com/bird-sounds
- **NYT *The Fine Line: Simone Biles*** — annotated slow-mo; **the annotation teaches you to see.**
  Nothing lands harder than a caption telling you what to look at in a gesture you'd otherwise skim.
- **The Pudding** — one idea, one interaction, ruthless word economy.
  https://pudding.cool/process/how-to-make-dope-shit-part-3/

### THE ANADOL TEST (the critical diagnostic)
Jerry Saltz on *Unsupervised*: "a massive techno lava lamp," "an average of averages."
https://www.e-flux.com/criticism/527236/refik-anadol-s-unsupervised
**The question a judge will ask, consciously or not: *could this piece have been made with any
other dataset?* If yes, it's spectacle.**
Contrast Memo Akten's *Learning to See*, which survives because the machine's **misreadings** are
the content.

## Sonification, done honestly
*The Sonification Handbook* ch.15 (parameter mapping) / ch.16 (model-based):
https://sonification.de/handbook/download/TheSonificationHandbook-chapter15.pdf
Named pitfall: designers convince themselves a variation is "clearly audible and informative" when
it isn't salient to naive listeners. Model-based sonification (data excites a physical resonator)
beats parameter mapping for embodied data — **a hammer strike should *strike something*, not
modulate a filter cutoff.**
Tools: Strudel (https://strudel.cc/ — TidalCycles in browser, fastest path to *rhythmic*
sonification, which is what manual labor actually is), Tone.js, librosa for analysis.
IMU precedent: Françoise & Bevilacqua, *Motion-Sound Mapping through Interaction*, ACM TiiS.

**NOTE FOR OUR DATASET: there is NO audio track.** So all audio-analysis ideas (CLAP, librosa
onset detection on sound, EPIC-SOUNDS) are dead. **But IMU-jerk onset detection still works** —
and is arguably better, because it's a genuine derived signal rather than a given one.

**The honest use:** don't sonify hand height to pitch. Onset-detect **tool strikes from IMU jerk**,
then show that an expert's inter-onset intervals have a tight, low-variance distribution.
You can *hear* expertise as metronomic stability. **That's a finding, not decoration.**

## Look and feel — concrete direction
Register: **engineering report + archival print, not gallery immersion.** Black/near-black ground
(Gilbreth's plates), ONE accent, everything else greyscale, and **visible measurement furniture**
(rules, tick marks, frame numbers, timecodes, subject IDs).

Type: **GT Pressura** (Grilli Type; inspired by ink spread on stamped shipping crates — literally
an industrial-labor typeface) or free substitutes that don't look cheap: **JetBrains Mono**,
**IBM Plex Mono/Sans**, Space Mono (display only). Real body copy gets a real serif at 60-70ch.

```css
:root{
  --ink:#e8e6e1; --ground:#0b0b0c; --grid:#1c1d20;
  --dim:#7d7f85; --hot:#ff4d1c;   /* one accent: incandescent, Gilbreth lamp */
  --cool:#5ad1e6;                  /* optional second, "machine" layer only */
  --mono:"GT Pressura Mono","JetBrains Mono",ui-monospace,monospace;
  --text:"Source Serif 4",Georgia,serif;
}
body{background:var(--ground);color:var(--ink);font:400 16px/1.55 var(--text);}
.label{font:500 11px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;
  color:var(--dim);font-variant-numeric:tabular-nums;}
.grain{position:fixed;inset:0;pointer-events:none;opacity:.045;
  background-image:url(noise.png);mix-blend-mode:screen;}
```
Trails: additive blending, 1px lines, **opacity <= 0.06 per stroke so density IS the value**.
**Never a rainbow ramp** — single-hue luminance ramp (`#1a0500 -> #ff4d1c -> #ffd9c9`).
Grain + a 2-4px vignette buys 30% of the "archival" read for 20 minutes of work.

## Eight concepts, with costs
1. **CHRONOCYCLEGRAPH 2026** (10-14h) — hand landmarks over N minutes as **dashed light trails on
   black, dash spacing = velocity**, exactly as 1913. One plate per trade, numbered archival
   series, therblig color key. *Claim: the instrument invented to prove workers were inefficient
   machines now proves the opposite — every expert trail is a signature no "one best way"
   contains.* **Highest originality-to-risk ratio in the list.**
2. **THE EMPTY WORKSHOP** (3-5h) — `tmedian=percentile=0.5` removes the worker, leaving the room;
   the complement (top 1%) renders only the worker. Diptych per trade. *Claim: the workplace is
   the negative of a body; labor is what the median erases.* Nearly free, genuine idea.
3. **PROOF OF SKILL (sonic)** (10-16h) — IMU jerk -> tool-strike onsets -> inter-onset interval
   distributions; expert vs novice as audio + live histogram. *Claim: expertise is audible as
   timing variance, not speed.* **The one that can produce a real finding.**
4. **GESTURE ATLAS** (16-24h) — embed clips -> UMAP -> Bird-Sounds hover-to-play map where clusters
   cut ACROSS trades. *Claim: skill has a shared grammar; the taxonomy of jobs is not the taxonomy
   of gestures.* Fails if you don't force a *surprising specific pair* into the copy.
5. **FIVE HOURS, ONE HAND** (6-8h) — one uncut task at real time, beside its cumulative trail
   growing + a counter of hand distance travelled in metres + a live therblig ticker.
6. **OPERATIONAL / NOT** (8-12h) — two synced panels of the same second: left = what the model sees
   (boxes, keypoints, flow, confidence, dropped frames); right = the plain frame with a caption.
   Farocki soft montage + Steyerl calibration aesthetic + Sekula's insistence on text.
7. **HEAD/HAND SLIT-SCAN LEDGER** (8-10h) — slit-scan a whole shift into one very wide print-like
   image + IMU strip chart underneath as a Marey graph, annotated with task boundaries.
   *Claim: a day of work has a legible waveform — the breaks, the fatigue drift, the rhythm.*
   Fails without annotations.
8. **THE HAND THAT ISN'T THERE** (14-20h) — depth -> point cloud, flow-gated to keep only *moving*
   points. **Highest visual payoff, highest "pretty but empty" risk.**

**Researcher's suggested combination: #1 hero + #2 cheap gut-punch + #3 audio proof + #6 framing.**

**In every concept: name the trade, state the duration, write two sentences of real prose.**
The Sekula test — does the piece survive without its images? — is what most data art fails.
