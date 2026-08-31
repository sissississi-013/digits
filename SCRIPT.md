# DIGITS — 3-minute live demo script

**Setup:** server running, browser on the bench with two plates loaded, drive unplugged.
Nothing here needs the network. Figures marked `[read it off the screen]` shift with the last
pipeline run — don't recite those from memory.

Spoken portion is ~450 words. At demo pace, with ~15s of silence while plates draw,
that is your 3 minutes. Resist adding to it.

---

## 0:00 — What this is (25s)

> This is DIGITS. Fingers, and numbers.
>
> These are hand trajectories — five minutes of a worker's hands at ten samples a second,
> accumulated as light. Brightness is density: a bright core is where the hands stayed.
> It's the technique the Gilbreths used in 1913, strapping lamps to factory workers'
> fingers to find "the one best way" to do a job.

*(let both plates finish drawing — ~12s, don't talk over the end of it)*

## 0:25 — The question (25s)

> Thirty-five hours of garment factories and machine shops, collected so machines could
> learn to do this work.
>
> So my question isn't what it looks like. It's **how much of it is legible to a machine at
> all.** That varies enormously between trades, nobody measures it, and it turns out you can.

## 0:50 — Same code, different data (30s)

> Identical code, identical sampling. Every difference you see is a difference in the data.
> One is a structure. One is noise.
>
> Underneath is the measurement. Hands visible runs from about **30% to 98%**
> `[read it off the screen]`. A trade at the bottom cannot give you hand trajectories no
> matter how many hours you record.

*(click a ledger row to swap a plate — show it's live)*

## 1:20 — Check it against reality (45s)

*(switch a plate to Footage)*

> The actual clip, with the tracker drawn on it. You can check every claim against the
> pixels. Two things fell out of this immediately.

*(load register-ring-binding)*

> **This trade is 88% somebody else's hands** — a second worker across the bench, facing the
> wearer. The tracker isn't failing; it's tracking the wrong person. Useless for imitation
> learning, and clean in every other metric.

*(load bottle-cleaning)*

> **Here the worker is wearing rubber gloves.** The detector can't see them, so it fits a
> hand to the bare forearm. Gloves defeat hand tracking.
>
> I found both by looking, not by computing. That's why this layer exists.

## 2:05 — Does any of it predict anything? (40s)

*(scroll to validation)*

> Cheap metrics are worth nothing unless they predict something expensive. So I trained one
> identical forecaster per trade — two seconds of hand motion in, position half a second later
> out — on an **equal training budget for every trade**, so this measures data quality, not
> quantity. Twenty seeds, fanned out on Modal.
>
> Skill is a stable property of the trade: between-trade spread is about **fifteen times** the
> seed noise `[read it off the screen]`.
>
> Bars crossing zero didn't pass. **Hands visible passes. Body-borne vibration passes** — and
> that turned out to be the best predictor of whether a trade yields a trainable dataset at
> all. I wouldn't have guessed it.

## 2:45 — The one that failed (25s)

*(point at Trajectory breaks)*

> This one failed. It uses the shipped gyroscope calibration to subtract head rotation and
> separate real hand motion from tracker error — the most technically interesting thing here.
> It does not predict learnability. Interval straight through zero.
>
> It's still on the page, labelled as failing. An audit's job isn't to look good. It's to say
> which of fifty trades is worth collecting more of — and that's only worth something if I
> also say where my own instrument is wrong.

---

# Q&A prep (2 minutes)

**"Isn't this just hand tracking?"**
Hand tracking is an off-the-shelf input — MediaPipe, pretrained, ten minutes of work. The
project is the audit and the validation: measuring per-trade learnability, then training models
to check whether the measurements predict anything. Nobody I could find does the second part.

**"How do I know your metrics mean what you say?"**
You don't have to take it on faith — that's the validation section, and one of my metrics fails
it. Two of them I verified by eye against the footage, and the verification script is in the
repo (`bench/verify_align.py`). I also got one thing wrong mid-build: I claimed from a screenshot
that the tracker was flipping hands, and the data refuted it — wrist at y=0.48, fingertip at
y=0.29, flip rate 0.1%. That script exists because of that mistake.

**"Why no robot arm?"** *(likely, since it's a robotics hackathon)*
Deliberate. Solo, 24 hours, an SO-101 that had never been driven. The documented floor for a
working policy is ~50 teleop episodes, there's no zero-shot VLA for a 5-DoF arm, and calibration
is known to be lost on power cycle. It would have eaten the whole budget for zero Visualization
credit. The research is archived in the repo if you want to see the costing.

**"Sample size?"**
Small and I say so. Fifty trades is fifty data points; the intervals are 10,000-sample bootstrap
and several of them are wide. That's why I report intervals rather than a bare correlation, and
why I don't claim the failing metrics are useless — only that they're unvalidated at this n.

**"What did the work-cycle idea turn into?"** *(if they read the build card)*
It was the original centrepiece — stack sixty repetitions of one operation and show no two are
alike. Three independent methods found no reliable periodicity: best autocorrelation across every
clip is about 0.3 `[read it off the screen]`. Real factory work isn't cleanly periodic. That's now finding number
four rather than a hidden failure.

**"What would you do next?"**
Two things. Report the coworker-contamination and glove findings back to World Context, because
they're cheap to fix at capture time and expensive to discover later. And add a second
independent hand detector, because agreement between two models is the only honest way to score
finger articulation — which is the one thing this project explicitly cannot validate.

**If a demo step breaks:** the static plates are still in the repo, the numbers are all in
`app/data/metrics.json` and `validity.json`, and every step is reproducible with `./run_all.sh`.
