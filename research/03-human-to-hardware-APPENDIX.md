# Research 3 — Human video -> SO-101 (APPENDIX: out of scope for this build)

Kept because it (a) justifies the decision to skip the arm and (b) contains facts that matter to
the visualization work anyway.

## Why we are NOT doing the arm (decision evidence)
- LeRobot 0.6.1 setup chain alone: `lerobot-find-port`, `lerobot-setup-motors`,
  `lerobot-calibrate`, then teleop. Bare `pip install lerobot` **can neither record nor train** —
  extras mandatory: `pip install 'lerobot[core_scripts,training,feetech,kinematics]'`.
- Documented failure surface for a first-time SO-101 in <24h: TorchCodec/ffmpeg backend roulette,
  CUDA wheel/driver mismatch (silent CPU fallback), dataset v2.x-vs-v3.0 format split,
  calibration lost on power cycle and **not reproducing joint mid-ranges on recalibration**,
  identical USB camera paths disconnecting every ~5 episodes, and gripper STS3215 servos
  **burned out** by over-tight teleop grasps.
- Data floor for a *working* policy: "25 episodes was not enough; **50 is the floor**."
  72 eps -> 60% in-distribution / 10% OOD. 150 eps -> 90% / 75%. ACT (52M) ~4 h on an RTX 3080.
- **No VLA drives a 5-DoF SO-101 zero-shot.** Every published SO-101 result is fine-tuned.
- Solo, 24 h, no leader-arm experience => this consumes the whole budget for zero Visualization
  rubric points. Judges explicitly warn against hardware as a substitute for an idea.

## Facts that DO transfer to the visualization work
- **MediaPipe `world_landmarks` are metric HAND SHAPE with origin at the hand centroid — there is
  NO metric wrist translation.** WiLoR/HaMeR give camera-relative, **non-metric** MANO.
  MASt3R-SLAM is up-to-scale by construction (Sim(3)). Monocular metric depth is per-frame
  temporally inconsistent => **RED for trajectories.**
  => **Any claim we make about hand motion must be in image space or angular units, never metres.**
  (Kills the "hand travelled N metres" counter idea unless we caveat it hard.)
- **Never double-integrate IMU for position.** Use it for **gravity-aligned attitude only**
  (Madgwick / complementary filter). Confirms: gyro -> rotation good, accel -> position never.
- **Work in relative / per-episode-anchored deltas** (UMI's argument, arXiv 2402.10329) so the
  scale problem stays local and small instead of global.
- **Realistic hand-pipeline rate cited: ~5 FPS / 213 ms per frame** for a full RealSense+IK
  pipeline (arXiv 2603.11383). Our own measurement of bare MediaPipe on M2 CPU was far faster
  (see BENCH notes) — the 5 FPS figure includes deprojection and IK we don't need.
- **Vision-Based Hand Shadowing** (arXiv 2603.11383, github.com/chichonnade/Vision-Based-Hand-Shadowing)
  is the closest published SO-ARM101 hand-teleop result: **86.7% +/- 4.2% tabletop, zero training
  data, but 9.3% in-the-wild** (hand occlusion), mean position error 36.4 mm, orientation error
  163 deg. Their gripper rule: **thumb/index angular separation -> gripper angle.**
  Honest in-the-wild number is a useful citation about how hard ego hand data is.
- Gripper retargeting is trivially cheap: dex-retargeting's `panda_gripper.yml` is literally
  thumb-tip<->index-tip distance -> one joint, `scaling_factor: 1.5`, `low_pass_alpha: 0.2`.
- **STRAP** (github.com/WEIRDLabUW/STRAP) — DINOv2 embeddings + **subsequence-DTW retrieval of
  sub-trajectories**, CPU-cheap, no training. **HAND** (arXiv 2505.20455) retrieves from a human
  hand path, "task adaptation in under 4 minutes, no camera calibration, no hand pose estimation."
  => The **subsequence-DTW-over-embeddings retrieval pattern is directly reusable for a
  visualization** (find every recurrence of a gesture in the corpus).
- **VRB / Affordances from Human Videos** (github.com/shikharbahl/vrb) — pretrained checkpoint,
  `python demo.py --image x.jpeg --model_path ...` -> **contact heatmap + post-contact trajectory
  from ONE RGB image.** Tiny ResNet, works today. Cheapest human-video-derived visual overlay
  available if we want an "affordance" layer.
- **HaWoR** (arXiv 2501.02973) is the right method for world-space wrist but pins PyTorch 1.13 /
  CUDA 11.7, needs masked-DROID-SLAM compiled from source, Metric3D weights and a MANO account.
  **Do not put on any critical path.**
- MANO requires manual account registration — a hidden half-day for HaMeR/HaWoR/Phantom.
- **Sim fallback if the arm ever returns:** github.com/aalmuzairee/squint — 8 SO-101 ManiSkill3
  tasks, visual SAC, real deploy scripts, ~2 min reach / 15 min full run on a 3080. Use
  `mujoco_menagerie/robotstudio_so101`, NOT TheRobotStudio's XMLs.
- Measured SO-101 reach from `so101_new_calib.urdf`: max base->TCP **546 mm**, max horizontal
  **479 mm** (not the 300 mm often quoted). `gripper_frame_joint` carries `rpy="0 3.14159 0"` —
  TCP frame flipped 180 deg about Y. Stock gripper is a **single revolute jaw, not parallel.**

## If the arm ever comes back (ranked, impressiveness / risk)
1. Human-video EE trajectory library + STRAP-style retrieval -> LeRobot `EEBoundsAndSafety` ->
   `InverseKinematicsEEToJoints` with `orientation_weight=0.01` (documented soft-orientation
   solution for 5-DoF SO-101). No training. The arm's motion IS the human's motion, rescaled.
2. Cotrain ACT on human pseudo-action frames + ~50 teleop episodes; ablate and report the delta
   (arXiv 2606.06627 reports +29.7% absolute in the low-robot-data regime).
3. VRB affordance prior -> scripted grasp (~2 h, zero training). Build as fallback regardless.
4. Human data as *evaluator*: score robot rollouts against the human wrist-velocity/jerk
   distribution. Cheap, novel, genuinely uses hundreds of hours.
