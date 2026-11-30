# Balance-Aware Dexterous Manipulation for a Bipedal Humanoid: Stability Regions Under Manipulation Loads

A MuJoCo study on the Unitree G1 humanoid with its Dex3-1 hands, both from MuJoCo Menagerie. It asks two questions:

1. When a standing biped manipulates a grasped object, how much do hand and object loads shrink its **COM position–velocity balance region**? That region is the set of COM states from which this controller regains balance with fixed foot contacts, i.e. without stepping.
2. Does a **margin-aware scheduler**, which slows the manipulation when the predicted balance margin gets small, reduce falls under pushes without breaking the manipulation task?

<p align="center">
  <img src="results/videos/task_closeup.gif" alt="Unitree G1 standing and turning a grasped orange box by -45 degrees in a palm-up grasp; full-body view on the left, close-up of the hand on the right" width="100%">
</p>
<p align="center"><sub>One unperturbed run of the manipulation task (s = 1, 0.5 kg box, −45° yaw in a palm-up grasp), shown 4× slower than real time. <a href="results/videos/task_closeup.mp4">MP4</a> · more clips under <a href="#videos">Videos</a>, plots under <a href="#figures">Figures</a>.</sub></p>

Every number in the results sections below, in `results/summary.json`, and in the plots is produced by code in this repository from actual runs. Tables marked *generated* are written by `experiments/summarize.py`. Configuration parameters live in `configs/`, and every result file carries a provenance block (git commit, package versions, seeds, config hash). `STATUS.md` records what is done and what is not, including every failed check and every user decision taken along the way.

## System

| component | implementation |
|---|---|
| robot | Unitree G1 29-DOF with Dex3-1 hands (`mujoco_menagerie`, entry `g1_with_hands`), position servos converted to torque motors with the original force limits (`src/model/build.py`) |
| scene | floor; table that collides only with the object, so a pushed robot cannot lean on it; free box object (configurable mass, size, friction) |
| balance controller | torque-level whole-body QP at 500 Hz (`src/control/wbc.py`): floating-base dynamics, 4-facet friction pyramids at the 8 foot contact points, torque limits, joint limits, a per-foot minimum normal force, and model-based joint-friction compensation. Tasks: CoM, pelvis and torso orientation, a 6-D hand pose relative to the pelvis, and posture. Measured hand–object contact wrench as a feedforward. Solved with ProxQP. |
| grasp | force-controlled Dex3-1 grasp (`src/manip/hand.py`): stiff thumb base and constant squeeze torques; palm-up carry |
| manipulation task | in-grasp reorientation by hand trajectory: a −45° yaw about vertical while moving from a near-body hold pose to an extended presentation pose. Min-jerk path in phase p, with ṗ = s / T_nom and time scaling s ∈ [s_min, 1]. This is **not** finger gaiting. |
| initial states | mink IK, with the body leaning through the legs and the arms fixed relative to the torso. Velocity follows the same IK posture family, minimally corrected so the feet are still and the CoM moves at v (`src/balance/init_state.py`, `src/balance/region.py`). |
| balance region | whole-body simulation over a (δ, v) grid per axis, followed by per-column edge bisection that keeps the recoverable end of each final bracket (a conservative estimate). No reduced-order model is used in the loop. A linear-inverted-pendulum (LIP) capture-point band is plotted for reference only. |
| margin | signed distance to the region boundary in normalised coordinates (δ/L, v/(ωL)), divided by the nominal no-load distance; combined over axes with min (`src/sched/margin.py`) |
| scheduler | every 20 ms, picks the largest measured speed level whose predicted margin, from the M4 region R(s, p) for the current task phase, is ≥ d_min; hysteresis applies before speeding up, and s is rate-limited |

## Method

### Recoverability (configs/region.yaml)
A COM state counts as recoverable if, within the horizon, the robot+object CoM comes to rest near its nominal position *and* none of the following occur: foot slip, foot lift or tilt, a fall, a QP failure, a joint-limit contact, or a robot–floor contact other than the feet. States the IK cannot realise are labelled `ik_infeasible`; they are reported and not simulated.

### Loads (configs/loads.yaml)
- (a) static object mass at the hold pose;
- (b) dynamic manipulation, where the task runs during the recovery at speed s from start phase p₀;
- (c) arm extension toward the maximum forward reach.

Each region is compared with the no-load region (neutral arms, no object) using the same controller, grid and rules.

### Evaluation (configs/eval.yaml)
Methods:
- **A**: s = 1, manipulation-agnostic;
- **B**: fixed slowdown s_B, tuned so B's mean completion time on calibration seeds matches C's;
- **C**: the margin-aware scheduler.

Pushes: a horizontal force on the torso for a fixed duration. Direction is random, onset is random during manipulation, and seeds are paired across methods.

Metrics:
- fall (pelvis drop, torso tilt or foot lift thresholds);
- task success (completed, no fall, no drop, and object orientation error within tolerance);
- minimum margin and peak torque;
- mechanical energy ∫Σ|τ·q̇|dt and completion time.

Statistics are Wilson 95% intervals for rates and a paired bootstrap (10k resamples) for differences. Impulse levels, d_min and s_B are tuned on **calibration seeds only**. The protocol is then frozen (`configs/PROTOCOL_LOCK`, which holds the config hash and commit), and results are reported on **held-out seeds**.

## Reproduce

```bash
uv sync                                            # Python 3.12, pinned deps (pyproject.toml, uv.lock)
uv run pytest -q                                   # tests incl. milestone gates
uv run python experiments/render_still.py          # M1 still
uv run python experiments/grasp_probe.py           # grasp feasibility probes (development record)
uv run python experiments/run_standing.py          # M2 gate run + video
uv run python experiments/task_study.py            # fixes T_nom and the orientation tolerance
uv run python experiments/run_region.py            # M3 no-load regions
uv run python experiments/run_loads.py             # M4 load regions
uv run python experiments/calibrate.py             # M5 calibration (calibration seeds only)
uv run python experiments/calibrate.py --freeze    # write configs/PROTOCOL_LOCK (after committing)
uv run python experiments/run_push_eval.py --split heldout
uv run python experiments/summarize.py             # summary.json, tables (into this README), plots
uv run python experiments/make_videos.py
uv run python experiments/make_readme_media.py     # task close-up video + GIF previews for this README
uv run python make_bullets.py
```
Every experiment script accepts `--quick` for small debugging runs, which are never reported. On macOS, headless rendering uses `MUJOCO_GL=cgl`; on Linux use `egl` or `osmesa`.

## Results (held-out seeds)

<!-- RESULTS:BEGIN -->
<!-- generated by experiments/summarize.py; do not edit by hand -->
Held-out seeds 10000..10099, 100 paired trials per condition and method; 95% Wilson CIs for rates, paired bootstrap (10k) for differences. Pooled = all nonzero impulses [4.0, 10.0, 14.0, 20.0] N·s. Parameters: s_B = 0.3617, d_min = 0.5.

| method | fall rate (pooled) | task success (pooled) | drop (pooled) | energy [J] | completion time [s] | peak torque / limit | min margin |
|---|---|---|---|---|---|---|---|
| A: manipulation-agnostic (s = 1) | 54.8% [49.9, 59.6] (n=400) | 44.5% [39.7, 49.4] (n=400) | 0.0% [0.0, 1.0] (n=400) | 53.68 | 0.522 (n=400) | 0.77 | -10.00 |
| B: fixed slowdown (s = s_B) | 44.5% [39.7, 49.4] (n=400) | 55.5% [50.6, 60.3] (n=400) | 0.0% [0.0, 1.0] (n=400) | 43.84 | 1.148 (n=269) | 0.66 | -2.25 |
| C: margin-aware scheduler | 47.2% [42.4, 52.1] (n=400) | 52.5% [47.6, 57.3] (n=400) | 0.0% [0.0, 1.0] (n=400) | 41.34 | 1.197 (n=211) | 0.74 | -2.36 |

**Fall rate by impulse**

| impulse [N·s] | A: manipulation-agnostic (s = 1) | B: fixed slowdown (s = s_B) | C: margin-aware scheduler |
|---|---|---|---|
| 0 | 0.0% [0.0, 3.7] (n=100) | 0.0% [0.0, 3.7] (n=100) | 0.0% [0.0, 3.7] (n=100) |
| 4 | 17.0% [10.9, 25.5] (n=100) | 0.0% [0.0, 3.7] (n=100) | 0.0% [0.0, 3.7] (n=100) |
| 10 | 50.0% [40.4, 59.6] (n=100) | 28.0% [20.1, 37.5] (n=100) | 33.0% [24.6, 42.7] (n=100) |
| 14 | 62.0% [52.2, 70.9] (n=100) | 50.0% [40.4, 59.6] (n=100) | 57.0% [47.2, 66.3] (n=100) |
| 20 | 90.0% [82.6, 94.5] (n=100) | 100.0% [96.3, 100.0] (n=100) | 99.0% [94.6, 99.8] (n=100) |

**Task success by impulse**

| impulse [N·s] | A: manipulation-agnostic (s = 1) | B: fixed slowdown (s = s_B) | C: margin-aware scheduler |
|---|---|---|---|
| 0 | 100.0% [96.3, 100.0] (n=100) | 100.0% [96.3, 100.0] (n=100) | 100.0% [96.3, 100.0] (n=100) |
| 4 | 83.0% [74.5, 89.1] (n=100) | 100.0% [96.3, 100.0] (n=100) | 100.0% [96.3, 100.0] (n=100) |
| 10 | 49.0% [39.4, 58.7] (n=100) | 72.0% [62.5, 79.9] (n=100) | 67.0% [57.3, 75.4] (n=100) |
| 14 | 36.0% [27.3, 45.8] (n=100) | 50.0% [40.4, 59.6] (n=100) | 42.0% [32.8, 51.8] (n=100) |
| 20 | 10.0% [5.5, 17.4] (n=100) | 0.0% [0.0, 3.7] (n=100) | 1.0% [0.2, 5.4] (n=100) |

**Paired differences (C minus baseline), pooled nonzero impulses**

| comparison | Δ fall | Δ success | Δ energy [J] | Δ completion time [s] |
|---|---|---|---|---|
| C − A | -7.5 pp [-11.5, -3.5] | +8.0 pp [+4.0, +12.2] | -12.3 J [-13.8, -10.8] | +0.7 s [+0.6, +0.7] |
| C − B | +2.7 pp [+0.5, +5.0] | -3.0 pp [-5.5, -0.7] | -2.5 J [-3.2, -1.8] | +0.0 s [+0.0, +0.1] |

**Balance regions under load**: area of the normalised (δ, v) region relative to no load (headline measure); in brackets, the IK-infeasible fraction of the grid and the common-domain ratio (recoverable grid cells counted only where both conditions are IK-feasible)

| factor | setting | sagittal | lateral |
|---|---|---|---|
| static object mass | 0 kg object | 0.997 [ik-inf 0.00; common 0.987] | 1.007 [ik-inf 0.46; common 1.016] |
| static object mass | 0.25 kg object | 0.999 [ik-inf 0.00; common 0.987] | 0.996 [ik-inf 0.46; common 1.000] |
| static object mass | 0.5 kg object | 1.001 [ik-inf 0.00; common 1.000] | 0.995 [ik-inf 0.46; common 1.000] |
| static object mass | 1 kg object | 1.002 [ik-inf 0.00; common 1.000] | 0.994 [ik-inf 0.46; common 1.000] |
| static object mass | 1.5 kg object | 1.004 [ik-inf 0.00; common 1.013] | 0.992 [ik-inf 0.46; common 1.000] |
| static object mass | 2 kg object | infeasible | infeasible |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0 | 0.997 [ik-inf 0.00; common 0.987] | 0.995 [ik-inf 0.46; common 1.000] |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0.25 | 0.997 [ik-inf 0.00; common 0.987] | 1.005 [ik-inf 0.46; common 1.016] |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0.5 | 0.965 [ik-inf 0.00; common 0.949] | 0.912 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=0.05, start phase p0=0.75 | 0.930 [ik-inf 0.00; common 0.910] | 0.870 [ik-inf 0.46; common 0.885] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0 | 0.996 [ik-inf 0.00; common 0.987] | 0.988 [ik-inf 0.46; common 1.000] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0.25 | 0.995 [ik-inf 0.00; common 0.987] | 0.966 [ik-inf 0.46; common 0.967] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0.5 | 0.927 [ik-inf 0.00; common 0.910] | 0.849 [ik-inf 0.46; common 0.836] |
| dynamic manipulation (task speed) | task speed s=0.25, start phase p0=0.75 | 0.914 [ik-inf 0.00; common 0.885] | 0.896 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0 | 0.992 [ik-inf 0.00; common 0.987] | 0.856 [ik-inf 0.46; common 0.869] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0.25 | 0.932 [ik-inf 0.00; common 0.936] | 0.784 [ik-inf 0.46; common 0.820] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0.5 | 0.848 [ik-inf 0.00; common 0.846] | 0.783 [ik-inf 0.46; common 0.770] |
| dynamic manipulation (task speed) | task speed s=0.5, start phase p0=0.75 | 0.918 [ik-inf 0.00; common 0.897] | 0.907 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0 | 0.572 [ik-inf 0.00; common 0.564] | 0.080 [ik-inf 0.46; common 0.098] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0.25 | 0.681 [ik-inf 0.00; common 0.692] | 0.709 [ik-inf 0.46; common 0.705] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0.5 | 0.755 [ik-inf 0.00; common 0.756] | 0.854 [ik-inf 0.46; common 0.885] |
| dynamic manipulation (task speed) | task speed s=0.75, start phase p0=0.75 | 0.942 [ik-inf 0.00; common 0.936] | 0.907 [ik-inf 0.46; common 0.902] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0 | 0.373 [ik-inf 0.00; common 0.423] | 0.000 [ik-inf 0.46; common 0.000] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0.25 | 0.571 [ik-inf 0.00; common 0.590] | 0.678 [ik-inf 0.46; common 0.705] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0.5 | 0.717 [ik-inf 0.00; common 0.718] | 0.901 [ik-inf 0.46; common 0.885] |
| dynamic manipulation (task speed) | task speed s=1, start phase p0=0.75 | 0.956 [ik-inf 0.00; common 0.923] | 0.905 [ik-inf 0.46; common 0.902] |
| arm extension | hand 0.280 m forward (0% of reach) | 1.001 [ik-inf 0.00; common 1.000] | 0.995 [ik-inf 0.46; common 1.000] |
| arm extension | hand 0.337 m forward (33% of reach) | 0.993 [ik-inf 0.00; common 0.974] | 1.117 [ik-inf 0.38; common 0.984] |
| arm extension | hand 0.393 m forward (67% of reach) | 1.004 [ik-inf 0.00; common 1.013] | 0.992 [ik-inf 0.46; common 1.000] |
| arm extension | hand 0.450 m forward (100% of reach) | 0.988 [ik-inf 0.00; common 0.974] | 0.990 [ik-inf 0.46; common 1.000] |
<!-- RESULTS:END -->

### Figures
All plots are in `results/plots/`, written by `experiments/run_region.py`, `experiments/run_loads.py` and `experiments/summarize.py`.

**No-load balance regions.** The shaded area is the set of COM states (offset, velocity) from which the whole-body controller recovers without stepping. Dots and crosses are the simulated grid cells, and the dashed band is the LIP capture-point reference.

<p align="center">
  <img src="results/plots/region_noload_sagittal.png" alt="No-load balance region, sagittal axis" width="49%">
  <img src="results/plots/region_noload_lateral.png" alt="No-load balance region, lateral axis" width="49%">
</p>

**Dynamic manipulation shrinks the region.** Regions at start phase p₀ = 0 for increasing task speed s, with no load as the dashed grey reference:

<p align="center">
  <img src="results/plots/region_dynamic.png" alt="Balance regions for task speeds 0.05 to 1 at start phase 0, sagittal and lateral" width="100%">
</p>

Region area relative to no load against the peak hand acceleration measured in an unperturbed run at each speed. Solid lines are the mean over start phases p₀ and dashed lines the worst p₀:

<p align="center">
  <img src="results/plots/region_dynamic_ratio.png" alt="Region area ratio against peak hand acceleration, sagittal and lateral" width="70%">
</p>

<details>
<summary><b>Static object mass and arm extension</b> (no meaningful change; click to expand)</summary>

Area ratio against object mass (left) and arm extension (right). Note the y-axis ranges: the mass ratios stay within 1% of no load. The lateral peak at 33% extension coincides with a lower IK-infeasible fraction, so it is a change of domain, not better balance (see the table above).

<p align="center">
  <img src="results/plots/region_mass_ratio.png" alt="Region area ratio against object mass" width="49%">
  <img src="results/plots/region_extension_ratio.png" alt="Region area ratio against arm extension" width="49%">
</p>

<p align="center">
  <img src="results/plots/region_mass.png" alt="Balance regions for each object mass, sagittal and lateral" width="100%">
  <img src="results/plots/region_extension.png" alt="Balance regions for each arm extension, sagittal and lateral" width="100%">
</p>
</details>

**Push evaluation on held-out seeds.** Fall rate (left) and task success (right) by push impulse, with 95% Wilson intervals. C improves on A but not on the matched slowdown B:

<p align="center">
  <img src="results/plots/eval_fall_rate.png" alt="Fall rate against push impulse for methods A, B and C" width="49%">
  <img src="results/plots/eval_success.png" alt="Task success against push impulse for methods A, B and C" width="49%">
</p>

### Reading the results
This section interprets the generated tables above in words only; every number lives in the generated blocks.

**Q1: how much do manipulation loads shrink the balance region?** Two of the three factors make no meaningful difference for this controller:
- **Static object mass**, up to the largest mass the Dex3-1 grasp can hold.
- **Arm extension**, up to full forward reach.

  Area ratios for both stay within about a percent of no load, and the common-domain ratios agree. The controller compensates for the shifted mass by moving the robot's CoM target. The one lateral ratio above 1 under extension coincides with a lower IK-infeasible fraction: a change of domain, not better balance.

**Dynamic manipulation** is what shrinks the region. The shrinkage grows with task speed s and is largest early in the task (start phase p₀ = 0, when the hand accelerates hardest). The headline in `summary.json` is the largest shrinkage measured: an **empty** lateral region at s = 1, p₀ = 0. "Empty" means that, under the recoverability criteria in `configs/region.yaml`, no state on the grid, the nominal standing state included, ends at rest without breaching a failure threshold while the full-speed yaw runs. During that motion the feet twist and slip by more than the 5 mm threshold. That criterion is deliberately stricter than the fall criterion used in M5: the unperturbed full-speed task never falls (task study).

**Q2: does a margin-aware scheduler reduce falls without breaking the task?** Not compared with a matched slowdown. On held-out seeds:
- **Against A (s = 1):** the scheduler (C) has a lower pooled fall rate, higher task success and lower energy than the manipulation-agnostic baseline. The paired-bootstrap intervals exclude zero.
- **Against B (fixed slowdown):** B was tuned on calibration seeds to the same mean completion time as C. At matched completion time, C falls *more* often and succeeds *less* often than B, again with intervals excluding zero. C uses slightly less energy than B.

B is the strongest baseline, so the scheduler bullet in `make_bullets.py` is **not** produced; the rule requires `fall_ours_pct < fall_base_pct`. The result is consistent with C's advantage over A coming from moving more slowly on average rather than from adapting its speed online, though this was not tested directly.

**Untested hypotheses for the negative result:**
1. **The margin signal is miscalibrated against falls.** The regions use failure criteria (5 mm slip, 3° foot tilt, rest within 1.5 cm) that are much stricter than the M5 fall definition.
2. **Speed matching works against the scheduler.** To match B's mean completion time, C must run faster than B when the margin is large. A push arriving during such a phase meets C at higher speed than B.
3. **The margin model is coarse:** decoupled axes, five measured speed levels, and an intersection over start phases.
4. **d_min had almost no effect during calibration.** The pooled success of the candidates was nearly flat (`results/calibration.json`), so the chosen value is weakly identified.

**Notes on the metrics:**
- The minimum margin is floored at −10 whenever the region for the current speed and phase is empty. This is why A's mean minimum margin sits at the floor.
- Completion time is averaged over trials in which the task completed; the n is shown in the table.

### Videos
All clips are rendered from simulation runs by `experiments/run_standing.py`, `experiments/make_videos.py` and `experiments/make_readme_media.py`. Selection rules and outcomes are in `results/videos/captions.json`. Each GIF below is a labelled preview of the MP4 beside it in `results/videos/`. The falling robot passes through the table in the videos, because the table collides only with the object by design.

**`push_A_vs_C.mp4`**: one held-out push, the same for both methods, shown side by side. It was **selected by a fixed rule that favours C** (the first trial where A falls and C succeeds), so it illustrates the mechanism and is not representative of the aggregate result, which is negative against B. [MP4](results/videos/push_A_vs_C.mp4)

<p align="center"><img src="results/videos/push_A_vs_C.gif" alt="Side by side: method A falls after a push while method C keeps its balance and finishes the task" width="100%"></p>

**`region_recover_vs_fail.mp4`**: two no-load states at δ = 0, one with v inside the measured region and one beyond its edge. [MP4](results/videos/region_recover_vs_fail.mp4)

<p align="center"><img src="results/videos/region_recover_vs_fail.gif" alt="Side view: the robot started inside the region stays upright; the one started beyond its edge falls" width="100%"></p>

**`m2_standing_hold.mp4`**: the M2 standing gate, holding the 0.5 kg object with no push. [MP4](results/videos/m2_standing_hold.mp4)

<p align="center"><img src="results/videos/m2_standing_hold.gif" alt="The robot stands still holding the box in a palm-up grasp" width="70%"></p>

**`task_closeup.mp4`**: the clip at the top of this page, one unperturbed run of the task at s = 1. [MP4](results/videos/task_closeup.mp4)

## Development record (generated)

<!-- DEV:BEGIN -->
<!-- generated by experiments/summarize.py; do not edit by hand -->
**Grasp feasibility probes** (`experiments/grasp_probe.py`; arm driven kinematically, only hand/object dynamic; 3 masses x 3 contact settings x 2 squeeze levels, plus a weld positive control)

| probe | task | non-weld runs dropped | weld control dropped |
|---|---|---|---|
| `dex3_mujoco4` | Dex3-1, vertical palm, 90° roll | 18/18 | 2/6 |
| `allegro_mujoco4` | Allegro, vertical palm, 90° roll | 18/18 | 0/6 |
| `dex3_palmup_yaw45` | Dex3-1, palm-up carry, −45° yaw (adopted) | 2/18 | 2/6 |

**Unperturbed task study** (`experiments/task_study.py`, s = 1; used to fix T_nom and the orientation tolerance)

| T_nom [s] | object [kg] | completed | fall | drop | orientation error [deg] | peak torque / limit |
|---|---|---|---|---|---|---|
| 0.4 | 0.5 | True | False | False | 3.2 | 0.75 |
| 0.4 | 1 | True | False | False | 1.3 | 0.75 |
| 0.4 | 2 | True | False | True | 48.0 | 0.73 |
| 0.5 | 0.5 | True | False | False | 3.4 | 0.71 |
| 0.5 | 1 | True | False | False | 1.3 | 0.74 |
| 0.5 | 2 | True | False | True | 48.0 | 0.71 |
| 0.6 | 0.5 | True | False | False | 3.7 | 0.67 |
| 0.6 | 1 | True | False | False | 1.7 | 0.72 |
| 0.6 | 2 | True | False | True | 48.0 | 0.68 |
| 0.8 | 0.5 | True | False | False | 4.4 | 0.64 |
| 0.8 | 1 | True | False | False | 1.8 | 0.65 |
| 0.8 | 2 | True | False | True | 48.0 | 0.57 |
| 1 | 0.5 | True | False | False | 4.4 | 0.55 |
| 1 | 1 | True | False | False | 1.8 | 0.61 |
| 1 | 2 | True | False | True | 48.0 | 0.45 |

**M3 no-load region runs** (sanity checks fixed in `configs/region.yaml`; all runs reported)

| run | file | sagittal: monotone / contiguous | lateral: monotone / contiguous / symmetry (≤ 0.10) |
|---|---|---|---|
| v1_armhold_noikcheck | `results/dev/region_noload_v1_armhold_noikcheck.json` | True / 1.00 | True / 1.00 / 0.284 |
| v2_controller_pre_friction_comp | `results/dev/region_noload_v2_controller_pre_friction_comp.json` | True / 1.00 | False / 1.00 / 0.224 |
| v3_friction_comp_arm_free | `results/dev/region_noload_v3_friction_comp_arm_free.json` | True / 1.00 | True / 1.00 / 0.195 |
| final (v4) | `results/region_noload.json` | True / 1.00 | True / 1.00 / 0.000 |
<!-- DEV:END -->

## Limitations
- **The region is controller-specific.** It is the set of states *this* whole-body QP recovers from with fixed contacts, so it is an inner approximation of the robot's balance capability. Mummolo et al. (2018) instead compute controller-independent boundaries by optimisation.
- **Axes are treated as decoupled.** Sagittal and lateral regions are computed separately and combined with min(·). A full 2-D (x, y) region was not computed.
- **Regions are clipped to the grid domain.** States outside the grid are not explored, and IK-infeasible states are outside the domain. Area ratios therefore compare regions on the same grid.
- **The manipulation is in-grasp reorientation by hand trajectory, not finger gaiting.** Every vertical-palm contact grasp tested dropped the object (development record), so the task is a palm-up carry with a −45° yaw.
- **Sensing and modelling assumptions.** The controller assumes wrist force/torque sensing, through the measured hand–object contact wrench, and knows the joint dry-friction model it compensates.
- **Simulation only:** MuJoCo soft contacts with the Menagerie model parameters, and no sensor noise or actuator dynamics.
- **One object and one task.** The scheduler's regions are measured for the 0.5 kg task object; other objects would need new regions.

## Deviations from the original plan
Each item was logged when it happened; see `STATUS.md` for details.
1. **MuJoCo version.** It was pinned to 3.17.0 at first, then changed to 4.0.1 on user instruction to retry the grasp.
2. **Headless rendering** uses CGL on macOS, since EGL and OSMesa are Linux-only.
3. **Hand and task.** The native Dex3-1 was kept after an attached Allegro also failed the vertical-palm grasp. The reorientation became a −45° yaw with a palm-up carry, instead of 90° about the vertical (IK-infeasible) or 90° about the forward axis (no grasp survived it). Both were user decisions.
4. **Grasp-probe harness bug.** A bug in the first grasp-probe harness, a kinematically driven robot sagging under gravity inside each physics step, produced an incorrect "Dex3 cannot hold" diagnosis. It was found, fixed and disclosed. The corrected probe still rejects the vertical-palm grasps.
5. **M3 sanity checks.** Earlier runs failed lateral checks, and all runs are reported. The final run passes only because the asymmetric edge column became IK-infeasible on both sides once arms were fixed to the torso for M4 consistency. That asymmetry was never explained.
6. **Controller changes after M3 started:** controller friction μ = 0.3, a per-foot minimum force, friction compensation, a task-consistent posture reference, and a pelvis-relative hand task. Each fixed a diagnosed failure mode, and every region was recomputed with the final controller.
7. **First M4 run discarded.** It used a hand reference anchored to the hold-pose pelvis, which left a steady-state CoM error at extended poses. It is archived in `results/dev/m4_v1/` and not reported.
8. **Hand-acceleration axis of the dynamic-load plot.** The hand acceleration measured inside recovery trials was dominated by whole-body sway, so the plot uses the peak hand acceleration of an unperturbed run of the task at each speed (stored in `results/region_dynamic.json`). The raw in-trial values are kept in the same file.
9. **Two additions to the M4 protocol after the first load runs, both reporting only:**
   - IK-infeasible fractions are reported next to every area ratio;
   - a common-domain ratio is reported next to the area ratio.

   Neither changes the pre-defined headline measure (area ratio).
10. **The evaluation protocol was not changed after freezing.** Calibration values and the config hash are in `configs/PROTOCOL_LOCK`, and the held-out runs verified the lock.

## Related work
C. Mummolo, W. Z. Peng, C. Gonzalez, J. H. Kim, "Contact-Dependent Balance Stability of Biped Robots," *Journal of Mechanisms and Robotics*, 10(2):021009, 2018, doi:10.1115/1.4038978. That work computes balance stability boundaries in COM state space as a function of the contact configuration, using nonlinear programming. This repository is an independent student project that uses the idea of COM-state balance regions. It is not affiliated with or endorsed by the authors or their lab.
