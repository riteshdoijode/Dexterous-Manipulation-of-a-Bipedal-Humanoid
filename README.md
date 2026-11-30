# Balance-Aware Dexterous Manipulation for a Bipedal Humanoid: Stability Regions Under Manipulation Loads

A MuJoCo study on the Unitree G1 humanoid with its Dex3-1 hands, both from MuJoCo Menagerie. It asks two questions:

1. When a standing biped manipulates a grasped object, how much do hand and object loads shrink its **COM position–velocity balance region**? That region is the set of COM states from which this controller regains balance with fixed foot contacts, i.e. without stepping.
2. Does a **margin-aware scheduler**, which slows the manipulation when the predicted balance margin gets small, reduce falls under pushes without breaking the manipulation task?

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
uv run python make_bullets.py
```
Every experiment script accepts `--quick` for small debugging runs, which are never reported. On macOS, headless rendering uses `MUJOCO_GL=cgl`; on Linux use `egl` or `osmesa`.

## Results (held-out seeds)

<!-- RESULTS:BEGIN -->
(generated by `experiments/summarize.py`)
<!-- RESULTS:END -->

Figures: `results/plots/region_noload_{sagittal,lateral}.png`, `results/plots/region_{mass,dynamic,extension}.png` and `*_ratio.png`, `results/plots/eval_fall_rate.png`, `results/plots/eval_success.png`. Videos: `results/videos/` (captions in `captions.json`).

## Development record (generated)

<!-- DEV:BEGIN -->
(generated by `experiments/summarize.py`)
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

## Related work
C. Mummolo, W. Z. Peng, C. Gonzalez, J. H. Kim, "Contact-Dependent Balance Stability of Biped Robots," *Journal of Mechanisms and Robotics*, 10(2):021009, 2018, doi:10.1115/1.4038978. That work computes balance stability boundaries in COM state space as a function of the contact configuration, using nonlinear programming. This repository is an independent student project that uses the idea of COM-state balance regions. It is not affiliated with or endorsed by the authors or their lab.
