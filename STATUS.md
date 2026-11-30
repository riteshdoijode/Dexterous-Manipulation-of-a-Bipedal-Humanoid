# STATUS

Milestone tracker. Every gate is a pytest run, and a gate counts as done only once its tests pass on a full run.

| milestone | state | notes |
|---|---|---|
| M0 setup | done | pinned env (uv, Py3.12), NOTES.md API findings, layout, test_env.py. mujoco 3.17.0 → **4.0.1** on user instruction (2026-11-29). |
| M1 model | done | build.py (torque motors, table collides only with object, box object), hand-parametrised test_model.py (Dex3 + Allegro), results/m1_still.png (Dex3 build) |
| M2 standing + hold | done | Task revised (user decision): native Dex3-1, palm-up carry, −45° yaw. Gate `tests/test_standing.py` passes. `results/m2_standing.json` holds the gate metrics, and `results/videos/m2_standing_hold.mp4` is the 5 s video. |
| M3 no-load region | done; **earlier runs failed 2 lateral checks** (reported) | Final run v4: all checks pass (symmetry 0.000). Runs v2 and v3 failed lateral checks, and the cause of the edge-column asymmetry was never found; it is now outside the IK-feasible domain. See below and `results/dev/`. |
| M4 load regions | done (v2) | `results/region_{mass,dynamic,extension}.json` and plots; `tests/test_loads.py` passes. Static mass (up to 1.5 kg; 2 kg infeasible) and arm extension have no measurable effect. Dynamic manipulation shrinks the region strongly at high speed early in the task. v1 (`results/dev/m4_v1/`) was invalid: the hand reference was anchored to the hold-pose pelvis, giving about 9 mm of steady-state CoM error at extended poses; fixed before v2. |
| M5 scheduler + evaluation | done | Calibrated on seeds 0–99, protocol frozen (`configs/PROTOCOL_LOCK`), held-out seeds 10000–10099 (`results/raw/heldout_*.jsonl`). **Result: on pooled fall rate the scheduler (C) does not beat the strongest baseline, the fixed slowdown B.** `make_bullets.py` therefore skips the scheduler bullet. See `results/summary.json` and the README tables. |
| M6 packaging | done | `results/summary.json`, generated README tables and development record, plots, videos (`results/videos/`, selection rules in `captions.json`), README discussion with embedded plots and GIF previews of the videos (`experiments/make_readme_media.py`, which also records `task_closeup.mp4`, one unperturbed run of the task), `make_bullets.py` (region bullet printed, scheduler bullet skipped). |

## M3 gate status (2026-11-29)

Run: `experiments/run_region.py`, whole-body simulation with no reduced-order model. 351 sagittal and 311 lateral trials, 3 s horizon, protocol in `configs/region.yaml`.

| check (fixed before the run) | sagittal | lateral |
|---|---|---|
| nominal stance recoverable | pass | pass |
| recoverable fraction non-increasing in \|v\| (pooled over delta and sign) | pass | **fail**: 0.538 at \|v\| = 0, then 0.577 at \|v\| = 0.1 |
| ≥ 90% of columns contiguous | pass (1.00) | pass (1.00) |
| lateral mirror symmetry, symdiff ≤ 0.10 | (n/a) | **fail**: 0.224 |

Other results:
- Sagittal: v ∈ [−0.306, 0.306] m/s at delta = 0; δ ∈ [−0.075, 0.075] m at v = 0; IoU with the LIP capture-point band 0.90.
- Lateral: v ∈ [−0.331, 0.325] m/s at delta = 0; δ ∈ [−0.10, 0.10] m at v = 0; IoU with the LIP band 0.38.

### Debugging so far
1. **First full run** (archived in `results/dev/region_noload_v1_*`). Two problems:
   - the right arm was in the task hold pose, which is asymmetric (arm extension is an M4 load factor);
   - the IK silently failed at large lateral offsets, with hand errors up to 0.74 m, giving contorted initial states.

   **Fixed:** no-load now uses neutral, symmetric arms (stand-keyframe arm posture, no hand task), and an IK-feasibility check (`region.ik_tol`) labels unrealisable states `ik_infeasible`. Both changes are recorded in `configs/region.yaml`.
2. **Symmetry investigation:**
   - The model and the nominal pose are exactly symmetric: equal left/right masses, keyframe CoM at y = 0.00008 m, and mirror-identical IK postures at ±0.133 m.
   - Holding both hands with the same PD instead of the grasp controller does not change the ±0.133 outcomes.
   - **All of the asymmetry comes from the single edge column δ = ±0.133 m.** At −0.133, v ∈ [+0.019, +0.337] m/s recovers; at +0.133, nothing recovers.
   - Restricted to |δ| ≤ 0.10, symdiff = 0.006, and every column matches its mirror to within the bisection resolution.
   - At δ = ±0.133 the ankle-roll joints sit 0.02 rad from their limits, at the edge of kinematic feasibility (±0.167 is IK-infeasible). The cause of the asymmetry at that column is not identified.
3. **The monotonicity check is mis-specified.** Pooling over delta and both velocity signs is not a valid way to test "higher initial velocity is less recoverable" for a diagonal (capture-point-like) region. At off-centre offsets a moderate velocity *toward* the support centre helps. The LIP band itself does not satisfy the pooled check reliably either, since its count per |v| level is constant up to grid truncation. The pooled check fails here only because of the δ = −0.133 column, where v = 0 fails and v = +0.1 recovers.

Per rule 4 no test or threshold has been changed. **User decision (2026-11-29):** keep both checks as written, report them as failed, and continue to M4.

### Recomputed with the final controller (2026-11-29)
For M4 the WBC gained model-based joint friction compensation. Without it, the light wrist joints stalled about 12° from the hand reference because of the 0.3 N·m frictionloss. Every region must use the same controller, so the no-load region was recomputed (`results/region_noload.json`; the v2 run is archived in `results/dev/`):

| check | sagittal | lateral |
|---|---|---|
| nominal recoverable | pass | pass |
| pooled-\|v\| monotonicity | pass | pass |
| contiguous columns | pass (1.00) | pass (1.00) |
| symmetry ≤ 0.10 | n/a | **fail (0.195)**, still from the edge column δ = −0.133 |

Final extents: sagittal ±0.30 m/s at δ = 0 and ±0.075 m at v = 0; lateral ±0.48 m/s at δ = 0 and δ ∈ [−0.133, 0.10] m at v = 0.

### v4: initial-state convention for M4 (2026-11-29)
For M4, loaded and no-load regions must be realised identically. Initial states now lean through the legs with **both arms fixed relative to the torso**, and the hand task is defined **relative to the pelvis**. Before this, a world-fixed hand made 20–40% of loaded states IK-infeasible for purely kinematic reasons. The no-load region was recomputed under the same convention (v3 is archived in `results/dev/`).

| check | sagittal | lateral |
|---|---|---|
| nominal recoverable | pass | pass |
| pooled-\|v\| monotonicity | pass | pass |
| contiguous columns | pass | pass |
| symmetry | n/a | pass (0.000) |

**Caveat:** symmetry now passes because the δ = ±0.133 m columns are IK-infeasible on *both* sides. The asymmetric recoveries at that column in v2/v3 were never explained.

## M2 grasp investigation (resolved 2026-11-29; kept for the record)

### Correction to the earlier diagnosis
The first version of the grasp probe moved the robot "kinematically" by overwriting its joint positions each step. It still let the free-floating robot sag under gravity *inside* each physics step, so the hand dropped by about g·dt² per step and was then teleported back. That made every friction grasp slip. **The first Dex3 diagnosis was produced with this flawed harness, including the "rigid vise drops the box" result, so those numbers are invalid.** The harness now:
- cancels gravity and Coriolis on the driven robot dofs inside the step (`mj_step1` → `qfrc_applied` → `mj_step2`);
- imposes path-consistent velocities;
- lets only the hand geoms collide.

The palm now deviates 0.01 mm over a 2 s static hold. The weld positive control holds the box: ≤ 1 mm static drift at every mass, and ≤ 14 mm maximum drift during the task motion.

### Results with the corrected harness (MuJoCo 4.0.1, `experiments/grasp_probe.py`)
Protocol:
- The task is a palm-forward hold with the box upright, then a 90° roll about the forward axis while moving to the presentation pose over 1 s.
- Weld-assisted finger closure lasts 0.4 s, followed by a 2 s static hold, the 1 s move and a 1 s final hold.
- A run counts as a drop if drift exceeds 20 mm.
- Grid: masses 0.5, 1 and 2 kg × contact settings {default, impratio 10 + elliptic, noslip 20} × squeeze ×1/×2, plus the weld control.

| hand | files | non-weld runs dropped | best non-weld run |
|---|---|---|---|
| Dex3-1 (native) | `results/grasp_probe/dex3_mujoco4.json` | 18/18 | 0.5 kg, impratio 10: 349 mm static drift |
| Allegro (attached, 0.7 N·m limit, armature 0.01) | `results/grasp_probe/allegro_mujoco4.json` | 18/18 | 0.5 kg, noslip: 45 mm static drift and 94 mm maximum |

Before the official Allegro run, an exploratory search of about 130 Allegro configurations was run. It varied box size, placement along the fingers, thumb rotation, squeeze torques, spread/thumb stiffness, joint armature, noslip and impratio; none held the box. Those scratch scripts are not in the repo.

Observations:
- The box creeps and pivots out of the hand while static. Noslip does not stop it, so the cause is the grasp yielding (fingers and thumb are torque-limited and pivot about the contacts), not soft-contact creep.
- In the task's start pose the palm is vertical, so the object's weight must be carried by friction along the finger-spread axis.
- **Model finding:** the Menagerie Allegro has no joint armature. Under torque control its soft joint limits fail: at a constant 0.3 N·m, ffj3 reached 2.05 rad against its 1.618 rad limit, both standalone and attached. 0.01 kg·m² of armature (the G1/Dex3 value) fixes the limit overshoot, but not the grasp.

### Options that were put to the user
- **A. Weld grasp plus a friction-capacity drop criterion.** The object is welded to the palm. Each step, the weld's constraint wrench is compared with a grasp-capacity model, μ times the maximum finger squeeze from the torque limits, and the weld is released if it is exceeded, so the object physically falls. The fingers close around the object visually. This would be disclosed as a reduced-order grasp model.
- **B. Change the task so gravity is carried by geometry, not friction.** For example: a palm-up hold with the object resting in the palm; an object with a lip or handle that hooks over the fingers; or reversing the roll so the hold starts palm-up. The roll would still end with a vertical palm unless the axis or direction changes.
- **C. More Allegro grasp engineering**, such as fingertip pads with soft contact (`solref`) or position-controlled fingers. The time this would take is uncertain.

### Resolution
With the corrected harness, a **palm-up carry** holds the box. Results (`results/grasp_probe/dex3_palmup_yaw45.json`):
- Dex3-1 holds 0.5 / 1 / 2 kg through a −45° yaw about the vertical, with default contact settings.
- Exception: 2 kg drops under impratio 10 + elliptic cones, which the model does not use.
- The box rotates 10–22° in the hand at 0.5–1 kg during the motion.

The user chose the Dex3-1 palm-up carry with a −45° yaw (2026-11-29). The Allegro attach path stays in `build.py` as an option and is covered by the model tests.

## Not done / open (final)
- **Scheduler result is negative** against the matched fixed slowdown (B); see the README. Untested hypotheses are listed there, none investigated.
- **No 2-D (x, y) region**; sagittal and lateral regions are computed separately and combined with min(·).
- **No finger gaiting.** The manipulation is in-grasp reorientation by hand trajectory with a palm-up carry. Vertical-palm grasps failed with both Dex3-1 and Allegro.
- **Lateral edge-column asymmetry** seen in the M3 runs v2/v3 was never explained.
- **Object masses ≥ 2 kg** cannot be held by the Dex3-1 grasp under whole-body control.
- **No RL**, as specified.
