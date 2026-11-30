# NOTES: API findings (read from installed packages)

All findings below were checked against the **installed** packages in `.venv` (Python 3.12.14, macOS arm64), either by reading their source or by introspecting signatures. They were not taken from memory. Versions are pinned in `pyproject.toml` and `uv.lock`.

| package | version | why this version |
|---|---|---|
| mujoco | 3.17.0 | The last 3.x release (2026-10-22). 4.0.0 (2026-11-06) is a new major release whose 4.0.1 fixes a sparse-Cholesky bug that gave wrong accelerations. mink 1.4.0 (2026-11-01) predates 4.0. |
| mujoco-menagerie | 2026.11.4 | menagerie commit `79a68d43c43bf2a2b281495be4c0fe7759506db2`; `unitree_g1` oid `b1954d9b3940949d…` |
| mink | 1.4.0 | latest |
| qpsolvers | 4.13.0 | latest; available solvers here are `['daqp', 'proxqp']` |
| proxsuite | 0.8.4 | ProxQP backend |
| daqp | 0.11.2 | mink's default dependency, also used as a fallback QP solver |

## MuJoCo 3.17.0
- `mj_fullM(m, d, dst)`: in 3.17 the **second argument is `d`**, not `d.qM`, per the binding signature. The result is a dense nv×nv matrix.
- `mj_jacDot(m, d, jacp, jacr, point, body)` **exists**. It gives the time derivative of the 3×nv or 6×nv Jacobian of a world point attached to a body, so J̇q̇ comes straight from it with no finite differences.
- `mj_jacSubtreeCom(m, d, jacp, body)`, `mj_jacSite`, `mj_jacBody` and `mj_jac` all write into C-contiguous 3×nv arrays.
- `mj_contactForce(m, d, id, result[6])` returns the contact-frame wrench. The frame is `d.contact[id].frame`, whose first row is the normal.
- `data.subtree_com[b]` is filled by `mj_comPos`, which runs inside `mj_fwdPosition`, `mj_forward` and `mj_step`. After an `mj_step` it holds the **pre-integration** state (verified). `data.subtree_linvel` is **not** filled by `mj_forward` or `mj_step`: it stayed zero for a moving robot in a test. Call `mj_subtreeVel(m, d)` explicitly (verified).
- **MjSpec (`mujoco._specs`):**
  - `MjsActuator` has `gaintype`, `gainprm`, `biastype`, `biasprm`, `ctrlrange`, `ctrllimited`, `forcerange`, `forcelimited`, `inheritrange`, `gear` and `set_to_motor()`. The menagerie G1 actuators are `<position class="g1">` with `inheritrange="1"`, which takes ctrlrange from the joint range. Converting one to a torque motor therefore needs `inheritrange = 0` as well as setting `ctrlrange`.
  - Enums: `mjtGain.mjGAIN_FIXED`, `mjtBias.mjBIAS_NONE`, `mjtLimited.mjLIMITED_TRUE`.
  - `MjsGeom` has `contype`, `conaffinity`, `condim`, `friction`, `priority`, `solref`, `solimp`, `mass`, `density`, `size`, `type`, `rgba`, `group`. `MjsBody` has `add_body`, `add_geom`, `add_site`, `add_freejoint`, `add_joint`, `mass`, `inertia`, `ipos`, `explicitinertial`. `MjSpec` has `add_equality` (fields `type`, `objtype`, `name1`, `name2`, `data`, `active`, `solref`, `solimp`), `add_key`, `add_exclude`, `attach(child, prefix, suffix, site, frame)` and `compile()`.
- **Rendering:** `mujoco/rendering/classic/gl_context.py` reads `MUJOCO_GL`. On Darwin the valid values are `glfw` and `cgl` (plus `''` and `enable`), and the default tries **CGL** first. EGL and OSMesa are only accepted on Linux. Headless rendering on this Mac therefore uses `MUJOCO_GL=cgl`, which was tested and renders off-screen. `mujoco.Renderer(model, height, width)` is limited by `model.vis.global_.offwidth/offheight`, which are 640×480 in G1, so the size must be raised in the spec for larger frames.
- The G1 model uses the `implicitfast` integrator, a pyramidal cone (`opt.cone=0`), the Newton solver and `timestep = 0.002`.

## mujoco_menagerie 2026.11.4
- `mm.names()`, `mm.get(name)` returns a robot record with `.entry_names`, `.spec(entry)` (an MjSpec) and `.model(entry)`. `mm.load(name)` loads the default scene. Models are cached in `~/Library/Caches/mujoco_menagerie`.
- `unitree_g1` entry names: `g1, g1_mjlab, g1_mjx, g1_with_hands, scene, scene_mjx, scene_with_hands`.
- **The G1 already includes hands**: `g1_with_hands` has Unitree Dex3-1 hands with 3 fingers and 7 DOF per hand (thumb 0/1/2, index 0/1, middle 0/1). Per the project spec, no Allegro or Shadow hand is attached. `wonik_allegro`, `shadow_hand`, `leap_hand` and `shadow_dexee` are available.
- `g1_with_hands`: nq = 50, nv = 49, nu = 43, total mass 34.394 kg, a single free joint `floating_base_joint` on `pelvis`, and a keyframe `stand` (pelvis z = 0.79). The mass was read from `body_subtreemass[1]` of the robot-only model.
- Actuators are `<position>` servos (kp = 500, dampratio = 1) with `forcerange` values of 88/139/88/139/50/50 for the legs, 88/50/50 for the waist, 25 for the arms except wrist pitch and yaw at 5, and 1.4–2.45 N·m for the fingers.
- Joint defaults are `armature = 0.01` and `frictionloss = 0.3` (the WBC does not model this friction).
- Each foot has 4 collision spheres (r = 5 mm, μ = 0.6, condim 3) at (x, y) = (−0.05, ±0.025) and (0.12, ±0.03) in the ankle-roll frame, z = −0.03. There are sites `left_foot` and `right_foot`, plus `imu_in_pelvis` and `imu_in_torso`.

## mink 1.4.0
- `Configuration(model, q)`, `.update(q)`, `.integrate_inplace(v, dt)`, `.get_frame_jacobian`, `.get_transform_frame_to_world`, `.check_limits`.
- Tasks: `FrameTask(frame_name, frame_type, position_cost, orientation_cost, gain, lm_damping)`, `ComTask(cost)`, `PostureTask(model, cost)`, `RelativeFrameTask`, `DampingTask`, `KineticEnergyRegularizationTask` and `EqualityConstraintTask`. Limits: `ConfigurationLimit(model, gain=0.95, min_distance_from_limits)` and `VelocityLimit`.
- `solve_ik(configuration, tasks, dt, solver, damping=1e-12, safety_break=False, limits=None, constraints=None)` returns a tangent velocity.
- **`ComTask` hard-codes `data.subtree_com[1]`**, the subtree of body 1 (see `mink/tasks/com_task.py`). The robot's pelvis must therefore be **body 1**, so `build.py` adds the table and object *after* the robot and a test checks this.
- mink is velocity-level (differential) IK. It is used offline for initial states (COM offsets with feet fixed) and for reachability checks of hand waypoints. The torque-level balance controller is our own QP in `src/control/wbc.py`.

## qpsolvers 4.13.0 / proxsuite 0.8.4
- `qpsolvers.solve_qp(P, q, G, h, A, b, lb, ub, solver=, initvals=, verbose=, **kwargs)` returns `None` when the solve fails, and `solve_problem` returns a `Solution` with `.found`. ProxQP forwards kwargs such as `eps_abs` and `backend` (`dense` or `sparse`).
- For speed, the WBC can use `proxsuite.proxqp.dense.QP(n, n_eq, n_in)` directly, with `.init(H, g, A, b, C, l, u)`, `.update(...)`, `.solve()`, `.results.x` and `.results.info.status`, which gives warm starts. Whether this is needed is decided by benchmarking at M2.

## Speed baseline
- Raw physics of the G1 with hands under the stock position servos runs at about 1000 steps in 0.05 s on the M3 Pro, roughly 20k steps/s, so the QP controller will dominate run time.
