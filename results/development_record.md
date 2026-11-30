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
