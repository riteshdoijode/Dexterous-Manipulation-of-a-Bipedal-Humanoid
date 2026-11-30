# Balance-Aware Dexterous Manipulation for a Bipedal Humanoid: Stability Regions Under Manipulation Loads

**Work in progress.** See `STATUS.md`. This README will hold results only once they have been produced by the code in this repo.

## Research question
When a standing biped (Unitree G1 with Dex3-1 hands, MuJoCo) manipulates a grasped object, how much do hand and object loads shrink its COM position–velocity balance region? That region is the set of COM states from which balance can be regained with the current foot contacts, without stepping. A second question is whether a scheduler that keeps manipulation inside that region reduces falls without breaking the manipulation task.

## Setup
```bash
uv sync                 # Python 3.12, pinned deps (see pyproject.toml / uv.lock)
uv run pytest -q        # tests
```
On macOS, headless rendering uses `MUJOCO_GL=cgl` (EGL and OSMesa are Linux-only). See NOTES.md.
