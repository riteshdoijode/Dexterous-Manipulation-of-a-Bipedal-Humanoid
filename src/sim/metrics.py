"""Episode metrics computed from an Episode's StepLog."""
from __future__ import annotations

import numpy as np


def window(log_arrays: dict, t0: float, t1: float) -> np.ndarray:
    t = log_arrays["t"]
    return (t >= t0) & (t < t1)


def standing_metrics(ep, gate: dict) -> dict:
    """M2 gate metrics over [settle_s, settle_s + duration_s)."""
    L = ep.log.arrays()
    t0, t1 = gate["settle_s"], gate["settle_s"] + gate["duration_s"]
    w = window(L, t0, t1)
    k0 = int(np.argmax(w))
    foot = L["foot_pos"][w]           # (n, 2, 3)
    foot_ref = L["foot_pos"][k0]
    slip = 1000 * np.max(np.linalg.norm(foot[:, :, :2] - foot_ref[None, :, :2], axis=2))
    rise = 1000 * np.max(np.abs(foot[:, :, 2] - foot_ref[None, :, 2]))
    obj = L["obj_rel"][w]
    obj_drift = 1000 * float(np.max(np.linalg.norm(obj - obj[0], axis=1)))
    pz_nom = float(ep.log.pelvis_z[0])
    m = {
        "t_window": [t0, t1],
        "pelvis_z_dev_max_m": float(np.max(np.abs(L["pelvis_z"][w] - pz_nom))),
        "tilt_max_deg": float(np.max(L["tilt_deg"][w])),
        "foot_slip_max_mm": float(slip),
        "foot_rise_max_mm": float(rise),
        "foot_tilt_max_deg": float(np.max(L["foot_tilt_deg"][w])),
        "object_drift_max_mm": obj_drift,
        "object_min_z_m": float(np.min(L["obj_z"][w])),
        "qp_failures": int(np.sum(~L["qp_ok"][w])),
        "tau_ratio_max": float(np.max(L["tau_ratio"][w])),
        "body_limit_activations": int(np.sum(L["body_limit_active"][w])),
        "finger_over_range_max_rad": float(np.max(L["finger_over_range"][w])),
        "nonfoot_floor_contacts": int(np.sum(L["nonfoot_floor"][w])),
        "self_contact_steps": int(np.sum(L["self_contacts"][w] > 0)),
        "com_xy_std_mm": (1000 * np.std(L["com"][w][:, :2], axis=0)).tolist(),
    }
    checks = {
        "no_fall_pelvis": m["pelvis_z_dev_max_m"] <= gate["pelvis_z_tol"],
        "no_fall_tilt": m["tilt_max_deg"] <= gate["tilt_max_deg"],
        "no_foot_slip": m["foot_slip_max_mm"] <= gate["foot_slip_max_mm"],
        "no_foot_lift": m["foot_rise_max_mm"] <= gate["foot_rise_max_mm"] and m["foot_tilt_max_deg"] <= gate["foot_tilt_max_deg"],
        "object_held": m["object_drift_max_mm"] <= gate["object_drift_max_mm"],
        "qp_ok": m["qp_failures"] <= gate["qp_failures_max"],
        "torque_limits": m["tau_ratio_max"] <= 1.0 + 1e-9,
        "joint_limits": m["body_limit_activations"] <= gate["body_limit_activations_max"]
        and m["finger_over_range_max_rad"] <= gate["finger_over_range_max"],
        "no_body_floor_contact": m["nonfoot_floor_contacts"] <= gate["nonfoot_floor_contacts_max"],
    }
    m["checks"] = checks
    m["passed"] = bool(all(checks.values()))
    return m
