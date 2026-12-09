"""Admit the symmetric squat only when both feet support a common sagittal region."""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .control import CROUCH_DROP


def sole_overlap(stance):
    data = stance.data
    forward = np.array([np.cos(stance.yaw), np.sin(stance.yaw), 0.])
    intervals = []
    for foot in stance.feet:
        basis = data.xmat[foot.body].reshape(3, 3)
        points = foot.corners_body @ basis.T + data.xpos[foot.body]
        projected = points @ forward
        intervals.append((projected.min(), projected.max()))
    overlap = min(end for _, end in intervals) - max(start for start, _ in intervals)
    shorter_sole = min(end - start for start, end in intervals)
    # Both sides get the same pitch/knee target. Require half of each site's
    # shorter projected sole to be shared before commanding that descent.
    accepted = bool(overlap >= 0.5 * shorter_sole)
    return dict(accepted=accepted, reason="aligned_stance" if accepted else "staggered_stance",
                overlap_m=float(overlap), shorter_sole_m=float(shorter_sole))


def prepare_voice_crouch(stance):
    status = sole_overlap(stance)
    # A symmetric nominal knee/hip goal can twist a staggered double support.
    # For a fore-aft foot offset over one quarter of the shorter sole, fit each
    # leg to the captured foot position and frame before committing its depth.
    if status["accepted"] and status["overlap_m"] >= .75 * status["shorter_sole_m"]:
        return status

    status["fit_trigger"] = "asymmetric_double_support"
    attempts = []
    for drop in (CROUCH_DROP, .16, .11):
        result = fit_drop(stance, status, drop)
        attempts.append({key: result[key] for key in ("drop_m", "foot_error_m", "angle_error_deg", "com_error_m")})
        if result["accepted"]:
            return dict(result, attempts=attempts)
    return dict(result, attempts=attempts)


def fit_drop(stance, status, drop):
    model = stance.model
    scratch = mj.MjData(model)
    legs = [model.joint(f"{side}_{axis}_joint") for side in ("left", "right")
            for axis in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    qidx = [joint.qposadr.item() for joint in legs]
    lower, upper = np.asarray([joint.range for joint in legs]).T
    geoms = [f.geom for f in stance.feet]
    target_rot = Rotation.from_matrix(stance.frames.reshape(-1, 3, 3))
    nominal = stance.bend[qidx].copy()
    xy0 = stance.initial[:2].copy()
    scratch.qpos[:] = stance.bend
    scratch.qpos[2] = stance.initial[2] - drop
    scratch.qpos[3:7] = Rotation.from_euler("xyz", [0., .13 * drop / CROUCH_DROP, stance.yaw]).as_quat(scalar_first=True)

    def residual(x):
        scratch.qpos[:2] = x[:2]
        scratch.qpos[qidx] = x[2:]
        mj.mj_kinematics(model, scratch)
        mj.mj_comPos(model, scratch)
        position = scratch.geom_xpos[geoms] - stance.anchors
        frames = Rotation.from_matrix(scratch.geom_xmat[geoms].reshape(-1, 3, 3))
        angles = (target_rot.inv() * frames).as_rotvec()
        return np.r_[position.ravel(), .2 * angles.ravel(),
                     scratch.subtree_com[stance.base, :2] - stance.support,
                     .001 * (x[2:] - nominal)]

    seed = np.r_[xy0, np.clip(nominal, lower + 1e-7, upper - 1e-7)]
    fit = least_squares(residual, seed, bounds=(np.r_[xy0 - .25, lower], np.r_[xy0 + .25, upper]),
                        max_nfev=35, gtol=1e-7)
    error = residual(fit.x)
    xyz_m = float(np.linalg.norm(error[:6].reshape(2, 3), axis=1).max())
    angle_rad = float(np.linalg.norm(error[6:12].reshape(2, 3), axis=1).max() / .2)
    com_m = float(np.linalg.norm(error[12:14]))
    accepted = bool(fit.success and xyz_m <= .008 and angle_rad <= np.deg2rad(4.) and com_m <= .01)
    if accepted:
        stance.bend[qidx] = fit.x[2:]
        stance.drop = drop
    return dict(status, accepted=accepted, reason="fitted_stance" if accepted else "stance_fit_unreachable",
                drop_m=drop, foot_error_m=xyz_m, angle_error_deg=np.rad2deg(angle_rad), com_error_m=com_m,
                solver_evaluations=fit.nfev)
