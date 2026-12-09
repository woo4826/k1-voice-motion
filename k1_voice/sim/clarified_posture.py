"""Confirm an already commanded stationary posture using only observed, timestamped robot samples."""
import math


def settled_pose(recent, current, desired, neutral_height, neutral_knees, neutral_pitch):
    if not all(math.isfinite(x) for x in (neutral_height, *neutral_knees, neutral_pitch)):
        return None
    observed = [*recent[-7:], current]
    if len(observed) < 7 or observed[-1]["sim_s"] - observed[0]["sim_s"] < .12 - 1e-8:
        return None
    if any(not 0 < b["sim_s"] - a["sim_s"] <= .021 for a, b in zip(observed, observed[1:])):
        return None

    for row in observed:
        numeric = ("sim_s", "z_m", "pitch_goal_rad", "torso_pitch_deg", "roll_deg", "left_knee_deg",
                   "right_knee_deg", "vx_cmd_m_s", "vy_cmd_m_s", "yaw_cmd_rad_s",
                   "vx_m_s", "vy_m_s", "vz_m_s", "yaw_rad_s")
        if not all(math.isfinite(row[key]) for key in numeric):
            return None
        if not (row["left_contact"] == 1 and row["right_contact"] == 1
                and max(abs(row[k]) for k in ("vx_cmd_m_s", "vy_cmd_m_s", "yaw_cmd_rad_s")) < 1e-8
                and math.hypot(row["vx_m_s"], row["vy_m_s"]) < .065
                and abs(row["vz_m_s"]) < .05 and abs(row["yaw_rad_s"]) < .15 and abs(row["roll_deg"]) < 8):
            return None
        knees = [row["left_knee_deg"] - neutral_knees[0], row["right_knee_deg"] - neutral_knees[1]]
        if desired == "crouch":
            if row["state"] != "crouched" or not row["crouch_requested"] or min(knees) < 35 or neutral_height-row["z_m"] < .10:
                return None
        elif desired == "bend":
            pitch = row["torso_pitch_deg"] - neutral_pitch
            if (row["state"] != "standing" or row["crouch_requested"] or pitch < 6
                    or abs(pitch - math.degrees(row["pitch_goal_rad"])) > 3
                    or abs(row["z_m"] - neutral_height) >= .05 or max(map(abs, knees)) >= 18):
                return None
        else:
            return None
    for key, limit in (("z_m", .012), ("torso_pitch_deg", 2.5), ("left_knee_deg", 3.), ("right_knee_deg", 3.)):
        values = [row[key] for row in observed]
        if max(values) - min(values) > limit:
            return None
    return {"kind": desired, "confirmed_sim_s": current["sim_s"], "span_s": current["sim_s"] - observed[0]["sim_s"],
            "samples": len(observed), "height_m": current["z_m"], "torso_pitch_deg": current["torso_pitch_deg"],
            "left_knee_deg": current["left_knee_deg"], "right_knee_deg": current["right_knee_deg"]}
