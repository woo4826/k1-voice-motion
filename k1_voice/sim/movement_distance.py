"""Estimate short-translation distance from the simulator's local odometry."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation


SHORT_TRANSLATION_M = .32
BRAKE_DECELERATION_M_S2 = .85
MIN_DRIVE_S = .95


@dataclass(frozen=True)
class DistanceLimit:
    origin: np.ndarray
    direction: np.ndarray
    start_s: float

    @classmethod
    def from_intent(cls, event, base_pose):
        vx, vy, yaw = event["velocity"]
        intent = event["intent"]
        if intent["kind"] != "sequence" or intent.get("after_s") is None or yaw or not (vx or vy):
            return None
        # MuJoCo's free-joint quaternion uses w, x, y, z; scipy uses x, y, z, w.
        rotation = Rotation.from_quat(base_pose[[4, 5, 6, 3]]).as_matrix()
        world_direction = rotation[:2, :2] @ [vx, vy]
        return cls(base_pose[:2].copy(), world_direction / np.linalg.norm(world_direction), event["sim_s"])

    def measure(self, position, velocity, sim_s):
        progress = float((position - self.origin) @ self.direction)
        speed = max(0., float(velocity @ self.direction))
        braking = speed**2 / (2. * BRAKE_DECELERATION_M_S2)
        due = sim_s - self.start_s >= MIN_DRIVE_S and progress + braking >= SHORT_TRANSLATION_M
        return due, {"distance_goal_m": SHORT_TRANSLATION_M, "distance_observed_m": progress,
                     "projected_braking_m": braking}


@dataclass
class HalfTurnLimit:
    previous_yaw: float
    sign: float
    progress: float = 0.

    @staticmethod
    def yaw(pose):
        w, x, y, z = pose[3:7]
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def measure(self, pose, velocity):
        heading = self.yaw(pose)
        self.progress += self.sign * math.remainder(heading - self.previous_yaw, math.tau)
        self.previous_yaw = heading
        rotation = Rotation.from_quat(pose[3:7], scalar_first=True)
        speed = max(0., self.sign * rotation.apply(velocity[3:6])[2])
        coast = min(.20, .19 * speed)
        return self.progress + coast >= math.pi, {
            "turn_goal_deg": 180., "turn_observed_deg": math.degrees(self.progress),
            "projected_coast_deg": math.degrees(coast),
        }
