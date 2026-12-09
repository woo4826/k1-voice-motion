"""Bounded gait support for a queued pivot and the directly following side step."""
import math

from scipy.spatial.transform import Rotation


class TransitionMotion:
    """Use measured support and speed at policy ticks for a single transition."""

    def __init__(self):
        self.phase = None
        self.started = 0.
        self.average = 0.
        self.still_since = None
        self.push_end = None
        self.pushed = False
        self.half_retried = False

    def accept(self, event):
        if event["outcome"] != "applied":
            return
        vx, vy, yaw = event["velocity"]
        kind = event["message"]["kind"]
        previous = self.phase
        self.__init__()
        self.started = event["sim_s"]
        if kind == "brake_turn_ready":
            self.phase = "pivot"
        elif kind == "utterance" and event["intent"]["kind"] == "sequence" and event["intent"]["target"] == "half_turn":
            self.phase = "half_turn_start"
        elif previous == "pivot" and event["intent"]["kind"] == "move" and vy and not vx and not yaw:
            self.phase = "side"

    def command(self, target, game, half_turn=None):
        if self.phase == "half_turn_start":
            return self.half_turn_start(target, game, half_turn)
        if self.phase is None:
            return target
        data = game.data
        vx, vy, yaw = target
        rotation = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
        forward, lateral, _ = rotation.inv().apply(data.qvel[:3])
        yaw_rate = rotation.apply(data.qvel[3:6])[2]
        speed_in_direction = math.copysign(1., yaw or vy) * (yaw_rate if self.phase == "pivot" else lateral)
        self.average += .22 * (speed_in_direction - self.average)
        if data.qpos[2] < .72 or data.xmat[game.torso, 8] < .99:
            self.push_end = None
            return target
        if self.phase == "side":
            if data.time - self.started < .30:
                return target
            boost = .7 * max(0., .145 - self.average)
            return vx, math.copysign(min(.30, abs(vy) + boost), vy), yaw
        touches = game.contacts()
        both = all(foot in touches for foot in game.feet)
        if not both:
            self.still_since = None
            self.push_end = None
        elif self.still_since is None:
            self.still_since = data.time
        if (not self.pushed and self.still_since is not None
                and data.time - self.still_since >= .30 and self.average < .19
                and math.hypot(forward, lateral) < .08):
            self.push_end = data.time + 0.28
            self.pushed = True
        if self.push_end is not None and data.time < self.push_end:
            return vx, math.copysign(.22, yaw), yaw
        return target

    def half_turn_start(self, target, game, half_turn):
        data = game.data
        yaw = target[2]
        pulse = (0., -math.copysign(.22, yaw), yaw)
        upright = data.xmat[game.torso, 8]
        if self.push_end is not None:
            if data.time < self.push_end and data.qpos[2] > .72 and upright > .985:
                return pulse
            self.push_end = self.still_since = None
        age = data.time - self.started
        startup = not self.pushed and age < .9
        recovery = (half_turn is not None and not self.half_retried
                    and age >= 1. and half_turn.progress < math.radians(140))
        if not (startup or recovery):
            self.still_since = None
            return target
        rotation = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
        yaw_rate = math.copysign(1., yaw) * rotation.apply(data.qvel[3:6])[2]
        self.average += .22 * (yaw_rate - self.average)
        contacts = game.contacts()
        if (not all(foot in contacts for foot in game.feet) or math.hypot(*data.qvel[:2]) >= .10
                or data.qpos[2] <= .72 or upright <= .99):
            self.still_since = None
            return target
        if self.still_since is None:
            self.still_since = data.time
        if data.time - self.still_since >= .14 and self.average < .25:
            if recovery:
                self.half_retried = True
            else:
                self.pushed = True
            self.push_end = data.time + .28
            return pulse
        return target
