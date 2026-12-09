"""K1 game controls and MuJoCo actuation."""
from collections import deque
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from onnx.reference import ReferenceEvaluator
import yaml
from scipy.spatial.transform import Rotation
from .._vendor.cyclo_csv_to_npz import get_model_layout

from . import contact_control
from .policy_velocity import PolicyVelocity

WALK_COMMAND = np.array([.45, .25, .70])
SETTLE_SECONDS = .65
LOWERING_SECONDS = 1.4
RISING_SECONDS = 1.5
CROUCH_DROP = .21


class WalkPolicy:
    """The pinned walk_default ONNX with its matching deployment observations."""

    def __init__(self, model, config_path, network_path):
        cfg = yaml.safe_load(config_path.read_text())
        self.joints = cfg["policy_joints"]
        self.pos = np.array([model.joint(name).qposadr.item() for name in self.joints])
        self.vel = np.array([model.joint(name).dofadr.item() for name in self.joints])
        self.motors = np.array([model.actuator(f"{name}_motor").id for name in self.joints])
        props = [cfg["joint_properties"][name] for name in self.joints]
        self.nominal = np.array([joint["default_position"] for joint in props])
        self.kp = np.array([joint["stiffness"] for joint in props])
        self.kd = np.array([joint["damping"] for joint in props])
        action = cfg["actions"]["joint_pos"]
        self.act_scale = np.array(action["scale"])
        self.act_offset = np.array(action["offset"])
        self.act_clip = np.array(action["raw_clip"])
        self.target = self.nominal.copy()
        self.terms = {name: term for name, term in cfg["observations"].items()
                      if isinstance(term, dict)}
        self.frame_history = cfg["observations"].get("use_gym_history", False)
        self.history = {name: deque(maxlen=term["history_length"])
                        for name, term in self.terms.items()}
        self.previous = np.zeros_like(self.nominal)
        self.network = ReferenceEvaluator(str(network_path))
        self.input_name, = self.network.input_names
        self.period = cfg["step_dt"]
        self.policy_velocity = PolicyVelocity(Path(__file__).with_name("static-velocity-model.json"))

    def reset(self):
        for frames in self.history.values():
            frames.clear()
        self.previous.fill(0)
        self.last_was_pivot = False
        self.translation_heading = None
        self.filtered_yaw_rate = 0.

    def walking_observation(self, data, command):
        # The supervisor and telemetry retain the issued command. After a pivot,
        # close a bounded yaw loop during the immediately following translation.
        vx, vy, omega = self.policy_velocity(command)
        moving = abs(vx) + abs(vy) > 1e-6 and abs(omega) < 1e-6
        if moving and (self.last_was_pivot or self.translation_heading is not None):
            rot = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
            yaw = rot.as_euler('xyz')[2]
            yaw_rate = rot.apply(data.qvel[3:6])[2]
            if self.last_was_pivot:
                self.translation_heading = yaw
                self.filtered_yaw_rate = yaw_rate
            self.filtered_yaw_rate += .18 * (yaw_rate - self.filtered_yaw_rate)
            error = math.remainder(self.translation_heading - yaw, 2*math.pi)
            omega = float(np.clip(1.4*error - .25*self.filtered_yaw_rate, -.28, .28))
        elif not moving:
            self.translation_heading = None
        self.last_was_pivot = abs(command[2]) > 1e-6 and abs(command[0])+abs(command[1]) < 1e-6
        return vx, vy, omega

    def update(self, data, command):
        rotation = data.site_xmat[data.model.site("imu").id].reshape(3, 3)
        values = {
            "base_ang_vel": data.sensor("imu_gyro").data,
            "projected_gravity": -rotation[2],
            "velocity_commands": self.walking_observation(data, command),
            "joint_pos_rel": data.qpos[self.pos] - self.nominal,
            "joint_vel_rel": data.qvel[self.vel],
            "last_action": self.previous,
        }
        for name, term in self.terms.items():
            sample = np.asarray(values[name])
            if term["clip"] is not None:
                sample = np.clip(sample, *term["clip"])
            sample = sample * term["scale"]
            frames = self.history[name]
            if not frames:
                frames.extend([sample] * frames.maxlen)
            frames.append(sample)
        groups = self.history.values()
        rows = [frame for batch in (zip(*groups, strict=True) if self.frame_history else groups)
                for frame in batch]
        policy_input = np.concatenate(rows).astype(np.float32)[None, :]
        action, = self.network.run(None, {self.input_name: policy_input})
        self.previous = np.clip(action[0], *self.act_clip.T)
        self.target = self.act_offset + self.act_scale * self.previous

    def motor_torques(self, data, target=None):
        target = self.target if target is None else target
        return self.kp * (target - data.qpos[self.pos]) - self.kd * data.qvel[self.vel]


def rise_progress(elapsed):
    """C2 vertical rise with the same duration, alternating smooth acceleration and cruise."""
    u = min(1., max(0., elapsed / RISING_SECONDS))
    ramp = .2
    if u > 1 - ramp:
        s = 1 - u
        return 1 - .5*(s - ramp/math.pi*math.sin(math.pi*s/ramp))/(1-ramp)
    if u < ramp:
        return .5*(u - ramp/math.pi*math.sin(math.pi*u/ramp))/(1-ramp)
    return (u - .5*ramp)/(1-ramp)


class Crouch:
    def __init__(self, model, data, pd_path):
        self.model = model
        self.data = data
        self.layout = get_model_layout(model)
        cfg = yaml.safe_load(pd_path.read_text())["joint_properties"]
        _, self.feet, _, _ = contact_control.prepare(model, self.layout, cfg)
        self.motors = np.array([model.actuator(f"{name}_motor").id
                                for name in self.layout.joint_names])
        self.seed = np.zeros(len(self.motors))
        self.stance = {foot.side for foot in self.feet}
        self.base = self.layout.root_body_id

    def begin(self):
        self.drop = CROUCH_DROP
        self.initial = self.data.qpos.copy()
        geoms = [foot.geom for foot in self.feet]
        self.anchors = self.data.geom_xpos[geoms].copy()
        self.frames = self.data.geom_xmat[geoms].copy()
        self.support = self.data.subtree_com[self.base, :2].copy()
        self.yaw = Rotation.from_quat(self.initial[3:7], scalar_first=True).as_euler("xyz")[2]
        # Blend arm and leg joint references while both foot contacts stay planted.
        self.bend = self.initial.copy()
        for side in self.stance:
            for joint, angle in (("hip_pitch", -.86), ("knee", 1.76), ("ankle_pitch", -.72),
                                 ("shoulder_pitch", -.15), ("elbow", .95)):
                self.bend[self.model.joint(f"{side}_{joint}_joint").qposadr.item()] = angle
        self.seed[:] = self.data.ctrl[self.motors]

    def update(self, depth):
        data = self.data
        model = self.model
        pose = (1 - depth) * self.initial + depth * self.bend
        pose[2] = self.initial[2] - self.drop * depth
        pose[3:7] = Rotation.from_euler("xyz", [0, .13 * depth * self.drop / CROUCH_DROP, self.yaw]).as_quat(scalar_first=True)
        error = np.empty(model.nv)
        mj.mj_differentiatePos(model, error, 1, data.qpos, pose)
        error[:2] = self.support - data.subtree_com[self.base, :2]
        kp = np.r_[[90, 135, 170, 150, 155, 95], np.full(model.nv-6, 190.)]
        kd = np.r_[[18, 24, 27, 24, 25, 20], np.full(model.nv-6, 26.)]
        self.seed, _ = contact_control.solve_control(
            model, data, self.feet, self.anchors, self.frames, self.stance,
            kp * error - kd * data.qvel, self.seed, self.motors,
        )
        data.ctrl[self.motors] = self.seed


class Game:
    def __init__(self, model, config, network, pd_path, floor=None):
        if model.neq:
            raise ValueError("The scene must have a free base without equality constraints.")
        self.model = model
        self.data = mj.MjData(model)
        self.walk = WalkPolicy(model, config, network)
        self.crouch = Crouch(model, self.data, pd_path)
        self.feet = [foot.geom for foot in self.crouch.feet]
        self.world = {index for index, body in enumerate(model.geom_bodyid) if body == 0}
        self.torso = model.body("torso_link").id
        self.cycle = round(self.walk.period / model.opt.timestep)
        self.floor = floor
        self.reset()

    def reset(self):
        data = self.data
        mj.mj_resetData(self.model, data)
        data.qpos[self.walk.pos] = self.walk.nominal
        mj.mj_forward(self.model, data)
        soles = []
        for foot in self.crouch.feet:
            frame = data.geom_xmat[foot.geom].reshape(3, 3)
            soles.append(np.min(foot.sole @ frame[2]) + data.geom_xpos[foot.geom, 2])
        data.qpos[2] += .002 - min(soles)
        mj.mj_forward(self.model, data)
        self.walk.reset()
        self.command = np.zeros(3)
        self.state = "standing"
        self.transition_start = 0.0
        self.crouch_quiet_start = None
        self.step_count = 0
        self.transitions = []
        self.highest_support = 0.0
        self.fall = None
        if self.floor:
            self.floor.reset()

    def switch(self, state, *, motor_plan=None):
        self.state = state
        self.crouch_quiet_start = None
        self.transition_start = self.data.time
        transition = {"time_s": self.data.time, "state": state}
        if motor_plan is not None:
            transition["motor_plan"] = motor_plan
        self.transitions.append(transition)

    def request(self, key):
        if self.floor and self.floor.request(self, key):
            return
        if key == "c" and self.state == "standing":
            self.switch("preparing to crouch")
        elif key in ("c", "f") and self.state == "crouched":
            self.switch("rising")
        elif key in ("c", "f") and self.state == "preparing to crouch":
            self.switch("standing")
        elif key in ("c", "f") and self.state == "lowering":
            elapsed = self.data.time - self.transition_start
            fraction = np.clip(elapsed / LOWERING_SECONDS, 0., 1.)
            self.switch("rising")
            self.transition_start -= (1 - fraction) * RISING_SECONDS
        elif key == "c" and self.state == "rising":
            elapsed = self.data.time - self.transition_start
            fraction = np.clip(elapsed / RISING_SECONDS, 0., 1.)
            self.switch("lowering")
            self.transition_start -= (1 - fraction) * LOWERING_SECONDS

    def contacts(self):
        return {int(g) for contact in self.data.contact
                for g in contact.geom if g not in self.world
                if any(other in self.world for other in contact.geom)}

    def step(self, intent, *, standing_control=None):
        if self.floor and not self.floor.ready(self):
            return False
        data = self.data
        model = self.model
        elapsed = data.time - self.transition_start
        contact = self.contacts()
        if self.world and any(foot in contact for foot in self.feet):
            points = [c.pos[2] for c in data.contact
                      if any(g in self.feet for g in c.geom)
                      and any(g in self.world for g in c.geom)]
            self.highest_support = max(self.highest_support, *points)
        allowed, minimum_up = self.floor.safety(self.feet) if self.floor else (self.feet, .55)
        unexpected = contact.difference(allowed)
        if self.state != "fallen" and (data.xmat[self.torso, 8] < minimum_up or unexpected):
            self.fall = {
                "state": self.state, "xyz_m": data.qpos[:3].tolist(),
                "torso_up": float(data.xmat[self.torso, 8]),
                "contacts": [model.geom(g).name for g in sorted(contact)],
                "unexpected": [model.geom(g).name for g in sorted(unexpected)],
            }
            self.switch("fallen")
        if self.state == "preparing to crouch":
            # Keep the zero walking command while the existing request owns this state.
            # A switch (including a cancellation) clears its support timer.
            yaw_rate = Rotation.from_quat(data.qpos[3:7], scalar_first=True).apply(data.qvel[3:6])[2]
            quiet = (set(self.feet).issubset(contact) and np.linalg.norm(data.qvel[:3]) < .065
                     and abs(yaw_rate) < .15)
            if not quiet:
                self.crouch_quiet_start = None
            elif self.crouch_quiet_start is None:
                self.crouch_quiet_start = data.time
            stable = self.crouch_quiet_start is not None and data.time-self.crouch_quiet_start >= .12
            if elapsed >= SETTLE_SECONDS and stable:
                if self.floor and self.floor.check_crouch(self, LOWERING_SECONDS, contact_control.blend):
                    return False
                self.crouch.begin()
                self.switch("lowering")
            elif elapsed >= 2.5:
                self.switch("standing")
        if self.state == "lowering" and data.time - self.transition_start >= LOWERING_SECONDS + .05:
            self.switch("crouched")
        if self.state == "rising" and data.time - self.transition_start >= RISING_SECONDS + .15:
            self.walk.reset()
            self.switch("standing")
        if self.floor:
            self.floor.advance(self, contact, intent[0])
            if self.floor.pending is not None:
                return False
        self.command[:] = intent * WALK_COMMAND if self.state == "standing" else 0
        if self.state in ("standing", "preparing to crouch"):
            if self.step_count % self.cycle == 0:
                self.walk.update(data, self.command)
            torque = (self.walk.motor_torques(data) if standing_control is None
                      else standing_control(self.walk))
            data.ctrl[self.walk.motors] = np.clip(
                torque, *model.actuator_ctrlrange[self.walk.motors].T)
        elif self.state in ("lowering", "crouched", "rising"):
            elapsed = data.time - self.transition_start
            depth = 1.0
            if self.state == "lowering":
                depth = contact_control.blend(elapsed, 0, LOWERING_SECONDS)
            elif self.state == "rising":
                depth = 1 - rise_progress(elapsed)
            if self.step_count % 3 == 0:
                self.crouch.update(depth)
        elif not self.floor or not self.floor.apply(data, self.state, self.step_count):
            data.ctrl[:] = 0
        if np.any(data.qfrc_applied) or np.any(data.xfrc_applied):
            raise RuntimeError("External force applied to the game model.")
        mj.mj_step(model, data)
        self.step_count += 1
        return True
