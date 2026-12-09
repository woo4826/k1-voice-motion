"""Single free-base K1 instance. The host sends decoded events over stdin."""
from contextlib import ExitStack
import csv
import hashlib
import json
import math
import queue
import sys
import threading
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .crouch_stance import prepare_voice_crouch
from .clarified_posture import settled_pose
from ..assets import PD, POLICY, SCENE, require_robot
from ..commands.low_bow import observation as low_bow_observation
from ..commands.morph_runtime import load
from . import contact_control
from .control import WALK_COMMAND, Game
from .game import make_model
from ..commands.supervisor import Supervisor
from .movement_distance import DistanceLimit, HalfTurnLimit
from .transition_motion import TransitionMotion


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


class UpperBody:
    def __init__(self, game):
        self.game = game
        self.indices = [game.walk.joints.index(f"{side}_shoulder_roll_joint") for side in ("left", "right")]
        self.angles = np.zeros(2)
        self.pitch = 0.
        self.hips = [game.model.joint(f"{side}_hip_pitch_joint").qposadr.item()
                     for side in ("left", "right")]
        self.solver_motor_indices = [np.flatnonzero(game.crouch.motors == motor).item()
                                     for motor in game.walk.motors]
        self.bend_active = False
        self.rest_active = False
        self.voice_crouch = False
        self.crouch_generation = None
        self.checked_crouch_generation = None
        self.knees = [game.model.joint(f"{side}_knee_joint").qposadr.item() for side in ("left", "right")]
        self.walk_plant_start = None
        self.rejected_walk_generation = None
        self.upper_joints = [i for i, name in enumerate(game.walk.joints)
                             if any(joint in name for joint in ("shoulder", "elbow", "wrist", "waist", "head"))]
        self.goal = np.zeros(2)
        self.pitch_goal = 0.
        self.ref = game.walk.target.copy()

    def update(self, supervisor):
        dt = self.game.model.opt.timestep
        speed = np.linalg.norm(self.game.data.qvel[:2])
        supported = set(self.game.feet).issubset(self.game.contacts()) and speed < .12
        requested = np.array([supervisor.arms["left"], -supervisor.arms["right"]])
        if supported:
            self.goal = requested
        else:
            self.goal = np.where(requested == 0., 0., self.goal)
        data = self.game.data
        walk_hold = supervisor.walk_hold and self.rejected_walk_generation != supervisor.generation
        if self.rest_active and walk_hold and (not set(self.game.feet).issubset(self.game.contacts())
                                              or data.qpos[2] < .70 or data.xmat[self.game.torso, 8] < .985):
            self.rejected_walk_generation = supervisor.generation
            self.rest_active = self.bend_active = walk_hold = False
            self.game.walk.reset()
        # Capture stance anchors only after both feet have settled following a pivot.
        pivot_ready = supervisor.pivot_hold and abs(data.qvel[5]) < .12
        ready = (walk_hold or pivot_ready) and supported and speed < .055 and data.qpos[2] >= .72 and data.xmat[self.game.torso, 8] > .99
        if ready:
            if self.walk_plant_start is None:
                self.walk_plant_start = data.time
        else:
            self.walk_plant_start = None
        anchored = self.walk_plant_start is not None and data.time - self.walk_plant_start >= .06
        hold = supervisor.pivot_hold or walk_hold
        can_plant = anchored and abs(data.qvel[5]) < .18 and not np.any(self.angles)
        if not self.bend_active and supported and (supervisor.pitch or can_plant):
            self.game.crouch.begin()
            self.bend_active = True
            self.rest_active = can_plant
        if self.bend_active:
            self.pitch_goal = supervisor.pitch
        self.angles += np.clip(self.goal - self.angles, -1.4 * dt, 1.4 * dt)
        self.pitch += np.clip(self.pitch_goal - self.pitch, -.36 * dt, .36 * dt)
        if self.bend_active and not self.pitch and supported and not hold:
            pelvis_q = self.game.data.qpos[3:7]
            current_pitch = Rotation.from_quat(pelvis_q, scalar_first=True).as_euler("xyz")[1]
            if abs(current_pitch) < .04:
                self.bend_active = False
                self.rest_active = False
                self.game.walk.reset()
        return np.any(self.angles) or self.bend_active

    def sync_crouch(self, supervisor):
        game = self.game
        if supervisor.crouch:
            if (game.state in ("standing", "rising") and not self.bend_active
                    and self.crouch_generation != supervisor.generation):
                game.request("c")
                self.voice_crouch = True
                self.crouch_generation = supervisor.generation
            if game.state == "lowering" and self.checked_crouch_generation != self.crouch_generation:
                self.checked_crouch_generation = self.crouch_generation
                status = prepare_voice_crouch(game.crouch)
                if not status["accepted"]:
                    game.request("f")
                return dict(status, generation=supervisor.generation, sim_s=game.data.time)
        elif self.voice_crouch:
            if game.state in ("preparing to crouch", "lowering", "crouched"):
                game.request("f")
            if game.state in ("standing", "fallen"):
                self.voice_crouch = False

    def motor_torques(self, policy):
        if self.bend_active:
            return self.contact_torques(policy)
        self.ref[:] = policy.target
        moving = self.angles != 0.
        indices = np.array(self.indices)[moving]
        self.ref[indices] = policy.nominal[indices] + self.angles[moving]
        return policy.motor_torques(self.game.data, self.ref)

    def contact_torques(self, policy):
        stance = self.game.crouch
        model, data = self.game.model, self.game.data
        if self.game.step_count % 3 == 0:
            pose = stance.initial.copy()
            if self.rest_active:
                pose[policy.pos[self.upper_joints]] = policy.nominal[self.upper_joints]
            pose[self.hips] -= self.pitch
            pose[3:7] = Rotation.from_euler("xyz", [0, self.pitch, stance.yaw]).as_quat(scalar_first=True)
            pose[policy.pos[self.indices]] += self.angles
            self.ref[:] = pose[policy.pos]
            error = np.empty(model.nv)
            mj.mj_differentiatePos(model, error, 1., data.qpos, pose)
            error[:2] = stance.support - data.subtree_com[stance.base, :2]
            kp = np.r_[[125, 155, 170, 170, 170, 95], np.full(model.nv - 6, 190.)]
            kd = np.r_[[24, 28, 25, 28, 29, 20], np.full(model.nv - 6, 26.)]
            stance.seed, _ = contact_control.solve_control(
                model, data, stance.feet, stance.anchors, stance.frames, stance.stance,
                kp * error - kd * data.qvel, stance.seed, stance.motors,
            )
        return stance.seed[self.solver_motor_indices]


def receive(inbox):
    try:
        for line in sys.stdin:
            inbox.put(json.loads(line))
    finally:
        inbox.put({"kind": "disconnect"})


def sample(game, upper, supervisor, origin, start, wrists):
    data = game.data
    rotation = Rotation.from_quat(data.qpos[3:7], scalar_first=True)
    yaw = rotation.as_euler("xyz")[2]
    vx, vy, vz = data.qvel[:3]
    c, s = math.cos(yaw), math.sin(yaw)
    torso = Rotation.from_matrix(data.xmat[game.torso].reshape(3, 3)).as_euler("xyz")
    contact = game.contacts()
    error = data.qpos[game.walk.pos] - game.walk.nominal
    upper_joints = [i for i, name in enumerate(game.walk.joints)
                    if any(joint in name for joint in ("shoulder", "elbow", "wrist", "waist", "head"))]
    return {
        "wall_s": time.monotonic() - start if start is not None else data.time - origin,
        "sim_s": data.time,
        "state": game.state,
        "generation": supervisor.generation,
        "x_m": data.qpos[0], "y_m": data.qpos[1], "z_m": data.qpos[2],
        "world_vx_m_s": vx, "world_vy_m_s": vy, "vz_m_s": vz,
        "vx_m_s": c * vx + s * vy, "vy_m_s": -s * vx + c * vy,
        "yaw_rad": yaw, "yaw_rad_s": rotation.apply(data.qvel[3:6])[2],
        "roll_deg": math.degrees(torso[0]), "pitch_deg": math.degrees(torso[1]),
        "left_contact": int(game.feet[0] in contact), "right_contact": int(game.feet[1] in contact),
        "upper_error_deg": math.degrees(np.max(np.abs(error[upper_joints]))),
        "left_wrist_m": data.xpos[wrists[0], 2], "right_wrist_m": data.xpos[wrists[1], 2],
        "torso_pitch_deg": math.degrees(math.atan2(-data.xmat[game.torso, 6],
                                    math.hypot(data.xmat[game.torso, 0], data.xmat[game.torso, 3]))),
        "left_knee_deg": math.degrees(data.qpos[upper.knees[0]]),
        "right_knee_deg": math.degrees(data.qpos[upper.knees[1]]),
        "crouch_requested": int(supervisor.crouch),
        "left_goal_rad": upper.goal[0], "right_goal_rad": upper.goal[1], "pitch_goal_rad": upper.pitch_goal,
        "left_ref_rad": upper.ref[upper.indices[0]], "right_ref_rad": upper.ref[upper.indices[1]],
        "vx_cmd_m_s": game.command[0], "vy_cmd_m_s": game.command[1], "yaw_cmd_rad_s": game.command[2],
    }


def run(output, duration, events=None):
    """Run the K1 loop with replay events or read live utterances from stdin."""
    require_robot()
    _, status = load()
    if not status["enabled"]:
        raise RuntimeError("Install both pinned Korean tokenizer packages before running the controller.")
    write_json(output / "morph-runtime.json", status)

    model = make_model(SCENE, "flat")
    config = POLICY / "params/sim2real.yaml"
    network = POLICY / "exported/policy.onnx"
    game = Game(model, config, network, PD)
    upper = UpperBody(game)
    supervisor = Supervisor(plant_after_pivot=True, plant_after_walk=True)
    supervisor.semantic_profile = "movement"

    transition, velocity = TransitionMotion(), supervisor.velocity
    limit_short_distance = True
    distance_limit = None
    half_turn = None
    dt = model.opt.timestep
    wrists = [model.body(f"{side}_wrist_roll_rubber_hand").id for side in ("left", "right")]
    warmup = round(1.5 / dt)
    for _ in range(warmup):
        game.step(np.zeros(3))
    if game.fall:
        raise RuntimeError(f"Standing warmup failed: {game.fall}")
    neutral_height = float(game.data.qpos[2])
    neutral_knees = game.data.qpos[upper.knees].copy()
    neutral_pitch = math.degrees(math.atan2(-game.data.xmat[game.torso, 6],
                                           math.hypot(game.data.xmat[game.torso, 0], game.data.xmat[game.torso, 3])))
    stand_owner = None
    stand_quiet = None
    origin = game.data.time
    start = None
    clock_pending = False
    motion_feed = False
    inbox = queue.SimpleQueue()
    timeline = events if events is not None else []
    index = 0
    if events is not None:
        (output / "events.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2) + "\n")
    else:
        threading.Thread(target=receive, args=(inbox,), daemon=True).start()
        write_json(output / "ready.json", {"wall_clock": "CLOCK_MONOTONIC", "sim_s": origin})
        packet = inbox.get()
        if packet["kind"] != "start":
            raise RuntimeError("Expected host to start the live clock")
        clock_pending = packet.get("clock_mode") == "first_observation"
        if not clock_pending:
            start = packet["monotonic"]
        supervisor.use_model = packet.get("semantic", False)
        supervisor.semantic_profile = packet.get("semantic_profile", "standard")
        limit_short_distance = packet.get("movement_distance", False)
        supervisor.plant_after_pivot = packet.get("plant_after_pivot", False)
        supervisor.plant_after_walk = packet.get("plant_after_walk", False)
        motion_feed = packet.get("motion_feed", False)
    rows, poses, velocities, references = [], [], [], []
    finish_at = None
    braking_started = settled_since = braking_generation = None
    supported_policy_samples = 0
    with ExitStack() as files:
        stream = files.enter_context((output / "decisions.jsonl").open("w"))
        commands = files.enter_context((output / "policy-commands.jsonl").open("w"))
        feed = files.enter_context((output / "motion-feed.jsonl").open("w", buffering=1)) if motion_feed else None
        posture_status = files.enter_context((output / "posture-status.jsonl").open("w", buffering=1))
        previous_command = None
        def dispatch(message):
            nonlocal finish_at, distance_limit, half_turn
            wall = time.monotonic() - start if start is not None else elapsed
            pose = None
            if supervisor.use_model and message["kind"] == "utterance":
                pose = {
                    "state": game.state,
                    "torso_pitch_rad": float(Rotation.from_matrix(game.data.xmat[game.torso].reshape(3, 3))
                                            .as_euler("xyz")[1]),
                    "shoulder_roll_rad": [float(game.data.qpos[game.walk.pos[i]]) for i in upper.indices],
                }
            if (message["kind"] == "utterance" and supervisor.semantic_profile == "movement"
                    and (supervisor.crouch or supervisor.pitch > .04)
                    and not any(supervisor.velocity) and not any(game.command)
                    and not any(supervisor.arms.values()) and rows):
                measured = sample(game, upper, supervisor, origin, start, wrists)
                desired = "crouch" if supervisor.crouch else "bend"
                confirmed = settled_pose(rows, measured, desired, neutral_height, np.degrees(neutral_knees), neutral_pitch)
                if confirmed is not None:
                    pose = dict(pose or {}, settled_posture=confirmed)
            if supervisor.semantic_profile == "movement" and message["kind"] == "utterance":
                data = game.data
                pose = dict(pose or {}, low_bow=low_bow_observation(
                    game.state, supervisor.crouch, neutral_height-data.qpos[2], data.qpos[upper.knees]-neutral_knees,
                    all(f in game.contacts() for f in game.feet), np.linalg.norm(data.qvel[:2]),
                    Rotation.from_quat(data.qpos[3:7], scalar_first=True).apply(data.qvel[3:6])[2],
                    data.xmat[game.torso, 8]))
            event = supervisor.dispatch(message, wall, game.data.time, tuple(game.command), pose)
            transition.accept(event)
            if limit_short_distance and event["outcome"] == "applied":
                distance_limit = DistanceLimit.from_intent(event, game.data.qpos[:7])
                intent = event["intent"]
                half_turn = None
                if intent["kind"] == "sequence" and intent["target"] == "half_turn":
                    half_turn = HalfTurnLimit(HalfTurnLimit.yaw(game.data.qpos),
                                              math.copysign(1., event["velocity"][2]))
            if message["kind"] == "disconnect" and message.get("source") == "panel":
                finish_at = game.data.time + 3.
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
            stream.flush()

        for tick in range(round(duration / dt)):
            elapsed = tick * dt
            if finish_at is not None and game.data.time >= finish_at:
                break
            if start is not None:
                wait = start + elapsed - time.monotonic()
                if wait > 0.:
                    time.sleep(wait)
            while index < len(timeline) and timeline[index]["at_s"] <= elapsed + 1e-9:
                message = timeline[index]
                index += 1
                dispatch(message)
            while not inbox.empty():
                dispatch(inbox.get_nowait())
            if supervisor.stand_walk is None:
                stand_owner = None
            else:
                data = game.data
                owner = (supervisor.active, supervisor.generation)
                if owner != stand_owner:
                    stand_owner = owner
                    stand_start = data.time
                    stand_xy = data.qpos[:2].copy()
                    stand_quiet = None
                    stand_control_quiet = None
                is_bow = supervisor.stand_walk.kind == "torso"
                standing = game.state == "standing"
                speed = np.linalg.norm(data.qvel[:2])
                yaw = Rotation.from_quat(data.qpos[3:7], scalar_first=True).apply(data.qvel[3:6])[2]
                displacement = np.linalg.norm(data.qpos[:2] - stand_xy)
                # Count physically neutral samples near the end of rising for an
                # already reserved bow. Handover waits for the standing controller.
                stable = ((standing or (is_bow and game.state == "rising"))
                          and not np.any(game.command)
                          and not supervisor.crouch and not any(supervisor.arms.values())
                          and not supervisor.pitch and speed < .065 and abs(yaw) < .15
                          and abs(data.qpos[2] - neutral_height) < .045
                          and max(abs(data.qpos[upper.knees] - neutral_knees)) < .30
                          and data.xmat[game.torso, 8] > math.cos(math.radians(6))
                          and all(f in game.contacts() for f in game.feet))
                if not stable:
                    stand_quiet = None
                elif stand_quiet is None:
                    stand_quiet = data.time
                if not (stable and standing):
                    stand_control_quiet = None
                elif stand_control_quiet is None:
                    stand_control_quiet = data.time
                elapsed_stand = 0. if stand_quiet is None else data.time - stand_quiet
                elapsed_control = 0. if stand_control_quiet is None else data.time - stand_control_quiet
                if displacement > .18 or data.time - stand_start >= 3.5:
                    dispatch(dict(kind="stand_walk_timeout", sequence_id=owner[0], generation=owner[1],
                                  displacement_m=float(displacement)))
                elif elapsed_stand >= .24 and (not is_bow or elapsed_control >= .12):
                    dispatch(dict(kind="stand_walk_ready", sequence_id=owner[0], generation=owner[1],
                                  stable_for_s=elapsed_stand, standing_control_s=elapsed_control,
                                  displacement_m=float(displacement),
                                  speed_m_s=float(speed), yaw_rad_s=float(yaw)))
            if supervisor.brake_turn is None:
                braking_generation = None
            else:
                data = game.data
                if braking_generation != supervisor.generation:
                    braking_generation = supervisor.generation
                    braking_started = data.time
                    settled_since = None
                    supported_policy_samples = 0
                contacts = game.contacts()
                speed = math.hypot(*data.qvel[:2])
                yaw_rate = Rotation.from_quat(data.qpos[3:7], scalar_first=True).apply(data.qvel[3:6])[2]
                upright = data.xmat[game.torso, 8] > math.cos(math.radians(8))
                stable = (all(foot in contacts for foot in game.feet)
                          and speed < .055 and abs(yaw_rate) < .12 and data.qpos[2] >= .72 and upright)
                # Confirm loaded, stationary feet across full 50 Hz actuator periods.
                # Release between policy ticks so the last zero-command sample has
                # actually been applied in this generation before starting the pivot.
                policy_tick = game.step_count % game.cycle == 0
                if not stable or np.any(game.command):
                    settled_since = None
                    supported_policy_samples = 0
                else:
                    if settled_since is None:
                        settled_since = data.time
                    if policy_tick:
                        supported_policy_samples += 1
                full_periods = (supported_policy_samples - 1) * game.cycle * dt
                if (settled_since is not None and data.time - settled_since >= .12
                        and full_periods >= .12 - 1e-9 and not policy_tick):
                    dispatch(dict(kind="brake_turn_ready", generation=braking_generation, sequence_id=supervisor.active,
                                  stable_for_s=data.time-settled_since, speed_m_s=speed,
                                  yaw_rad_s=float(yaw_rate)))
                elif data.time - braking_started >= 3.0:
                    dispatch(dict(kind="brake_turn_timeout", generation=braking_generation,
                                  sequence_id=supervisor.active))
            if supervisor.stop_at is not None:
                due = game.data.time >= supervisor.stop_at
                if half_turn is not None:
                    reached, observation = half_turn.measure(game.data.qpos, game.data.qvel)
                    if reached or due:
                        dispatch(dict(kind="scheduled_stop", trigger="heading" if reached else "timeout", **observation))
                elif distance_limit is None:
                    if due:
                        dispatch({"kind": "scheduled_stop"})
                else:
                    reached, observation = distance_limit.measure(game.data.qpos[:2], game.data.qvel[:2], game.data.time)
                    if reached or due:
                        dispatch(dict(kind="scheduled_stop", trigger="distance" if reached else "timeout", **observation))
            if supervisor.model_request:
                _, job = supervisor.model_request
                if time.monotonic() - start >= job["deadline_wall_s"]:
                    dispatch({"kind": "model_result", "id": job["id"], "generation": job["generation"],
                              "error": "classification deadline exceeded"})
            upper_active = upper.update(supervisor)
            posture_result = upper.sync_crouch(supervisor)
            if posture_result is not None:
                posture_result["wall_s"] = elapsed
                posture_status.write(json.dumps(posture_result) + "\n")
            if game.step_count % game.cycle == 0:
                velocity = transition.command(supervisor.velocity, game, half_turn)
            intent = np.asarray(velocity) / WALK_COMMAND
            if upper_active:
                intent[:] = 0.
            if game.step_count % game.cycle == 0:
                command = tuple(intent * WALK_COMMAND)
                control = "contact" if upper.bend_active else "policy"
                if (supervisor.generation, command, control) != previous_command:
                    previous_command = supervisor.generation, command, control
                    commands.write(json.dumps({
                        "generation": supervisor.generation, "velocity": command,
                        "sim_s": game.data.time, "wall_s": time.monotonic() - start if start is not None else elapsed,
                        "standing_control": control,
                    }) + "\n")
            if tick % round(.02 / dt) == 0:
                if clock_pending:
                    # No input producer is open yet. Read an actual physical state with its
                    # absolute monotonic observation time, then express it in the new epoch.
                    measurement = sample(game, upper, supervisor, origin, 0., wrists)
                    start = measurement["wall_s"]
                    measurement["wall_s"] -= start
                    clock_pending = False
                    ack = output / "clock-start.json"
                    tmp = ack.with_suffix(".tmp")
                    write_json(tmp, {"clock": "CLOCK_MONOTONIC", "monotonic": start,
                                     "sim_s": measurement["sim_s"], "first_tick": tick,
                                     "generation": measurement["generation"],
                                     "qpos": game.data.qpos.tolist()})
                    tmp.replace(ack)
                else:
                    measurement = sample(game, upper, supervisor, origin, start, wrists)
                rows.append(measurement)
                if feed is not None:
                    feed.write(json.dumps({key: measurement[key] for key in
                                          ("wall_s", "vx_m_s", "vy_m_s", "yaw_rad_s")}) + "\n")
                poses.append(game.data.qpos.copy())
                velocities.append(game.data.qvel.copy())
                references.append(upper.ref.copy())
            game.step(intent, standing_control=upper.motor_torques)
            if game.fall:
                break

    with (output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / "trajectory.npz", qpos=poses, qvel=velocities, joint_ref=references)
    write_json(output / "model.json", {
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in (SCENE, SCENE.parent / "k1.xml", config, network, PD)},
        "physics_period_s": dt, "control_period_s": game.walk.period,
        "qpos": ["x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"] + [
            model.joint(j).name + "_rad" for j in range(1, model.njnt)
        ],
        "policy_joints": game.walk.joints,
        "policy_qpos_indices": game.walk.pos.tolist(),
        "nominal_rad": game.walk.nominal.tolist(),
        "feet": [model.geom(g).name for g in game.feet],
        "constraints": model.neq, "external_forces": 0, "resets_after_start": 0,
        "mujoco": mj.__version__,
    })
    write_json(output / "physics.json", {
        "state": game.state, "fall": game.fall, "samples": len(rows), "wall_origin": start,
        "sim_origin": origin, "duration_s": rows[-1]["sim_s"] - origin,
        "wall_end_s": rows[-1]["wall_s"],
    })
