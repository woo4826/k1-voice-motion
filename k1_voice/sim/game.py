"""Play K1 Rev.2 in a MuJoCo window, or replay the same key events headlessly."""
import argparse
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .control import Game


def make_model(path, course):
    if course == "flat":
        return mj.MjModel.from_xml_path(str(path))
    spec = mj.MjSpec.from_file(str(path))
    box = mj.mjtGeom.mjGEOM_BOX
    ramp_angle = .075
    height = 1.2 * np.sin(ramp_angle)
    spec.worldbody.add_geom(name="ramp", type=box, pos=[1.30, 0, height / 2 - .014],
                            size=[.60, .75, .014], euler=[0, -ramp_angle, 0],
                            rgba=[.25, .47, .63, 1])
    spec.worldbody.add_geom(name="deck", type=box, pos=[2.20, 0, height / 2],
                            size=[.30, .75, height / 2], rgba=[.25, .47, .63, 1])
    spec.worldbody.add_geom(name="downramp", type=box, pos=[3.10, 0, height / 2 - .014],
                            size=[.60, .75, .014], euler=[0, ramp_angle, 0],
                            rgba=[.25, .47, .63, 1])
    spec.worldbody.add_geom(name="step", type=box, pos=[4.3, 0, .0175],
                            size=[.33, .75, .0175], rgba=[.61, .50, .26, 1])
    spec.worldbody.add_geom(name="obstacle", type=box, pos=[5.15, 0, .22],
                            size=[.18, .28, .22], rgba=[.77, .35, .19, 1])
    return spec.compile()


class Keyboard:
    MAPS = {"WASD": ("w", "s", "a", "d"), "arrows": ("up", "down", "left", "right")}

    def __init__(self, game, layout, live_log=None):
        self.game = game
        self.layout = layout
        self.held = set()
        self.events = []
        self.live_log = live_log

    def log_live(self, event):
        if self.live_log is not None:
            with self.live_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")

    def record(self, kind, key=None):
        event = {"time_s": self.game.data.time, "kind": kind}
        if key is not None:
            event["key"] = key
        self.events.append(event)
        self.log_live(event)

    def clear(self):
        self.held.clear()

    def focus_lost(self):
        self.record("focus_lost")
        self.clear()

    def press(self, key):
        self.record("press", key)
        if key == "tab":
            self.layout = "arrows" if self.layout == "WASD" else "WASD"
            self.clear()
        elif key == "space":
            self.clear()
        elif key == "r":
            self.game.reset()
            self.clear()
        else:
            self.held.add(key)
            self.game.request(key)

    def release(self, key):
        self.record("release", key)
        self.held.discard(key)

    def intent(self):
        forward, back, left, right = self.MAPS[self.layout]
        return np.array([
            int(forward in self.held) - int(back in self.held),
            int(left in self.held) - int(right in self.held),
            int("q" in self.held) - int("e" in self.held),
        ])


class Trace:
    def __init__(self, game, keys, path):
        self.game = game
        self.keys = keys
        self.path = path
        self.rows = []
        self.poses = []
        self.velocities = []

    def log_state(self):
        if self.keys.live_log is None:
            return
        game = self.game
        check = game.floor.pending[0] if game.floor and game.floor.pending else None
        blocked = game.floor.rejected if game.floor else None
        status = (game.state, game.transition_start, check, blocked)
        if status != getattr(self, "last_status", None):
            self.keys.log_live({"time_s": game.data.time, "kind": "state", "state": game.state,
                                "checking": check, "blocked": blocked, "fall": game.fall})
            self.last_status = status

    def sample(self):
        game = self.game
        d = game.data
        self.rows.append({
            "time_s": d.time, "state": game.state, "xyz_m": d.qpos[:3].tolist(),
            "velocity_m_s": d.qvel[:3].tolist(), "command": game.command.tolist(),
            "torso_up": float(d.xmat[game.torso, 8]),
            "contacts": [game.model.geom(g).name for g in sorted(game.contacts())],
            "highest_support_m": game.highest_support,
            "surfaces": sorted({game.model.geom(int(g)).name
                                for c in d.contact if any(k in game.feet for k in c.geom)
                                for g in c.geom if g in game.world}),
        })
        if game.floor and game.state in ("lying down", "prone", "crawling prone",
                                         "replanting hands", "lifting from prone", "recovering", "blink recovery"):
            self.rows[-1].update(game.floor.clearances(d))
        self.poses.append(d.qpos.copy())
        self.velocities.append(d.qvel.copy())

    def save(self):
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "events.json").write_text(json.dumps(self.keys.events, indent=2) + "\n")
        (self.path / "trace.json").write_text(json.dumps(self.rows, indent=2) + "\n")
        summary = {
            "transitions": self.game.transitions, "samples": len(self.rows),
            "final_state": self.game.state, "highest_support_m": self.game.highest_support,
            "fall": self.game.fall,
            "external_forces": 0, "equality_constraints": self.game.model.neq,
        }
        (self.path / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        np.savez(self.path / "sim-trace.npz", qpos=self.poses, qvel=self.velocities)
        print(json.dumps(summary), flush=True)


def run(game, keys, trace, events, render=None):
    model, data = game.model, game.data
    duration = events["duration"] if events else float("inf")
    timeline = iter(events["keys"] if events else [])
    event = next(timeline, None)
    sample_steps = round(.02 / model.opt.timestep)

    def step():
        nonlocal event
        while event and event[0] <= data.time + 1e-8:
            if event[1] == "focus_lost":
                keys.focus_lost()
            elif event[1] == "up":
                keys.release(event[2])
            elif event[1] == "down":
                keys.press(event[2])
            else:
                raise ValueError(f"Unknown key event: {event[1]}")
            event = next(timeline, None)
        if game.step(keys.intent()):
            if game.step_count % sample_steps == 0:
                trace.sample()
        elif render is None:
            time.sleep(.001)
        trace.log_state()

    if render is None:
        while data.time + 1e-9 < duration and game.state != "fallen":
            step()
    else:
        window(game, keys, step, duration, render)

def window(game, keys, step, duration, artifact):
    from mujoco.glfw import glfw

    if not glfw.init():
        raise RuntimeError("Could not open the MuJoCo display.")
    title = "K1 | Floor Motion Experiment" if game.floor else "K1 | Keyboard Walk"
    if game.floor and game.floor.preview:
        title = "K1 | Floor Motion Experiment (Support Check)"
    elif (game.floor and "lift_after_repeat" in game.floor.motions
          and game.floor.repeat_recovery_settle_seconds == 0):
        title = "K1 | Floor Motion Experiment (Fast Recovery)"
    handle = glfw.create_window(1060, 700, title, None, None)
    if not handle:
        glfw.terminate()
        raise RuntimeError("Could not create the game window.")
    glfw.make_context_current(handle)
    glfw.swap_interval(1)
    interval = game.model.opt.timestep
    model, data = game.model, game.data
    camera = mj.MjvCamera()
    camera.distance = 2.6
    camera.elevation = -18
    ramp = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "ramp")
    course = "Terrain" if ramp >= 0 else "Flat"
    opts = mj.MjvOption()
    opts.geomgroup[3] = 0
    scene = mj.MjvScene(model, maxgeom=2500)
    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
    special = {
        glfw.KEY_UP: "up", glfw.KEY_DOWN: "down",
        glfw.KEY_LEFT: "left", glfw.KEY_RIGHT: "right",
        glfw.KEY_SPACE: "space", glfw.KEY_TAB: "tab",
    }

    def key_event(handle, key, _scan, action, _mods):
        if key == glfw.KEY_ESCAPE and action == glfw.PRESS:
            glfw.set_window_should_close(handle, True)
        label = special.get(key, chr(key).lower() if glfw.KEY_A <= key <= glfw.KEY_Z else "")
        if label and action == glfw.PRESS:
            keys.press(label)
        if label and action == glfw.RELEASE:
            keys.release(label)

    glfw.set_key_callback(handle, key_event)
    glfw.set_window_focus_callback(handle, lambda _window, focused: None if focused else keys.focus_lost())
    try:
        clock = time.monotonic()
        remainder = 0.
        while not glfw.window_should_close(handle):
            glfw.poll_events()
            now = time.monotonic()
            remainder += min(now - clock, .06)
            while remainder >= interval and data.time + 1e-9 < duration:
                step()
                remainder -= interval
            clock = now
            width, height = glfw.get_framebuffer_size(handle)
            viewport = mj.MjrRect(0, 0, width, height)
            height = np.clip(.56 * data.qpos[2] + .11, .19, .55) if game.floor else .55
            camera.lookat[:] = np.r_[data.qpos[:2], height]
            yaw = np.arctan2(data.xmat[game.torso, 3], data.xmat[game.torso, 0])
            camera.azimuth = np.rad2deg(yaw) + 24
            mj.mjv_updateScene(model, data, opts, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
            mj.mjr_render(viewport, scene, context)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPLEFT, viewport,
                           f"{course} | {game.state.title()}\n{keys.layout}  Move\nQ / E   Turn",
                           "C   Crouch / stand\nTab   Switch keys\nSpace   Stop", context)
            if game.floor:
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOPRIGHT,
                               viewport, game.floor.help_lines, "", context)
            if game.state == "fallen":
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT,
                               viewport, "R   Restart", "", context)
            if data.time + 1e-9 >= duration:
                from PIL import Image

                pixels = np.empty((height, width, 3), dtype=np.uint8)
                mj.mjr_readPixels(pixels, None, viewport, context)
                Image.fromarray(pixels[::-1]).save(artifact)
                break
            glfw.swap_buffers(handle)
    finally:
        context.free()
        glfw.destroy_window(handle)
        glfw.terminate()
