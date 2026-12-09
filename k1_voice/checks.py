"""Verify the documented physical outcomes of the four example dialogues."""
import csv
import json
import math

import numpy as np

from .assets import ROOT


CASES = {
    'f4-left': ('half_left','short_forward','stand'),
    'm4-right': ('half_right','right_small','stand'),
    'f4-switch': ('left_arm','right_arm','stand'),
    'm4-bow': ('crouch','bend','stand'),
}


def read(path):
    return json.loads(path.read_text())


def classify(event):
    intent = event['intent']
    kind, goal = intent['kind'], intent['target']
    if event['outcome'] != 'applied' or kind in ('ignore','clarify','hold'):
        return None
    if goal == 'half_turn':
        return 'half_left' if intent['velocity'][2] > 0 else 'half_right'
    if kind == 'sequence' and goal == 'short_forward':
        return goal
    if kind == 'arm' and len(intent['sides']) == 1:
        return intent['sides'][0] + ('_small' if goal == 'single_small' else '_arm')
    if kind == 'torso':
        return goal
    if kind == 'stop_and_stand':
        return event.get('reserved_posture') or 'stand'
    return kind


def verify(folder, case):
    expected = CASES[case]
    plan = read(ROOT / 'examples' / case / 'timeline.json')
    with (folder/'trajectory.csv').open() as source:
        rows = list(csv.DictReader(source))
    with np.load(folder/'trajectory.npz',allow_pickle=False) as archive:
        joints = archive['qpos']
        if not np.isfinite(joints).all() or not np.isfinite(archive['qvel']).all():
            raise ValueError('The joint trace contains non-finite values.')
    if len(joints) != len(rows):
        raise ValueError('The angle and trajectory traces have different lengths.')
    names = read(folder/'model.json')['qpos']
    arm_indices = [names.index(f'{side}_shoulder_roll_joint_rad') for side in ('left','right')]
    arms = np.degrees(joints[:,arm_indices])
    t = np.array([float(row['wall_s']) for row in rows])

    def field(key):
        values = np.array([float(row[key]) for row in rows])
        if not np.isfinite(values).all():
            raise ValueError(f'The body trace contains non-finite values in {key}.')
        return values

    events = [json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    goals = [row for row in events if row['message']['kind'] == 'utterance' and classify(row) is not None]
    standing = (t >= .35) & (t <= plan['events'][0]['onset_s']-.06)
    if standing.sum() < 20:
        raise ValueError('The trace has insufficient samples of the initial stance.')
    baseline = np.median(arms[standing],axis=0)
    z = field('z_m')
    pitch = field('torso_pitch_deg')
    base_z, base_pitch = float(np.median(z[standing])), float(np.median(pitch[standing]))
    yaw = np.degrees(np.unwrap(field('yaw_rad')))
    feet = (field('left_contact') > .5) & (field('right_contact') > .5)
    xy = np.column_stack((field('x_m'),field('y_m')))
    speed = np.hypot(field('vx_m_s'),field('vy_m_s'))
    scored = []
    used = set()
    for i, name in enumerate(expected):
        start = plan['events'][i]['onset_s']
        end = plan['events'][i+1]['onset_s'] if i+1 < len(expected) else min(t[-1],plan['duration_s']-.55)
        matched = [(n, event) for n,event in enumerate(goals) if start-.16 <= event['message']['onset_s'] < end-.16]
        used.update(n for n,_ in matched)
        if len(matched) != 1 or classify(matched[0][1]) != name:
            scored.append(dict(expected=name,accepted=[classify(row) for _,row in matched],physical=False))
            continue
        source = matched[0][1]
        begin = source['wall_s']
        indices = np.flatnonzero((t>=begin-.02)&(t<end))
        if len(indices) < 25:
            scored.append(dict(expected=name,physical=False,error='insufficient physical samples'))
            continue
        first,last = indices[0],indices[-1]
        tail = indices[t[indices] >= t[last]-.48]
        delta = xy[last]-xy[first]
        angle = math.radians(yaw[first])
        forward,left = delta @ [math.cos(angle),math.sin(angle)],delta @ [-math.sin(angle),math.cos(angle)]
        arm_delta = np.abs(np.median(arms[tail],axis=0)-baseline)
        final = bool(len(tail)>=22 and np.all(feet[tail] & (speed[tail] < .08)
                     & (abs(z[tail]-base_z) < .045) & (abs(pitch[tail]-base_pitch) < 5)))
        triggers = [event['message'].get('trigger') for event in events
                    if begin < event['wall_s'] < end and event['message']['kind']=='scheduled_stop']
        dyaw = float(yaw[last]-yaw[first])
        drift = float(np.max(np.linalg.norm(xy[indices]-xy[first],axis=1)))
        if name.startswith('half_'):
            signed = dyaw if name.endswith('left') else -dyaw
            ok = 165 <= signed <= 195 and 'heading' in triggers and drift < .23 and final
        elif name == 'short_forward':
            ok = .22 <= forward <= .50 and abs(left) < .13 and abs(dyaw) < 20 and triggers.count('distance')==1 and final
        elif name.endswith(('arm','small')):
            side = 0 if name.startswith('left') else 1
            size = 8 <= arm_delta[side] <= 22 if name.endswith('small') else arm_delta[side] >= 29
            ok = size and arm_delta[1-side] <= 7 and drift < .15
        elif name == 'crouch':
            ok = bool(len(tail)>=22 and np.all(feet[tail] & (z[tail] <= base_z-.10)))
        elif name == 'bend':
            ok = bool(len(tail)>=22 and np.all(feet[tail] & (pitch[tail] >= base_pitch+7)))
        else:
            ok = final and bool(np.all(arm_delta < 7))
        scored.append(dict(expected=name,physical=bool(ok),yaw_deg=dyaw, forward_m=float(forward),
            left_m=float(left),shoulder_deg=arm_delta.tolist(),standing=final,auto_stop=triggers))
    total = sum(row['physical'] for row in scored)
    extras = len(goals) - len(used)
    fall = bool(read(folder/'physics.json')['fall'])
    return dict(case=case, passed=total,total=len(expected), complete=not fall and not extras and total==len(expected),
                final_standing=bool(scored[-1]['physical'] and scored[-1].get('standing')),
                unexpected_goals=extras,fall=fall,steps=scored)
