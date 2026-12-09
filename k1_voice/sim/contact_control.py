"""Track a short K1 dance with actuator torques and ordinary floor contact."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation
import yaml
from .._vendor.cyclo_csv_to_npz import compute_mujoco_trajectory, get_model_layout

FPS = 50
DURATION = 5.8
SWINGS = (("left", 1.35, 2.14), ("right", 3.60, 4.42))
SIDES = ("left", "right")


@dataclass(frozen=True)
class Foot:
    side: str
    geom: int
    body: int
    sole: np.ndarray
    corners_body: np.ndarray


def blend(t, start, end):
    u = np.clip((t - start) / (end - start), 0.0, 1.0)
    return u**3 * (10 - 15 * u + 6 * u * u)


def kick_phase(t, start, end):
    u = np.clip((t-start)/(end-start), 0, 1)
    return np.sin(np.pi * u) ** 4


def prepare(model, layout, cfg):
    data = mj.MjData(model)
    nominal = np.array([cfg[name]["default_position"] for name in layout.joint_names])
    data.qpos[layout.joint_qpos_addresses] = nominal
    mj.mj_forward(model, data)
    feet = []
    targets = []
    for side in SIDES:
        g = model.geom(f"{side}_ankle_roll_link_collision_0").id
        body = int(model.geom_bodyid[g])
        index = model.geom_dataid[g]
        start, count = model.mesh_vertadr[index], model.mesh_vertnum[index]
        mesh = model.mesh_vert[start:start+count]
        world = mesh @ data.geom_xmat[g].reshape(3,3).T + data.geom_xpos[g]
        near_floor = world[world[:,2] < world[:,2].min() + .013]
        lo, hi = near_floor[:,:2].min(axis=0), near_floor[:,:2].max(axis=0)
        lo, hi = lo + .11*(hi-lo), hi - .11*(hi-lo)
        points = np.array([[x,y,world[:,2].min()] for x in (lo[0],hi[0]) for y in (lo[1],hi[1])])
        local = (points-data.xpos[body]) @ data.xmat[body].reshape(3,3)
        feet.append(Foot(side,g,body,mesh,local))
        center = data.geom_xpos[g].copy()
        center[2] -= world[:,2].min()+.001
        center[1] *= .88
        targets.append(center)
    return nominal, feet, np.array(targets), data.geom_xmat[[f.geom for f in feet]].copy()


def choreography(model, layout, nominal, feet, planted, flat, times, amplitude):
    data = mj.MjData(model)
    names = {name: model.joint(name).qposadr[0] for name in layout.joint_names}
    leg = layout.joint_qpos_addresses[:12]
    lim = model.jnt_range[layout.joint_ids[:12]]
    geoms = [foot.geom for foot in feet]
    poses = []
    foot_positions = []
    last = nominal[:12].copy()
    for t in times:
        phase_l = kick_phase(t, 1.35, 2.14)
        phase_r = kick_phase(t, 3.60, 4.42)
        lateral = -.108*blend(t,.35,1.25)+.216*blend(t,2.27,3.50)-.108*blend(t,4.57,5.50)
        oscillation = np.sin(2*np.pi*t/.94)
        beat = np.sin(np.pi*blend(t,0,.40)*(1-blend(t,5,5.45))/2)
        d = data.qpos
        d[layout.joint_qpos_addresses] = nominal
        d[:3] = [.019 - .028*(phase_l+phase_r), lateral, .704-.017*(phase_l+phase_r)]
        d[3:7] = Rotation.from_euler("xyz", [0.025*beat*oscillation,
                      .055-.145*(phase_l+phase_r), .045*beat*oscillation]).as_quat(scalar_first=True)
        d[names["waist_yaw_joint"]] = .16*beat*oscillation
        for side, index, sign in zip(SIDES, (0,1), (1,-1), strict=True):
            other = phase_r if index==0 else phase_l
            d[names[f"{side}_shoulder_pitch_joint"]] = .19 - beat*(.27+.29*sign*oscillation) - .50*other
            d[names[f"{side}_shoulder_roll_joint"]] = sign*(.23+.39*beat+.18*other)
            d[names[f"{side}_elbow_joint"]] = .85+.16*beat*sign*oscillation-.22*other
        foot_targets = planted.copy()
        foot_targets[0] += amplitude*phase_l*np.array([.145,.024,.125])
        foot_targets[1] += amplitude*phase_r*np.array([.145,-.024,.125])

        def residual(q):
            data.qpos[leg] = q
            mj.mj_kinematics(model,data)
            return np.r_[22*(data.geom_xpos[geoms]-foot_targets).ravel(),
                         2*(data.geom_xmat[geoms]-flat).ravel(), .008*(q-last)]

        last = least_squares(residual,last,bounds=(lim[:,0]+.035,lim[:,1]-.035),max_nfev=32).x
        d[leg] = last
        poses.append(d.copy())
        foot_positions.append(foot_targets)
    return np.asarray(poses), np.asarray(foot_positions)


def spatial_jac(model,data,point,body):
    j = np.empty((6, model.nv))
    dj = np.empty_like(j)
    mj.mj_jac(model,data,j[:3],j[3:],point,body)
    mj.mj_jacDot(model,data,dj[:3],dj[3:],point,body)
    return j, dj @ data.qvel


def solve_control(
    model, data, foot, foot_target, flat, stance_sides, desired_acc, torque_seed, actuators,
    foot_velocity=None,
):
    # Four inward friction rays at each sole corner represent admissible floor reactions.
    rays = np.array([[.52,-.52,0,0],[0,0,.52,-.52],[1,1,1,1]], dtype=float)
    projected_forces = []
    foot_tasks = []
    foot_acc = []
    if foot_velocity is None:
        foot_velocity = np.zeros((len(foot), 3))
    for f, target, frame, target_velocity in zip(foot, foot_target, flat, foot_velocity, strict=True):
        current_pos = data.geom_xpos[f.geom]
        current_rot = data.geom_xmat[f.geom].reshape(3,3)
        j, bias = spatial_jac(model,data,current_pos,f.body)
        err_rot = Rotation.from_matrix(frame.reshape(3,3) @ current_rot.T).as_rotvec()
        grounded = f.side in stance_sides
        goal = np.r_[target-current_pos,err_rot]
        desired_velocity = np.r_[target_velocity, np.zeros(3)]
        tracking = (np.array([350,350,420,220,220,150]) * goal
                    + np.array([34,34,35,26,26,23]) * (desired_velocity - j @ data.qvel))
        weight = 2.5 if grounded else 1.15
        foot_tasks.append(weight*j)
        foot_acc.append(weight*(tracking-bias))
        if not grounded:
            continue
        corners = f.corners_body @ data.xmat[f.body].reshape(3,3).T + data.xpos[f.body]
        for point in corners:
            jac = np.empty((3, model.nv))
            mj.mj_jac(model,data,jac,None,point,f.body)
            projected_forces.append(jac.T @ rays)

    g = np.concatenate(projected_forces,axis=1)
    n = model.nv-6
    mass = np.empty((model.nv,model.nv))
    mj.mj_fullM(model,data,mass)
    h = data.qfrc_bias-data.qfrc_passive
    base = np.linalg.solve(mass[:6,:6], np.c_[ -mass[:6,6:],g[:6],-h[:6]])
    offset = np.r_[base[:,-1], np.zeros(n)]
    transform = np.vstack((base[:,:-1], np.c_[np.eye(n),np.zeros((n,g.shape[1]))]))
    torque_map = mass[6:]@transform - np.c_[np.zeros((n,n)),g[6:]]
    torque_bias = mass[6:]@offset + h[6:]
    weights = np.r_[[1.7, 2.5, 1.9, 1.8, 2.1, 1.0], np.full(12,.34), np.full(n-12,.48)]
    jac = np.concatenate(foot_tasks)
    rhs = np.concatenate(foot_acc)
    matrix = np.vstack((weights[:,None]*transform,jac@transform,.055*torque_map,
                        np.c_[np.zeros((g.shape[1],n)), .020*np.eye(g.shape[1])]))
    target = np.r_[weights*(desired_acc-offset),rhs-jac@offset,
                   .055*(torque_seed-torque_bias),np.zeros(g.shape[1])]
    sol = lsq_linear(matrix,target,bounds=(np.r_[np.full(n,-np.inf),np.zeros(g.shape[1])],np.inf),
                     method="bvls",tol=1e-6,max_iter=22)
    torque = torque_map@sol.x + torque_bias
    limits = model.actuator_ctrlrange[actuators]
    return np.clip(torque,*limits.T), sol.cost


def simulate(model, layout, feet, flat, qref, foot_ref, amplitude):
    data=mj.MjData(model)
    data.qpos[:]=qref(0.)
    floor=model.geom("floor").id
    n=round(DURATION/model.opt.timestep)
    skip=round(.02/model.opt.timestep)
    motors=np.array([model.actuator(f"{name}_motor").id for name in layout.joint_names])
    assert np.array_equal(layout.joint_dof_addresses,np.arange(6,model.nv))
    error=np.empty(model.nv)
    velocity=np.empty(model.nv)
    previous=np.empty(model.nv)
    following=np.empty(model.nv)
    qpos,qvel,trace=[],[],[]
    u=np.zeros(len(motors))
    worst_cost=0.0
    torque_peak=0.0
    for i in range(n+1):
        now=i*model.opt.timestep
        mj.mj_forward(model,data)
        assert not data.xfrc_applied.any() and not data.qfrc_applied.any()
        floor_contacts={int(c.geom[1] if c.geom[0]==floor else c.geom[0]) for c in data.contact if floor in c.geom}
        sides=[f.side for f in feet if f.geom in floor_contacts]
        up=float(data.xmat[model.body("torso_link").id,8])
        other=bool(floor_contacts-{f.geom for f in feet})
        if i % skip==0:
            qpos.append(data.qpos.copy())
            qvel.append(data.qvel.copy())
            height={f.side:float((f.sole @ data.geom_xmat[f.geom].reshape(3,3)[2]).min()
                               + data.geom_xpos[f.geom,2]) for f in feet}
            trace.append({"time_s":now,"torso_upright_cos":up,"pelvis_height_m":float(data.qpos[2]),
                          "foot_contact":sides,"sole_height_m":height,"other_floor_contact":other})
        if up < .75 or data.qpos[2] < .54 or other:
            break
        if i%2==0:
            dt=.002
            pose=qref(now)
            lo=qref(max(now-dt,0))
            hi=qref(min(now+dt,DURATION))
            mj.mj_differentiatePos(model,error,1.,data.qpos,pose)
            mj.mj_differentiatePos(model,velocity,2*dt,lo,hi)
            mj.mj_differentiatePos(model,previous,dt,lo,pose)
            mj.mj_differentiatePos(model,following,dt,pose,hi)
            acceleration=(following-previous)/dt
            pd=np.r_[[85,100,135,100,100,65],np.full(12,210.),np.full(model.nv-18,230.)]
            damping=np.r_[[18,22,24,22,22,17],np.full(12,25.),np.full(model.nv-18,24.)]
            target=acceleration+pd*error+damping*(velocity-data.qvel)
            stance_sides={side for side,start,end in SWINGS if kick_phase(now,start,end)*amplitude>.025}
            u,cost=solve_control(model,data,feet,foot_ref(now),flat,set(SIDES)-stance_sides,target,u,motors)
            worst_cost=max(worst_cost,float(cost))
            torque_peak=max(torque_peak,float(np.abs(u).max()))
        data.ctrl[motors]=u
        mj.mj_step(model,data)
    return np.asarray(qpos),np.asarray(qvel),trace,worst_cost,torque_peak


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene",type=Path)
    p.add_argument("pd_config",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--amplitude",type=float,default=1.0)
    args=p.parse_args()
    model=mj.MjModel.from_xml_path(str(args.scene))
    layout=get_model_layout(model)
    assert model.neq==0
    config=yaml.safe_load(args.pd_config.read_text())["joint_properties"]
    nominal,feet,footholds,flat=prepare(model,layout,config)
    times=np.arange(round(DURATION*FPS)+1)/FPS
    qref,foot_ref=choreography(model,layout,nominal,feet,footholds,flat,times,args.amplitude)
    qs=CubicSpline(times,qref)
    ps=CubicSpline(times,foot_ref)
    def pose(t):
        q=qs(t)
        q[3:7]/=np.linalg.norm(q[3:7])
        return q
    states,vel,trace,cost,tau=simulate(model,layout,feet,flat,pose,ps,args.amplitude)
    raw=args.output/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    np.savez(raw/"sim-trace.npz",qpos=states,qvel=vel)
    (raw/"contacts.json").write_text(json.dumps(trace,indent=2)+"\n")
    kept=np.stack([states[:, addr] for addr in layout.joint_qpos_addresses],axis=1)
    lower,upper=model.jnt_range[layout.joint_ids].T
    events=[]
    for side,start,end in SWINGS:
        support="right" if side=="left" else "left"
        values=[r["sole_height_m"][side] for r in trace if start<=r["time_s"]<=end and support in r["foot_contact"]]
        events.append({"foot":side,"peak_height_with_other_foot_planted_m":max(values,default=0.0)})
    report={"duration_s":trace[-1]["time_s"],"planned_duration_s":DURATION,"external_force_n":0,
            "external_torque_nm":0,"constraint_count":int(model.neq),"peak_motor_torque_nm":tau,
            "min_torso_upright_cos":min(r["torso_upright_cos"] for r in trace),
            "min_pelvis_height_m":min(r["pelvis_height_m"] for r in trace),
            "max_joint_limit_violation_rad":float(max(0,np.maximum(lower-kept,kept-upper).max())),
            "frames_without_foot_contact":sum(not r["foot_contact"] for r in trace),
            "other_floor_contact":any(r["other_floor_contact"] for r in trace),
            "double_support_last_15":sum(len(r["foot_contact"])==2 for r in trace[-15:]),
            "kicks":events,"max_optimization_cost":cost}
    print(json.dumps(report,indent=2),flush=True)
    (raw/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    accepted=(len(trace)==len(times) and not report["other_floor_contact"]
              and report["min_torso_upright_cos"]>.86 and report["double_support_last_15"]>=12
              and report["max_joint_limit_violation_rad"]<.018 and report["frames_without_foot_contact"]<=4
              and all(event["peak_height_with_other_foot_planted_m"]>=.055 for event in events))
    if not accepted:
        raise SystemExit("The torque-only run did not pass the completion and kick checks.")
    proof=args.output/"normalized"
    proof.mkdir(exist_ok=True)
    trajectory=compute_mujoco_trajectory(model,layout,states,vel)
    np.savez(proof/"unassisted-kick.npz",**trajectory,fps=np.array([FPS]),
             joint_names=np.array(layout.joint_names),body_names=np.array(layout.body_names))


if __name__=="__main__":
    main()
