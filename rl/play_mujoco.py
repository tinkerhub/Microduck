"""Run an exported walking policy in MuJoCo (sim/sts3215/scene_walk.xml), outside Isaac Lab.

The policy (exported/policy.onnx from eval_policy.py) sees what it saw in training: IMU angular velocity and gravity,
servo positions and velocities relative to the stand pose (gearbox play included), its last action and the
commands. Each servo is the same identified STS3215 model the training used (Rhoban BAM m6, as Isaac Lab's
Newton BAM drive computes it): the firmware moves its target at no more than 5.1 rad/s, commands arrive a few
physics steps late, the P controller sets a PWM duty, the motor torque follows from the supply voltage and back-EMF,
and the gearbox friction depends on speed and load. What it leaves out: sensor noise, IMU misalignment, encoder bias
and the randomized masses; and contacts are MuJoCo's own, not Newton's.

Watch it and steer it (macOS needs mjpython for the viewer):
    uv run --with mujoco --with onnxruntime mjpython rl/play_mujoco.py --policy <run>/exported/policy.onnx
Keys: up/down arrows forward speed, left/right arrows turn, , and . (the < > keys) sideways left and right,
Return stop. (Most letter keys toggle the viewer's own displays, so the controls avoid them.)

Or run the fixed commands headless and print how far it went:
    uv run --with mujoco --with onnxruntime python rl/play_mujoco.py --policy <run>/exported/policy.onnx --test
"""

import argparse
import ast
import json
import pathlib
import time

import mujoco
import numpy as np
import onnxruntime as ort

REPO = pathlib.Path(__file__).resolve().parents[1]
SCENE = REPO / "sim" / "sts3215" / "scene_walk.xml"
BAM = json.loads((REPO / "cad" / "sts3215" / "layout.json").read_text())["servo"]["bam"]
STALL = json.loads((REPO / "cad" / "sts3215" / "layout.json").read_text())["servo"]["variants"]["19kg"]["stall_nm"]

# the action and observation order of the training task
JOINTS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
PHYSICS_DT, DECIMATION = 0.005, 4
VIN, SAG = 7.4, 0.1             # nominal 2S supply [V], and the middle of the trained sag range [V/(N.m)]
VIN_MIN = 6.0
FRICTION_SOLREF = (-5.0e4, -2.0e2)      # the stiff friction constraint Isaac Lab's BAM bridge sets
FRICTION_SOLIMP = (0.99, 0.9999, 0.001, 0.5, 2.0)
TESTS = {   # the commands eval_policy.py runs: vx [m/s], vy [m/s], wz [rad/s]
    "stand": (0.0, 0.0, 0.0), "walk_slow": (0.10, 0.0, 0.0), "walk": (0.25, 0.0, 0.0), "back": (-0.15, 0.0, 0.0),
    "side": (0.0, 0.10, 0.0), "turn": (0.0, 0.0, 0.6), "arc": (0.15, 0.0, 0.3),
}


def _constants(path, names):
    """Module-level literal assignments from a file of this repo, read without importing it (or Isaac Lab)."""
    found = {}
    for node in ast.parse((REPO / path).read_text()).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in names:
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found


def _robot_constants():
    """STANDING_POSE (in the action order) and STAND_HEIGHT from rl/microduck_sts3215/robot.py."""
    found = _constants("rl/microduck_sts3215/robot.py", ("STANDING_POSE", "STAND_HEIGHT"))
    pose = found["STANDING_POSE"]
    default = []
    for j in JOINTS:
        default.append(pose[j] if j in pose else pose[".*" + j.split("_", 1)[1]])
    return np.array(default), found["STAND_HEIGHT"]


class Sts3215Servos:
    """The 14 servos, as Isaac Lab's BAM drive (bam_kernels.py) runs them each physics step."""

    def __init__(self, m, delay_steps):
        self.m = m
        self.qadr = np.array([m.joint(j).qposadr[0] for j in JOINTS])
        self.dadr = np.array([m.joint(j).dofadr[0] for j in JOINTS])
        self.play_qadr = np.array([m.joint(f"passive_{j}_backlash").qposadr[0] for j in JOINTS])
        self.play_dadr = np.array([m.joint(f"passive_{j}_backlash").dofadr[0] for j in JOINTS])
        # viscous friction is joint damping; the dry friction is published as frictionloss every step
        m.dof_damping[self.dadr] = BAM["friction_viscous"]
        m.dof_solref[self.dadr] = FRICTION_SOLREF
        m.dof_solimp[self.dadr] = FRICTION_SOLIMP
        self.delay = delay_steps
        self.reset()

    def reset(self):
        self.history = []                       # firmware targets of past physics steps, newest last
        self.prev_motor = np.zeros(len(JOINTS))
        self.prev_applied = np.zeros(len(JOINTS))
        self.external = np.zeros(len(JOINTS))

    def step(self, d, fw_target):
        """Apply the servo torques for one physics step toward ``fw_target`` (servo frame, rad)."""
        b = BAM
        lag = min(self.delay, len(self.history))
        target = self.history[-lag] if lag > 0 else fw_target
        self.history = (self.history + [fw_target.copy()])[-max(self.delay, 1):]

        vin = max(VIN - SAG * np.abs(self.prev_motor).sum(), VIN_MIN, 0.0)
        vel = d.qvel[self.dadr]
        measured = d.qpos[self.qadr] + d.qpos[self.play_qadr]
        duty = np.clip((target - measured) * b["kp_fw"] * b["error_gain"], -b["max_pwm"], b["max_pwm"])
        motor = b["kt"] * vin * duty / b["resistance"] - b["kt"] ** 2 * vel / b["resistance"]

        s = np.exp(-np.power(np.abs(vel) / b["dtheta_stribeck"], b["alpha"]))
        ext, prev = self.external, self.prev_applied
        budget = b["friction_base"] + s * b["friction_stribeck"]
        budget += np.abs(ext * b["load_friction_external"] - prev * b["load_friction_motor"])
        budget += s * np.abs(ext * b["load_friction_external_stribeck"] - prev * b["load_friction_motor_stribeck"])
        quad = np.where(np.abs(prev) > np.abs(ext), b["load_friction_external_quad"] * ext ** 2,
                        b["load_friction_motor_quad"] * prev ** 2)
        budget += s * quad
        self.m.dof_frictionloss[self.dadr] = budget

        applied = np.clip(motor, -STALL, STALL)
        d.qfrc_applied[:] = 0.0
        d.qfrc_applied[self.dadr] = applied
        self.prev_motor, self.prev_applied = motor, applied

    def read_load(self, d):
        """After a step: the load the gearbox worked against, less its own friction (for the next step)."""
        own = np.zeros(self.m.nv)
        n = d.nefc
        rows = d.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
        np.add.at(own, d.efc_id[:n][rows], d.efc_force[:n][rows])
        self.external = (-d.qfrc_bias + d.qfrc_constraint - own)[self.dadr]


class Robot:
    def __init__(self, policy, delay_steps):
        self.m = mujoco.MjModel.from_xml_path(str(SCENE))
        o = self.m.opt
        o.timestep, o.integrator = PHYSICS_DT, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        o.solver, o.iterations, o.ls_iterations = mujoco.mjtSolver.mjSOL_NEWTON, 100, 50
        o.cone, o.impratio = mujoco.mjtCone.mjCONE_PYRAMIDAL, 1.0
        # What the training model has beyond the MJCF: the play hinges' stiff limits (rl/convert_usd.py adds them;
        # with MuJoCo's defaults the play would be several times wider), and the ground's 1 cm contact gap,
        # which keeps all four corners of a sole in contact as it rolls.
        play = _constants("rl/convert_usd.py", ("PLAY_LIMIT",))["PLAY_LIMIT"]
        for j in JOINTS:
            jid = self.m.joint(f"passive_{j}_backlash").id
            self.m.jnt_solref[jid] = play["mjc:solreflimit"]
            self.m.jnt_solimp[jid] = play["mjc:solimplimit"]
        # (in MuJoCo 4 the gap widens contact detection and the margin is where contacts start to push, so a margin
        # here would hold the robot up on a cushion)
        self.m.geom_gap[self.m.geom("floor").id] = 0.01
        self.d = mujoco.MjData(self.m)
        self.servos = Sts3215Servos(self.m, delay_steps)
        self.default, self.stand_height = _robot_constants()
        self.trunk = self.m.body("trunk_base").id
        self.policy = ort.InferenceSession(str(policy))
        self.max_step = BAM["max_velocity"] * PHYSICS_DT * DECIMATION
        self.command = np.zeros(3)
        self.reset()

    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = (0.0, 0.0, self.stand_height)
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        d.qpos[self.servos.qadr] = self.default
        mujoco.mj_forward(m, d)
        self.servos.reset()
        self.fw_target = d.qpos[self.servos.qadr].copy()   # the firmware starts from where the servo is
        self.action = np.zeros(len(JOINTS))

    def observe(self):
        d, s = self.d, self.servos
        R = d.xmat[self.trunk].reshape(3, 3)
        return np.concatenate([
            d.qvel[3:6],                                      # free joint angular velocity, trunk frame
            R.T @ np.array([0.0, 0.0, -1.0]),                 # gravity in the trunk frame
            d.qpos[s.qadr] + d.qpos[s.play_qadr] - self.default,
            d.qvel[s.dadr] + d.qvel[s.play_dadr],
            self.action,
            self.command,
            np.zeros(4),                                      # head pose: hold the stand pose
            np.zeros(6),                                      # body pose offsets
        ]).astype(np.float32)[None]

    def step(self):
        """One policy step (20 ms): act, then run the physics."""
        self.action = self.policy.run(None, {"obs": self.observe()})[0][0].astype(float)
        goal = self.default + self.action
        self.fw_target = np.clip(goal, self.fw_target - self.max_step, self.fw_target + self.max_step)
        for _ in range(DECIMATION):
            self.servos.step(self.d, self.fw_target)
            mujoco.mj_step(self.m, self.d)
            self.servos.read_load(self.d)

    def tilt_deg(self):
        R = self.d.xmat[self.trunk].reshape(3, 3)
        return np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))

    def yaw(self):
        R = self.d.xmat[self.trunk].reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])


def run_tests(robot, seconds):
    steps = int(seconds / (PHYSICS_DT * DECIMATION))
    print(f"{seconds:.0f} s per command; distance covered along the robot's heading (asked -> covered, share)")
    print(f"{'command':10s} {'ahead [m]':>16s} {'left [m]':>16s} {'turned [deg]':>16s}   share   fell  tilt  trunk")
    for name, cmd in TESTS.items():
        robot.reset()
        robot.command = np.array(cmd)
        tilts, heights, yaw_total, fell = [], [], 0.0, False
        last_yaw, last_xy, x, y = robot.yaw(), robot.d.qpos[:2].copy(), 0.0, 0.0
        for _ in range(steps):
            robot.step()
            yaw = robot.yaw()
            yaw_total += (yaw - last_yaw + np.pi) % (2 * np.pi) - np.pi
            # each step's displacement in the heading frame, so an arc counts its path, not where it ends up
            dx, dy = robot.d.qpos[:2] - last_xy
            c, s = np.cos(yaw), np.sin(yaw)
            x, y = x + c * dx + s * dy, y - s * dx + c * dy
            last_yaw, last_xy = yaw, robot.d.qpos[:2].copy()
            tilts.append(robot.tilt_deg())
            heights.append(robot.d.qpos[2])
            if robot.d.qpos[2] < 0.08 or tilts[-1] > 60:
                fell = True
                break
        asked = np.array(cmd) * seconds
        shares = [f"{100 * got / want:.0f}%" for got, want in ((x, asked[0]), (y, asked[1]), (yaw_total, asked[2]))
                  if abs(want) > 1e-9]
        print(f"{name:10s} {asked[0]:6.2f} -> {x:6.2f}   {asked[1]:6.2f} -> {y:6.2f}   "
              f"{np.degrees(asked[2]):5.0f} -> {np.degrees(yaw_total):5.0f}   {' '.join(shares) or '-':7s} "
              f"{'yes' if fell else 'no':>4s}  {np.mean(tilts):4.1f}°  {1000 * np.mean(heights):3.0f}mm")


def run_viewer(robot):
    import mujoco.viewer

    # GLFW key codes: arrows up/down/left/right, comma and period; Return (and keypad Enter) stops
    steps = {265: (0, 0.05), 264: (0, -0.05), 263: (2, 0.1), 262: (2, -0.1), 44: (1, 0.05), 46: (1, -0.05)}
    limits = [(-0.15, 0.25), (-0.1, 0.1), (-0.6, 0.6)]
    print("keys: up/down forward speed, left/right turn, , . sideways, Return stop")

    def key(code):
        if code in steps:
            i, delta = steps[code]
            robot.command[i] = np.clip(robot.command[i] + delta, *limits[i])
        elif code in (257, 335):
            robot.command[:] = 0.0
        else:
            return
        print(f"command vx {robot.command[0]:+.2f} m/s  vy {robot.command[1]:+.2f} m/s  wz {robot.command[2]:+.2f} rad/s")

    with mujoco.viewer.launch_passive(robot.m, robot.d, key_callback=key) as v:
        v.cam.trackbodyid, v.cam.type = robot.trunk, mujoco.mjtCamera.mjCAMERA_TRACKING
        dt = PHYSICS_DT * DECIMATION
        while v.is_running():
            t0 = time.perf_counter()
            with v.lock():
                robot.step()
                if robot.d.qpos[2] < 0.08:
                    print("fell, resetting")
                    robot.reset()
            v.sync()
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", required=True, help="exported policy.onnx")
    p.add_argument("--delay", type=int, default=5, help="command delay [physics steps of 5 ms]; trained on 2-8")
    p.add_argument("--test", action="store_true", help="run the fixed commands headless instead of the viewer")
    p.add_argument("--seconds", type=float, default=10.0, help="length of each test command [s]")
    args = p.parse_args()
    robot = Robot(args.policy, args.delay)
    if args.test:
        run_tests(robot, args.seconds)
    else:
        run_viewer(robot)


if __name__ == "__main__":
    main()
