"""The yambox task bottles-in-bin in MolmoSpaces: the rig YAM, the table, the grey tote and three lying bottles.

Runs in MolmoSpaces' isolated interpreter, where positronic does not import. A layout is a ``yambox_scene_layout/1``
file of the RoboLab yambox task library (``robolab/yambox_tasks/layouts`` in lab-in-sim). It gives the poses in the
robot root frame of ``yam_spec``: the bottom centre of the plate, x forward, y to the left arm, z up. The world frame
of the twin is that frame, so the table top and the plate bottom are at z 0.

The objects copy the RoboLab models of ``robolab/yambox_tasks/objects.py``:

- The bottle collider is the bottle: an octagon in section, 60 mm wide across the flats that the fingers hold, with
  a thin foot under the lying bottle. The bottle frame has its axis along z from the base, and x down when the bottle
  lies.
- Each finger to bottle contact is a spring, ``SQUEEZE_SPRING``, so the fingers squeeze the collider as they squeeze
  the real bottle. The sim then keeps a bottle when the finger target opens a little, as the rig grip does.
  ``FLAT_SPAN`` sets how far the flats reach up the section, and ``FINGER_RATE`` caps the speed of the finger target,
  as the close rate of the rig gripper driver does.
- The tote is the tapered grey tote of ``robolab/lab_tasks/layout.json``, with flat walls in place of the rounded
  corners. Its frame is at the bottom centre, x along the long side.
"""

import math
from dataclasses import dataclass
from typing import Any

import mujoco as mj
import numpy as np
import yam_rig
from molmo_spaces.configs.robot_configs import ActionNoiseConfig

PREFIX = 'robot_0/'
SIDES = (yam_rig.LEFT, yam_rig.RIGHT)
TASK = 'bottles-in-bin'
LAYOUT_SCHEMA = 'yambox_scene_layout/1'

# The physics step: 50 steps for each action of the 15 Hz rig recordings.
TIMESTEP = 1 / 750

# ---- the bottle: the kit 1.5 l bottle of lab-in-sim ``droid_tasks/kit_shapes.py`` ----
# The lathe profile, (radius, height) from the base, in metres.
BOTTLE_PROFILE = (
    (0.0, 0.0),
    (0.040, 0.0),
    (0.045, 0.006),
    (0.045, 0.200),
    (0.043, 0.220),
    (0.037, 0.240),
    (0.028, 0.257),
    (0.019, 0.268),
    (0.0135, 0.275),
    (0.0135, 0.300),
    (0.0, 0.300),
)
BOTTLE_CAP_RADIUS = 0.0155
BOTTLE_CAP_Z = (0.275, 0.320)
BOTTLE_LENGTH = 0.32
BOTTLE_MASS = 0.032
# The collider is 60 mm wide across the flats. The fingers squeeze the real bottle to about 47 mm; the springs below
# give that squeeze. A rigid 46 mm collider let a bottle go once the finger target opened past it.
SQUEEZE_HALF_WIDTH = 0.030
# A (stiffness N/m, damping N s/m) pair makes each finger to bottle contact a spring, through explicit contact pairs.
# None keeps the rigid finger contact. Over 32 replays per episode, (6000, 40) placed 0.688 and 1.156 bottles on B1
# and B2, where the rigid contact placed 0.219 and 1.062.
SQUEEZE_SPRING = (6000, 40)
FLAT_SPAN = 0.7
# A solref for the finger to bottle pairs, used when SQUEEZE_SPRING is None.
SQUEEZE_SOLREF = None
SQUEEZE_SOLIMP = (0.95, 0.95, 0.001, 0.5, 2.0)
SQUEEZE_FRICTION = None
# The finger target moves at most this fast, in m/s per finger; None moves it in one step.
FINGER_RATE = None
# The foot under the lying bottle (local +x is down) holds it upright to 37 deg of roll.
FOOT_HALF_WIDTH = 0.035
FOOT_HEIGHT = 0.010
FOOT_Z = (0.010, 0.270)

# ---- the grey tote ----
TOTE_RIM_SIZE = (0.522, 0.435)
TOTE_HEIGHT = 0.272
TOTE_BOTTOM_SIZE = (0.465, 0.386)
TOTE_LIP_HEIGHT = 0.03
TOTE_LIP_OVERHANG = (0.0165, 0.0211)
# The RoboLab tote walls are 3 mm thick. The twin walls are 6 mm thick, so that a falling bottle cannot go through one
# in a physics step.
TOTE_WALL = 0.006
TOTE_MASS = 2.0

# ---- materials: MuJoCo takes the larger friction of the two geoms of a contact ----
# RoboLab averages the table material (1.0) and an object material (0.8): 0.9 for an object on the table.
TABLE_FRICTION = 0.9
OBJECT_FRICTION = 0.8
# The table board under the top face.
TABLE_THICKNESS = 0.03

_BOTTLE_RGBA = (0.84, 0.89, 0.94, 0.6)
_TOTE_RGBA = (0.07, 0.07, 0.08, 1.0)
_TABLE_RGBA = (0.9, 0.9, 0.88, 1.0)
_WALL_RGBA = (0.95, 0.95, 0.95, 1.0)


@dataclass(frozen=True)
class Drives:
    """The position drives of the arm joints (joint1 to joint6) and of the fingers.

    ``stiffness`` is in N m/rad (N/m for the fingers), ``damping`` in N m s/rad (N s/m), and ``effort`` caps the force.
    The finger drive acts on the travel of one finger; ``finger_effort`` None leaves the force without a cap.
    """

    arm_stiffness: tuple[float, ...]
    arm_damping: tuple[float, ...]
    arm_effort: tuple[float, ...]
    finger_stiffness: float
    finger_damping: float
    finger_effort: float | None


def _squeezed_ring(radius: float, z: float) -> np.ndarray:
    """The octagon of the bottle collider at ``z``: ``radius`` along x, at most ``SQUEEZE_HALF_WIDTH`` along y."""
    h, w = radius, min(radius, SQUEEZE_HALF_WIDTH)
    return np.array([(sx * a, sy * b, z) for a, b in ((h, 0.6 * w), (FLAT_SPAN * h, w)) for sx in (-1, 1) for sy in (-1, 1)])


def _bottle_hulls() -> list[np.ndarray]:
    """The vertices of the convex parts of the bottle collider, without the cap and the foot."""
    lower = np.vstack([_squeezed_ring(r, z) for r, z in BOTTLE_PROFILE[1:4]])
    upper = np.vstack([_squeezed_ring(r, z) for r, z in BOTTLE_PROFILE[3:10]])
    return [lower, upper]


def _add_bottle_meshes(spec: mj.MjSpec) -> None:
    for i, vertices in enumerate(_bottle_hulls()):
        spec.add_mesh(name=f'bottle_hull_{i}', uservert=vertices.ravel().tolist())


def _add_bottle(spec: mj.MjSpec, name: str, pos: Any, quat: Any) -> None:
    body = spec.worldbody.add_body(name=name, pos=list(pos), quat=list(quat))
    body.add_freejoint(name=f'{name}_free')
    # A thin plastic shell: the mass of the kit bottle, the inertia of a tube of the bottle radius.
    radius, length = BOTTLE_PROFILE[3][0], BOTTLE_CAP_Z[1]
    body.explicitinertial = True
    body.mass = BOTTLE_MASS
    body.ipos = np.array([0.0, 0.0, 0.45 * length])
    across = BOTTLE_MASS * (radius**2 / 2 + length**2 / 12)
    body.inertia = np.array([across, across, BOTTLE_MASS * radius**2])
    collider = {'friction': [OBJECT_FRICTION, 0.005, 0.0001], 'rgba': [0.0, 0.0, 0.0, 0.0], 'group': 3}
    for i in range(len(_bottle_hulls())):
        body.add_geom(name=f'{name}_hull_{i}', type=mj.mjtGeom.mjGEOM_MESH, meshname=f'bottle_hull_{i}', **collider)
    cap_half = (BOTTLE_CAP_Z[1] - BOTTLE_CAP_Z[0]) / 2
    body.add_geom(
        name=f'{name}_cap',
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[BOTTLE_CAP_RADIUS, cap_half, 0.0],
        pos=[0.0, 0.0, BOTTLE_CAP_Z[0] + cap_half],
        **collider,
    )
    foot_x = BOTTLE_PROFILE[3][0] - FOOT_HEIGHT / 2
    body.add_geom(
        name=f'{name}_foot',
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[FOOT_HEIGHT / 2, FOOT_HALF_WIDTH, (FOOT_Z[1] - FOOT_Z[0]) / 2],
        pos=[foot_x, 0.0, sum(FOOT_Z) / 2],
        **collider,
    )
    # The round visual of the real bottle. It does not collide, so in a render the fingers sink into it.
    body_half = BOTTLE_PROFILE[3][1] / 2
    visual = {'contype': 0, 'conaffinity': 0, 'rgba': list(_BOTTLE_RGBA), 'group': 1, 'density': 0.0}
    body.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER, size=[radius, body_half, 0.0], pos=[0.0, 0.0, body_half], **visual)
    neck_half = (BOTTLE_CAP_Z[0] - BOTTLE_PROFILE[3][1]) / 2
    body.add_geom(
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.03, neck_half, 0.0],
        pos=[0.0, 0.0, BOTTLE_PROFILE[3][1] + neck_half],
        **visual,
    )


def _wall_box(body: mj.MjsBody, name: str, center: Any, half: Any, euler: Any = (0.0, 0.0, 0.0)) -> None:
    quat = np.zeros(4)
    mj.mju_euler2Quat(quat, np.asarray(euler, dtype=np.float64), 'xyz')
    body.add_geom(
        name=name,
        type=mj.mjtGeom.mjGEOM_BOX,
        size=list(half),
        pos=list(center),
        quat=quat.tolist(),
        friction=[OBJECT_FRICTION, 0.005, 0.0001],
        rgba=list(_TOTE_RGBA),
        density=0.0,
    )


def tote_inner_half_size(z: float) -> tuple[float, float]:
    """The inner half length and half width of the tote walls at the height ``z`` above its bottom."""
    top = [r - 2 * o for r, o in zip(TOTE_RIM_SIZE, TOTE_LIP_OVERHANG, strict=True)]
    return tuple(  # pyright: ignore[reportReturnType]
        (b + (t - b) * z / TOTE_HEIGHT) / 2 - TOTE_WALL for b, t in zip(TOTE_BOTTOM_SIZE, top, strict=True)
    )


def _add_tote(spec: mj.MjSpec, name: str, pos: Any, quat: Any) -> None:
    body = spec.worldbody.add_body(name=name, pos=list(pos), quat=list(quat))
    body.add_freejoint(name=f'{name}_free')
    body.explicitinertial = True
    body.mass = TOTE_MASS
    body.ipos = np.array([0.0, 0.0, TOTE_HEIGHT * 0.4])
    lx, ly = TOTE_RIM_SIZE
    inertia = TOTE_MASS / 12
    body.inertia = np.array([
        inertia * (ly**2 + TOTE_HEIGHT**2),
        inertia * (lx**2 + TOTE_HEIGHT**2),
        inertia * (lx**2 + ly**2),
    ])
    bx, by = TOTE_BOTTOM_SIZE
    _wall_box(body, f'{name}_floor', (0.0, 0.0, TOTE_WALL / 2), (bx / 2, by / 2, TOTE_WALL / 2))
    top = [r - 2 * o for r, o in zip(TOTE_RIM_SIZE, TOTE_LIP_OVERHANG, strict=True)]
    for axis in (0, 1):
        bottom_half, top_half = TOTE_BOTTOM_SIZE[axis] / 2, top[axis] / 2
        tilt = math.atan2(top_half - bottom_half, TOTE_HEIGHT)
        slant = math.hypot(top_half - bottom_half, TOTE_HEIGHT) / 2
        across = TOTE_BOTTOM_SIZE[1 - axis] / 2 + (top[1 - axis] - TOTE_BOTTOM_SIZE[1 - axis]) / 4
        for sign in (-1.0, 1.0):
            offset = (bottom_half + top_half) / 2 - TOTE_WALL / 2
            center = [0.0, 0.0, TOTE_HEIGHT / 2]
            center[axis] = sign * offset
            half = [0.0, 0.0, slant]
            half[axis] = TOTE_WALL / 2
            half[1 - axis] = across
            # A wall leans out: it turns about the other horizontal axis.
            euler = [0.0, 0.0, 0.0]
            euler[1 - axis] = sign * tilt * (1.0 if axis == 0 else -1.0)
            _wall_box(body, f'{name}_wall_{"xy"[axis]}{"-+"[sign > 0]}', center, half, euler)
    lip_z = TOTE_HEIGHT - TOTE_LIP_HEIGHT / 2
    for axis in (0, 1):
        overhang = TOTE_LIP_OVERHANG[axis]
        for sign in (-1.0, 1.0):
            center = [0.0, 0.0, lip_z]
            center[axis] = sign * (TOTE_RIM_SIZE[axis] / 2 - overhang / 2)
            half = [0.0, 0.0, TOTE_LIP_HEIGHT / 2]
            half[axis] = overhang / 2
            half[1 - axis] = TOTE_RIM_SIZE[1 - axis] / 2
            _wall_box(body, f'{name}_lip_{"xy"[axis]}{"-+"[sign > 0]}', center, half)


def _add_table(spec: mj.MjSpec, table: dict[str, Any]) -> None:
    (x0, x1), (y0, y1) = table['x_range'], table['y_range']
    top = table['top_z']
    spec.worldbody.add_geom(
        name='table',
        type=mj.mjtGeom.mjGEOM_BOX,
        size=[(x1 - x0) / 2, (y1 - y0) / 2, TABLE_THICKNESS / 2],
        pos=[(x0 + x1) / 2, (y0 + y1) / 2, top - TABLE_THICKNESS / 2],
        friction=[TABLE_FRICTION, 0.005, 0.0001],
        rgba=list(_TABLE_RGBA),
    )


def _soften_squeeze(spec: mj.MjSpec, bottles: list[str]) -> None:
    """Make each contact of a finger box with a bottle a spring of ``SQUEEZE_SPRING``."""
    fingers = [g for g in spec.geoms if g.name.startswith(PREFIX) and g.name.endswith(('_pad', '_carriage'))]
    finger_bodies = {g.parent.name for g in fingers}
    solref = [-v for v in SQUEEZE_SPRING] if SQUEEZE_SPRING is not None else list(SQUEEZE_SOLREF)
    friction = SQUEEZE_FRICTION or OBJECT_FRICTION
    for bottle in bottles:
        body = spec.body(bottle)
        for finger_body in finger_bodies:
            spec.add_exclude(bodyname1=finger_body, bodyname2=bottle)
        for geom in body.geoms:
            for finger in fingers:
                spec.add_pair(
                    geomname1=finger.name,
                    geomname2=geom.name,
                    condim=3,
                    friction=[friction, friction, 0.005, 0.0001, 0.0001],
                    solref=solref,
                    solimp=list(SQUEEZE_SOLIMP),
                )


def _drive(model: mj.MjModel, actuator: str, kp: float, kd: float, effort: float | None) -> None:
    i = model.actuator(actuator).id
    model.actuator_gainprm[i, 0] = kp
    model.actuator_biasprm[i, 1:3] = (-kp, -kd)
    model.actuator_forcelimited[i] = effort is not None
    if effort is not None:
        model.actuator_forcerange[i] = (-effort, effort)


class YamboxTwin:
    """One bottles-in-bin layout with the rig YAM in a MuJoCo model, and the success term of the RoboLab task."""

    def __init__(self, layout: dict[str, Any], robot_config: yam_rig.RigYamRobotConfig, drives: Drives | None = None):
        """``drives`` None keeps the drives of the upstream arm model."""
        if layout['schema'] != LAYOUT_SCHEMA or layout['task'] != TASK:
            raise ValueError(f'not a {TASK} layout of {LAYOUT_SCHEMA}: {layout["schema"]}, {layout["task"]}')
        spec = mj.MjSpec()
        spec.option.timestep = TIMESTEP
        spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
        spec.option.noslip_iterations = 3
        floor_z = layout['floor_z']
        spec.worldbody.add_geom(name='floor', type=mj.mjtGeom.mjGEOM_PLANE, size=[3.0, 3.0, 0.1], pos=[0, 0, floor_z])
        spec.worldbody.add_light(pos=[0.4, 0.0, 2.0], dir=[0.0, 0.0, -1.0], type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
        if robot_config.stand_height != -floor_z:
            raise ValueError(f'the stand height {robot_config.stand_height} must reach the floor at {floor_z}')
        yam_rig.RigYamRobot.add_robot_to_scene(robot_config, spec, PREFIX, pos=[0.0, 0.0, floor_z], quat=[1, 0, 0, 0])
        _add_table(spec, layout['table'])
        for wall in layout['walls']:
            spec.worldbody.add_geom(
                name=wall['name'],
                type=mj.mjtGeom.mjGEOM_BOX,
                size=[s / 2 for s in wall['size']],
                pos=wall['center'],
                contype=0,
                conaffinity=0,
                rgba=list(_WALL_RGBA),
            )
        _add_bottle_meshes(spec)
        self.bottles: list[str] = []
        self.tote = ''
        for obj in layout['objects']:
            if obj['model'] == 'water_bottle':
                _add_bottle(spec, obj['name'], obj['pos'], obj['quat'])
                self.bottles.append(obj['name'])
            elif obj['model'] == 'grey_tote':
                _add_tote(spec, obj['name'], obj['pos'], obj['quat'])
                self.tote = obj['name']
            else:
                raise ValueError(f'{TASK} has no object model {obj["model"]}')
        if not self.bottles or not self.tote:
            raise ValueError(f'a {TASK} layout needs bottles and the tote')
        if SQUEEZE_SPRING is not None or SQUEEZE_SOLREF is not None:
            _soften_squeeze(spec, self.bottles)
        self.model = spec.compile()
        self.data = mj.MjData(self.model)
        if drives is not None:
            for side in SIDES:
                for i in range(6):
                    _drive(
                        self.model,
                        f'{PREFIX}{side}_joint{i + 1}',
                        drives.arm_stiffness[i],
                        drives.arm_damping[i],
                        drives.arm_effort[i],
                    )
                _drive(
                    self.model,
                    f'{PREFIX}{side}_gripper',
                    drives.finger_stiffness,
                    drives.finger_damping,
                    drives.finger_effort,
                )
        # MolmoSpaces adds random noise to each arm command by default. A replay plays the rig joints as they were.
        robot_config = robot_config.model_copy(update={'action_noise_config': ActionNoiseConfig(enabled=False)})
        self.robot = yam_rig.RigYamRobot(self.data, robot_config)
        # The finger links of upstream's arm model: link_<left|right>_finger and the pad bodies under them.
        self._finger_bodies = {
            i
            for i in range(self.model.nbody)
            if self.model.body(i).name.startswith(PREFIX)
            and any(part in self.model.body(i).name for part in ('_finger', '_lf_', '_rf_'))
        }
        self._finger_actuator = {side: self.model.actuator(f'{PREFIX}{side}_gripper').id for side in SIDES}
        self._finger_target: dict[str, float] = {}
        self._finger_sent: dict[str, float] = {}
        self._finger_ctrl_max = {
            side: float(self.model.actuator_ctrlrange[self.model.actuator(f'{PREFIX}{side}_gripper').id, 1])
            for side in SIDES
        }

    def reset(self, arm_joints: Any, finger_travel: dict[str, float]) -> None:
        """Put the objects at their layout poses, both arms at ``arm_joints``, and the fingers of each hand at
        ``finger_travel`` (per finger, in metres)."""
        mj.mj_resetData(self.model, self.data)
        for side in SIDES:
            self.robot.robot_view.get_move_group(f'{side}_arm').joint_pos = np.asarray(arm_joints, dtype=np.float64)
            self.data.joint(f'{PREFIX}{side}_left_finger').qpos = finger_travel[side]
            self.data.joint(f'{PREFIX}{side}_right_finger').qpos = -finger_travel[side]
        self.act(dict.fromkeys(SIDES, arm_joints), finger_travel)
        self._finger_sent = dict(self._finger_target)
        mj.mj_forward(self.model, self.data)

    def act(self, arm_targets: dict[str, Any], finger_travel: dict[str, float]) -> None:
        """Set the joint targets of each arm and the finger travel target of each hand (per finger, in metres)."""
        command = {}
        for side in SIDES:
            command[f'{side}_arm'] = np.asarray(arm_targets[side], dtype=np.float64)
            # The upstream gripper actuator drives left_finger, and an equality makes right_finger its mirror.
            travel = min(max(finger_travel[side], 0.0), self._finger_ctrl_max[side])
            command[f'{side}_gripper'] = np.array([travel])
            self._finger_target[side] = travel
        self.robot.update_control(command)
        self.robot.compute_control()
        if FINGER_RATE is None:
            self._finger_sent = dict(self._finger_target)

    def step(self, n: int) -> None:
        if FINGER_RATE is None:
            mj.mj_step(self.model, self.data, nstep=n)
            return
        dmax = FINGER_RATE * self.model.opt.timestep
        for _ in range(n):
            for side in SIDES:
                sent, target = self._finger_sent[side], self._finger_target[side]
                sent += min(max(target - sent, -dmax), dmax)
                self._finger_sent[side] = sent
                self.data.ctrl[self._finger_actuator[side]] = sent
            mj.mj_step(self.model, self.data)

    def finger_travel(self, side: str) -> float:
        return float(self.data.joint(f'{PREFIX}{side}_left_finger').qpos[0])

    def pose(self, body: str) -> tuple[np.ndarray, np.ndarray]:
        """The position and the rotation matrix of ``body`` in the world frame."""
        b = self.data.body(body)
        return b.xpos.copy(), b.xmat.reshape(3, 3).copy()

    def bottle_center(self, bottle: str) -> np.ndarray:
        """The middle of the axis of ``bottle``, in the world frame."""
        pos, rot = self.pose(bottle)
        return pos + rot[:, 2] * BOTTLE_LENGTH / 2

    def in_tote(self, bottle: str) -> bool:
        """True when the middle of the axis of ``bottle`` is inside the tote walls, under the rim."""
        tote_pos, tote_rot = self.pose(self.tote)
        x, y, z = tote_rot.T @ (self.bottle_center(bottle) - tote_pos)
        if not 0.0 < z < TOTE_HEIGHT:
            return False
        half_x, half_y = tote_inner_half_size(z)
        return abs(x) < half_x and abs(y) < half_y

    def items_in_tote(self) -> list[str]:
        return [bottle for bottle in self.bottles if self.in_tote(bottle)]

    def touched_by_fingers(self) -> set[str]:
        """The bottles that a finger touches."""
        names = {self.model.body(bottle).id: bottle for bottle in self.bottles}
        touched = set()
        for contact in self.data.contact:
            bodies = {int(self.model.geom_bodyid[g]) for g in contact.geom}
            if bodies & self._finger_bodies:
                touched |= {names[b] for b in bodies if b in names}
        return touched

    def success(self) -> bool:
        """The RoboLab term: every bottle is in the tote and no finger touches one."""
        return len(self.items_in_tote()) == len(self.bottles) and not self.touched_by_fingers()
