"""Build a robot from its spec in a MuJoCo scene, and check the spec against its models.

This module must work in an isolated interpreter without positronic installed, so the MuJoCo env server can build a
robot::

    robot = build(load(path), str(path), path.parent, scene)
    model = robot.scene.compile()
    closed = robot.entry.commands['target_grip'].closed
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import mujoco
import mujoco_menagerie
import numpy as np

if __package__:
    from positronic.simulator.mujoco_env import mujoco_spec
    from positronic.simulator.robot_spec import spec as robot_spec
else:
    import mujoco_spec
    import spec as robot_spec

# The first part of a model path that names a file of a Menagerie model: ``menagerie/<directory>/<file>``.
MENAGERIE = 'menagerie'
ROOT = 'root'  # the body of the robot's frame
# What a separate gripper model has before each name, after the prefix of its arm.
GRIPPER_PREFIX = 'gripper/'
CAMERA_PREFIX = 'camera/'
HOME = 'home'  # the keyframe of an arm or gripper model that gives where its joints start
# The naming rules of the spec, which the name problems give.
_MODEL_NAME = 'the spec gives a name in the model file, before the prefix'
_SCENE_NAME = 'the spec gives the full name in the built scene, with the prefix'


@dataclass(frozen=True)
class Binding:
    """The names in the built scene that one positronic command drives."""

    kind: robot_spec.CommandKind
    site: str  # the site of the arm
    actuators: tuple[str, ...]  # in joint order
    joints: tuple[str | None, ...]  # the joint of each actuator; None for an actuator that does not move one joint


@dataclass(frozen=True)
class Robot:
    """A robot built in a scene, with the binding of each command, by positronic command channel."""

    scene: mujoco.MjSpec
    entry: mujoco_spec.MujocoModel  # the entry that the robot is built from
    bindings: dict[str, Binding]
    # The start of each joint and each actuator that the ``HOME`` keyframe of its model gives, by name in the scene.
    home_qpos: dict[str, tuple[float, ...]]
    home_ctrl: dict[str, float]


def model_path(path: Path, directory: Path) -> Path:
    """The file of the model path ``path`` of a spec whose relative paths start at ``directory``.

    A path ``menagerie/<directory>/<file>`` is in the Menagerie model ``<directory>``, which downloads on first use.
    """
    parts = path.parts
    if len(parts) > 2 and parts[0] == MENAGERIE:
        return mujoco_menagerie.get(parts[1]).path().joinpath(*parts[2:])
    return directory / path


# The fields of ``mjOption`` in the order of ``MJOPTION_FIELDS`` in mujoco/mjxmacro.h. Bit i of
# ``MjSpec.authored.option`` is set when the model file gives field i.
_OPTION_FIELDS = (
    *('timestep', 'impratio', 'tolerance', 'ls_tolerance', 'noslip_tolerance', 'ccd_tolerance', 'sleep_tolerance'),
    *('gravity', 'wind', 'magnetic', 'density', 'viscosity', 'o_margin', 'o_solref', 'o_solimp', 'o_friction'),
    *('integrator', 'cone', 'jacobian', 'solver', 'iterations', 'ls_iterations', 'noslip_iterations'),
    *('ccd_iterations', 'disableflags', 'enableflags', 'disableactuator', 'sdf_initpoints', 'sdf_iterations'),
)
# The option fields of bits, with the enum of each bit. ``MjSpec.authored`` has a field of the same name that marks
# each bit that the file gives. A bit of ``disableactuator`` is an actuator group.
_OPTION_BITS = {'disableflags': mujoco.mjtDisableBit, 'enableflags': mujoco.mjtEnableBit, 'disableactuator': None}
# Each value of an option field of an enum, as the model file writes it, in the order of the enum.
_OPTION_WORDS = {
    'integrator': ('Euler', 'RK4', 'implicit', 'implicitfast', 'discrete'),
    'cone': ('pyramidal', 'elliptic'),
    'jacobian': ('dense', 'sparse', 'auto'),
    'solver': ('PGS', 'CG', 'Newton'),
}
_OptionKey = tuple[str, int | None]  # an option field, and a bit of it for a field of bits


def _given_options(model: mujoco.MjSpec) -> dict[_OptionKey, Any]:
    """Each option value that the file of ``model`` gives."""
    values = {}
    for index, field in enumerate(_OPTION_FIELDS):
        if model.authored.option >> index & 1 and field not in _OPTION_BITS:
            values[field, None] = np.asarray(getattr(model.option, field)).tolist()
    for field in _OPTION_BITS:
        given, value = getattr(model.authored, field), getattr(model.option, field)
        values.update(((field, bit), value >> bit & 1) for bit in range(given.bit_length()) if given >> bit & 1)
    return values


def _option_text(key: _OptionKey, value: Any) -> str:
    field, bit = key
    if bit is not None:
        enum = _OPTION_BITS[field]
        name = f'group {bit}' if enum is None else enum(1 << bit).name
        return f'{field} {name} = {value}'
    return f'{field} {_OPTION_WORDS[field][value] if field in _OPTION_WORDS else value}'


def _scene_option(options: dict[str, dict[_OptionKey, Any]]) -> tuple[dict[_OptionKey, Any], list[str]]:
    """The option values that the models give the scene, and a problem for each value that two models give
    differently. ``options`` has the values of each model, by the place of its path in the spec."""
    merged, givers, problems = {}, {}, []
    for where, values in options.items():
        for key, value in values.items():
            if key not in merged:
                merged[key], givers[key] = value, where
            elif merged[key] != value:
                problems.append(
                    f'{where}: the model gives the option {_option_text(key, value)}, and the model of {givers[key]} '
                    f'gives {_option_text(key, merged[key])}; the scene has one value of each option, so the two '
                    'models cannot be used together'
                )
    return merged, problems


def _set_option(scene: mujoco.MjSpec, option: dict[_OptionKey, Any]) -> None:
    for (field, bit), value in option.items():
        if bit is None:
            setattr(scene.option, field, value)
        else:
            flags = getattr(scene.option, field)
            setattr(scene.option, field, flags | 1 << bit if value else flags & ~(1 << bit))


class _Part(Enum):
    """A model of a spec: the arm model, or the separate gripper model."""

    ARM = 'arm'
    GRIPPER = 'gripper'


# The actuator dynamics under which the control value sets the position that a position actuator holds: none, or a
# filter of the control value. Under an integrator, the integral of the control value sets it.
_HOLDING_DYNAMICS = (mujoco.mjtDyn.mjDYN_NONE, mujoco.mjtDyn.mjDYN_FILTER, mujoco.mjtDyn.mjDYN_FILTEREXACT)


class _Models:
    """The arm model and the gripper model of a spec, each compiled alone, with names before the prefix."""

    def __init__(self, models: dict[_Part, mujoco.MjModel]):
        self.models = models

    def holders(self, kind: mujoco.mjtObj, name: str) -> list[_Part]:
        """The parts whose model has an object of ``kind`` called ``name``."""
        return [part for part, model in self.models.items() if mujoco.mj_name2id(model, kind, name) >= 0]

    def holder(self, kind: mujoco.mjtObj, name: str) -> _Part:
        """The part whose model has the object of ``kind`` called ``name``, which is in one part."""
        (part,) = self.holders(kind, name)
        return part

    def where(self) -> str:
        return 'the arm model' + (' or the gripper model' if _Part.GRIPPER in self.models else '')

    def actuator(self, part: _Part, name: str) -> tuple[mujoco.MjModel, int]:
        """The model of ``part`` and the id of its actuator ``name``."""
        model = self.models[part]
        return model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)

    @staticmethod
    def _is_position(model: mujoco.MjModel, index: int) -> bool:
        """Whether actuator ``index`` holds one hinge or slide joint at a position that its control value sets."""
        if model.actuator_trntype[index] != mujoco.mjtTrn.mjTRN_JOINT:
            return False
        joint = model.actuator_trnid[index, 0]
        return (
            mujoco.mjtJoint(model.jnt_type[joint]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
            and mujoco.mjtDyn(model.actuator_dyntype[index]) in _HOLDING_DYNAMICS
            and model.actuator_gaintype[index] == mujoco.mjtGain.mjGAIN_FIXED
            and model.actuator_biastype[index] == mujoco.mjtBias.mjBIAS_AFFINE
            and model.actuator_gainprm[index, 0] > 0
            and math.isclose(model.actuator_biasprm[index, 1], -model.actuator_gainprm[index, 0])
        )

    def joint_actuators(self, grip: str | None) -> tuple[str, ...]:
        """The position actuators of the arm model less ``grip``, in model order."""
        model = self.models[_Part.ARM]
        names = (model.actuator(index).name for index in range(model.nu) if self._is_position(model, index))
        return tuple(name for name in names if name != grip)


def _grip_problems(models: _Models, grip: str, where: str) -> Iterator[str]:
    model, index = models.actuator(models.holder(mujoco.mjtObj.mjOBJ_ACTUATOR, grip), grip)
    if model.actuator_biastype[index] != mujoco.mjtBias.mjBIAS_AFFINE:
        yield f'{where}: the actuator {grip!r} has no affine bias'
    low, high = model.actuator_ctrlrange[index]
    if not model.actuator_ctrllimited[index] or low == high:
        yield f'{where}: the actuator {grip!r} has no control range, and a grip scales onto that range'


def _model_problems(spec: robot_spec.DataSpec, entry: mujoco_spec.MujocoModel, models: _Models) -> Iterator[str]:
    engine = mujoco_spec.ENGINE
    if entry.gripper is not None and _Part.ARM not in models.holders(mujoco.mjtObj.mjOBJ_SITE, entry.gripper.attach_to):
        where = robot_spec.place('models', engine, 'gripper', 'attach_to')
        yield f'{where}: no site {entry.gripper.attach_to!r} in the arm model; {_MODEL_NAME}'
    names = [
        (robot_spec.place('arms', name, 'site'), mujoco.mjtObj.mjOBJ_SITE, robot_spec.engine_value(arm.site, engine))
        for name, arm in spec.arms.items()
    ]
    for channel in spec.commands:
        where = robot_spec.place('models', engine, 'commands', channel, 'actuators')
        actuators = mujoco_spec.joint_actuators(spec, entry, channel) or ()
        names += [(where, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator) for actuator in actuators]
        if (grip := mujoco_spec.grip_actuator(spec, entry, channel)) is not None:
            where = robot_spec.place('models', engine, 'commands', channel, 'actuator')
            names.append((where, mujoco.mjtObj.mjOBJ_ACTUATOR, grip))
    found = set()
    for where, kind, name in names:
        holders = models.holders(kind, name)
        what = 'site' if kind == mujoco.mjtObj.mjOBJ_SITE else 'actuator'
        if not holders:
            yield f'{where}: no {what} {name!r} in {models.where()}; {_MODEL_NAME}'
        elif len(holders) > 1:
            yield f'{where}: the {what} {name!r} is in the arm model and in the gripper model; it must be in one'
        elif kind == mujoco.mjtObj.mjOBJ_ACTUATOR:
            found.add(name)
    for arm in robot_spec.arm_channels(spec):
        actuators = mujoco_spec.joint_actuators(spec, entry, arm.command)
        grip = mujoco_spec.grip_actuator(spec, entry, arm.grip)
        if actuators is not None and set(actuators) <= found:
            expected = models.joint_actuators(grip)
            if actuators != expected:
                yield (
                    f'{robot_spec.place("models", engine, "commands", arm.command, "actuators")}: lists '
                    f'{", ".join(actuators)}; the position actuators of the arm model, less the grip actuator, are '
                    f'{", ".join(expected)}, in this order'
                )
        elif actuators is None:
            selected = models.joint_actuators(grip)
            if not selected:
                yield (
                    f'{robot_spec.place("commands", arm.command)}: a pose command drives the position actuators of the '
                    'arm model, less the grip actuator, and the arm model has none'
                )
            elif '' in selected:
                yield (
                    f'{robot_spec.place("commands", arm.command)}: a pose command drives the position actuators of the '
                    'arm model, and one of them has no name; name it in the arm model'
                )
        if grip is not None and grip in found:
            yield from _grip_problems(
                models, grip, robot_spec.place('models', engine, 'commands', arm.grip, 'actuator')
            )


def _with_gravcomp(path: Path) -> mujoco.MjSpec:
    """The model at ``path``, with ``gravcomp`` 1 on each body when no body of the model has a nonzero ``gravcomp``."""
    model = mujoco.MjSpec.from_file(str(path))
    bodies = model.worldbody.find_all(mujoco.mjtObj.mjOBJ_BODY)
    # A model with a nonzero ``gravcomp`` keeps its values: Menagerie's YAM leaves its wrist camera at 0, as the rig
    # does. MuJoCo's default is 0, so a ``gravcomp="0"`` in the file and no ``gravcomp`` give the same body here.
    if not any(body.gravcomp for body in bodies):
        for body in bodies:
            body.gravcomp = 1.0
    return model


def _full_names(spec: robot_spec.DataSpec, entry: mujoco_spec.MujocoModel, scene: mujoco.MjSpec, name: str) -> str:
    """The text that names each body of ``scene`` that is ``name`` with the prefix of an arm, or an empty text."""
    arms = (mujoco_spec.prefix(entry, arm) for arm in spec.arms)
    prefixes = (p for prefix in arms for p in (prefix, prefix + GRIPPER_PREFIX))
    found = [repr(full) for full in dict.fromkeys(p + name for p in prefixes) if scene.body(full) is not None]
    return f', such as {" or ".join(found)}' if found else ''


def _add_cameras(spec: robot_spec.DataSpec, entry: mujoco_spec.MujocoModel, name: str, scene: mujoco.MjSpec) -> None:
    """Add each camera of ``spec`` to its parent body. Raise ``SpecError`` for each parent that is not in ``scene``."""
    engine = mujoco_spec.ENGINE
    parents = {key: robot_spec.engine_value(camera.parent, engine) for key, camera in spec.cameras.items()}
    problems = [
        f'{robot_spec.place("cameras", key, "parent")}: no body {parent!r} in the scene with the arms attached; '
        f'{_SCENE_NAME}{_full_names(spec, entry, scene, parent)}'
        for key, parent in parents.items()
        if scene.body(parent) is None
    ]
    if problems:
        raise robot_spec.SpecError(name, problems)
    for key, camera in spec.cameras.items():
        width, height = camera.size
        intrinsics = camera.intrinsics
        # The sensor has the size of the image, so each length on the sensor is in pixels. The principal offset of
        # MuJoCo goes from the principal point to the centre of the image.
        scene.body(parents[key]).add_camera(
            name=CAMERA_PREFIX + key,
            pos=robot_spec.engine_value(camera.pos, engine),
            quat=robot_spec.engine_value(camera.rot_wxyz, engine),
            resolution=camera.size,
            sensor_size=camera.size,
            focal_length=(intrinsics.fx, intrinsics.fy),
            principal_length=((width - 1) / 2 - intrinsics.cx, (height - 1) / 2 - intrinsics.cy),
        )


def _full(entry: mujoco_spec.MujocoModel, arm: str, part: _Part, name: str) -> str:
    """The name in the built scene of the object ``name`` of the model ``part`` of ``arm``."""
    return mujoco_spec.prefix(entry, arm) + (GRIPPER_PREFIX if part is _Part.GRIPPER else '') + name


def _qpos_end(model: mujoco.MjModel, joint: int) -> int:
    """The end of the ``qpos`` values of ``joint``."""
    width = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4}
    return model.jnt_qposadr[joint] + width.get(mujoco.mjtJoint(model.jnt_type[joint]), 1)


def _home(
    spec: robot_spec.DataSpec, entry: mujoco_spec.MujocoModel, models: _Models
) -> tuple[dict[str, tuple[float, ...]], dict[str, float]]:
    qpos, ctrl = {}, {}
    for part, model in models.models.items():
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, HOME)
        if key < 0:
            continue
        for arm in spec.arms:
            for joint in range(model.njnt):
                # An unnamed joint has no name in the scene, so it starts at qpos0.
                if model.joint(joint).name:
                    values = model.key_qpos[key, model.jnt_qposadr[joint] : _qpos_end(model, joint)]
                    qpos[_full(entry, arm, part, model.joint(joint).name)] = tuple(values.tolist())
            for actuator in range(model.nu):
                if model.actuator(actuator).name:
                    name = _full(entry, arm, part, model.actuator(actuator).name)
                    ctrl[name] = float(model.key_ctrl[key, actuator])
    return qpos, ctrl


def _bindings(spec: robot_spec.DataSpec, entry: mujoco_spec.MujocoModel, models: _Models) -> dict[str, Binding]:
    def binding(arm: str, kind: robot_spec.CommandKind, part: _Part, actuators: tuple[str, ...]) -> Binding:
        names, joints = [], []
        for actuator in actuators:
            model, index = models.actuator(part, actuator)
            names.append(_full(entry, arm, part, actuator))
            moves_joint = model.actuator_trntype[index] == mujoco.mjtTrn.mjTRN_JOINT
            joint = model.joint(model.actuator_trnid[index, 0]).name if moves_joint else None
            joints.append(None if joint is None else _full(entry, arm, part, joint))
        site_name = robot_spec.engine_value(spec.arms[arm].site, mujoco_spec.ENGINE)
        site_part = models.holder(mujoco.mjtObj.mjOBJ_SITE, site_name)
        return Binding(kind, _full(entry, arm, site_part, site_name), tuple(names), tuple(joints))

    bindings = {}
    for arm in robot_spec.arm_channels(spec):
        # Each joint actuator is in the arm model: the model check holds a listed one to its position actuators.
        actuators = mujoco_spec.joint_actuators(spec, entry, arm.command)
        grip = mujoco_spec.grip_actuator(spec, entry, arm.grip)
        if actuators is None:
            actuators = models.joint_actuators(grip)
        bindings[arm.command] = binding(arm.name, spec.commands[arm.command].kind, _Part.ARM, actuators)
        if grip is not None:
            grip_part = models.holder(mujoco.mjtObj.mjOBJ_ACTUATOR, grip)
            bindings[arm.grip] = binding(arm.name, robot_spec.CommandKind.GRIP, grip_part, (grip,))
    return bindings


def build(spec: robot_spec.DataSpec, name: str, directory: Path, scene: mujoco.MjSpec | None = None) -> Robot:
    """The robot of the checked ``spec``, built in ``scene``, or in an empty scene when it is None.

    ``name`` names the spec in the messages. Raise ``SpecError`` with each problem of the model check. After a camera
    problem, ``scene`` holds the arms. Relative model paths start at ``directory``.
    """
    entry = mujoco_spec.entry(spec, name)
    paths = {_Part.ARM: (robot_spec.place('models', mujoco_spec.ENGINE, 'arm'), entry.arm)}
    if entry.gripper is not None:
        paths[_Part.GRIPPER] = (robot_spec.place('models', mujoco_spec.ENGINE, 'gripper', 'model'), entry.gripper.model)
    files, options, compiled, problems = {}, {}, {}, []
    for part, (where, path) in paths.items():
        try:
            files[part] = model_path(path, directory)
            model = mujoco.MjSpec.from_file(str(files[part]))
            options[where] = _given_options(model)
            compiled[part] = model.compile()
        except mujoco_menagerie.MenagerieError as error:
            problems.append(f'{where}: {error}')
        except ValueError as error:
            problems.append(f'{where}: MuJoCo cannot load {files[part]}: {error}')
    if problems:
        raise robot_spec.SpecError(name, problems)
    models = _Models(compiled)
    option, problems = _scene_option(options)
    problems += _model_problems(spec, entry, models)
    if problems:
        raise robot_spec.SpecError(name, problems)

    scene = mujoco.MjSpec() if scene is None else scene
    _set_option(scene, option)
    root = scene.worldbody.add_body(name=ROOT, pos=spec.root_in_rig_world)
    base = entry.base or mujoco_spec.Frame(pos=(0.0, 0.0, 0.0))
    for arm_name, arm in spec.arms.items():
        frame = root.add_frame(pos=[m + b for m, b in zip(arm.mount, base.pos, strict=True)], quat=base.rot_wxyz)
        arm_prefix = mujoco_spec.prefix(entry, arm_name)
        scene.attach(_with_gravcomp(files[_Part.ARM]), prefix=arm_prefix, frame=frame)
        if entry.gripper is not None:
            site = scene.site(arm_prefix + entry.gripper.attach_to)
            gripper = scene.attach(_with_gravcomp(files[_Part.GRIPPER]), prefix=arm_prefix + GRIPPER_PREFIX, site=site)
            gripper.quat = np.array(entry.gripper.rot_wxyz)
    _add_cameras(spec, entry, name, scene)
    return Robot(scene, entry, _bindings(spec, entry, models), *_home(spec, entry, models))
