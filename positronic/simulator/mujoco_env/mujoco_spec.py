"""The MuJoCo half of a robot spec: its model entry, and the check of the entry, which loads no model.

This module must work in an isolated interpreter without positronic installed, so the MuJoCo env server can read a
spec::

    spec = load(name)
    actuators = entry(spec, name).commands['robot_command'].actuators
"""

from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from pydantic import Field

if __package__:
    from positronic.simulator.robot_spec import spec as robot_spec
else:
    import spec as robot_spec

ENGINE = 'mujoco'  # the name of this engine: the key of its entry in ``models``


class MujocoGripper(robot_spec.Part):
    model: Path
    attach_to: str  # the site that the gripper attaches at: a name in the arm model, before the prefix
    rot_wxyz: robot_spec.Quaternion = robot_spec.IDENTITY  # the turn of the gripper model at ``attach_to``


class Frame(robot_spec.Part):
    """A frame measured from another frame: ``pos`` in metres, and a rotation."""

    pos: robot_spec.Vector3
    rot_wxyz: robot_spec.Quaternion = robot_spec.IDENTITY


class MujocoArm(robot_spec.Part):
    prefix: str | None = None  # what MuJoCo puts before each name of the arm model; None means the arm name and ``/``


class MujocoCommand(robot_spec.Part):
    """The actuators that one command drives. A name is in the arm model or its gripper model, before the prefix."""

    actuators: Annotated[tuple[str, ...], Field(min_length=1)] | None = None  # joints: position actuators, joint order
    actuator: str | None = None  # grip: the actuator of the grip
    closed: float | None = None  # grip: the actuator value where the grip is 1; None means the top of its range


# The fields of a ``MujocoCommand`` that each kind of command takes.
COMMAND_FIELDS = {
    robot_spec.CommandKind.JOINTS: ('actuators',),
    robot_spec.CommandKind.POSE: (),
    robot_spec.CommandKind.GRIP: ('actuator', 'closed'),
}


class MujocoModel(robot_spec.Part):
    """The MuJoCo entry of a spec. ``arms`` and ``commands`` take the names of the arms and the commands of the spec."""

    arm: Path
    gripper: MujocoGripper | None = None  # None when the arm model includes its gripper
    # The base of the arm model, measured from the base of the ``static_meta`` model. None means the same place.
    base: Frame | None = None
    arms: dict[str, MujocoArm] = {}
    # A joints command needs ``actuators``, and a grip command needs ``actuator``. A pose command needs no entry.
    commands: dict[str, MujocoCommand] = {}


def _command_problems(spec: robot_spec.DataSpec, entry: MujocoModel) -> Iterator[str]:
    for channel, command in spec.commands.items():
        where = robot_spec.place('models', ENGINE, 'commands', channel)
        given = entry.commands.get(channel, MujocoCommand())
        fields = COMMAND_FIELDS[command.kind]
        values = given.model_dump(exclude_unset=True, exclude_none=True)
        for field in sorted(values.keys() - set(fields), key=list(MujocoCommand.model_fields).index):
            takes = f'its fields are {", ".join(fields)}' if fields else 'it takes no field'
            yield f'{where}.{field}: not a field of a {command.kind} command; {takes}'
        match command.kind, given:
            case robot_spec.CommandKind.JOINTS, MujocoCommand(actuators=None):
                yield f'{where}: mujoco needs actuators for a joints command'
            case robot_spec.CommandKind.GRIP, MujocoCommand(actuator=None):
                yield f'{where}: mujoco needs actuator for a grip command'


def _actuator_problems(spec: robot_spec.DataSpec, entry: MujocoModel) -> Iterator[str]:
    for arm in robot_spec.arm_channels(spec):
        actuators = joint_actuators(spec, entry, arm.command) or ()
        for actuator, count in Counter(actuators).items():
            if count > 1:
                yield (
                    f'{robot_spec.place("models", ENGINE, "commands", arm.command, "actuators")}: {actuator!r} is '
                    f'given {count} times; each joint needs its own actuator'
                )
        grip = grip_actuator(spec, entry, arm.grip)
        if grip is not None and grip in actuators:
            yield (
                f'{robot_spec.place("models", ENGINE, "commands", arm.grip, "actuator")}: {grip!r} is also an '
                f'actuator of {arm.command}'
            )


def _prefix_problems(spec: robot_spec.DataSpec, entry: MujocoModel) -> Iterator[str]:
    prefixes = {name: prefix(entry, name) for name in spec.arms}
    for name, arm_prefix in prefixes.items():
        if arm_prefix == '':
            yield (
                f'{robot_spec.place("models", ENGINE, "arms", name, "prefix")}: is empty; leave out prefix to use '
                f"'{name}/', or give one that is not empty (MuJoCo 4 warns at each attach with an empty prefix)"
            )
    for arm_prefix, count in Counter(prefixes.values()).items():
        if count > 1 and arm_prefix != '':
            names = ' and '.join(name for name, other in prefixes.items() if other == arm_prefix)
            yield (
                f'{robot_spec.place("models", ENGINE, "arms")}: {names} have the prefix {arm_prefix!r}; MuJoCo needs a '
                'different prefix for each arm'
            )


def entry(spec: robot_spec.DataSpec, name: str) -> MujocoModel:
    """The checked MuJoCo entry of the spec ``name``. Raise ``SpecError`` when it has none, or with each of its
    problems. This check loads no model."""
    if ENGINE not in spec.models:
        raise robot_spec.SpecError(name, ['models: no mujoco entry; the MuJoCo env server needs one'])
    parsed = robot_spec.parse_entry(MujocoModel, spec.models[ENGINE], ENGINE, name)
    problems = [
        *robot_spec.unknown_part_problems(spec, ENGINE, parsed.arms, parsed.commands),
        *_command_problems(spec, parsed),
        *_actuator_problems(spec, parsed),
        *_prefix_problems(spec, parsed),
        *robot_spec.quaternion_problems(
            (robot_spec.place('models', ENGINE, part, 'rot_wxyz'), value.rot_wxyz)
            for part, value in (('base', parsed.base), ('gripper', parsed.gripper))
            if value is not None
        ),
    ]
    if problems:
        raise robot_spec.SpecError(name, problems)
    return parsed


def prefix(entry: MujocoModel, arm: str) -> str:
    """What MuJoCo puts before each name of ``arm``: its ``prefix``, or with no ``prefix`` the arm name and ``/``."""
    given = entry.arms.get(arm, MujocoArm()).prefix
    return f'{arm}/' if given is None else given


def joint_actuators(spec: robot_spec.DataSpec, entry: MujocoModel, channel: str) -> tuple[str, ...] | None:
    """The actuators of the joints command ``channel``, or None when ``channel`` is not a joints command."""
    command = spec.commands.get(channel)
    if command is None or command.kind is not robot_spec.CommandKind.JOINTS:
        return None
    return entry.commands.get(channel, MujocoCommand()).actuators


def grip_actuator(spec: robot_spec.DataSpec, entry: MujocoModel, channel: str) -> str | None:
    """The actuator of the grip command ``channel``, or None when the spec has no grip command ``channel``."""
    command = spec.commands.get(channel)
    if command is None or command.kind is not robot_spec.CommandKind.GRIP:
        return None
    return entry.commands.get(channel, MujocoCommand()).actuator
