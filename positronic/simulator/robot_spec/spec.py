"""A robot spec, its parts, and the rules that a spec keeps.

This module must work in an isolated interpreter without Positronic installed, so an env server can read and check
a spec.
"""

import math
import re
from collections import Counter
from collections.abc import Hashable, Iterable, Iterator
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, LiteralString, NamedTuple, Self, TypeVar

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    ModelWrapValidatorHandler,
    Tag,
    ValidationError,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)
from pydantic_core import ErrorDetails, PydanticCustomError

if __package__:
    from positronic.simulator.env_server import protocol
else:
    import protocol


class CommandKind(StrEnum):
    """How an env server applies a positronic command to the robot."""

    JOINTS = 'joints'
    POSE = 'pose'
    GRIP = 'grip'


def _validation_error(title: str, errors: list[ErrorDetails]) -> ValidationError:
    """A ``ValidationError`` with ``errors``, each as a custom error with its own type and message.

    ``from_exception_data`` takes a type name only for the types that pydantic knows.
    """
    return ValidationError.from_exception_data(
        title,
        [
            {
                # pydantic_core types the error type and the template as LiteralString. Here they are the type and the
                # message of an error that pydantic made.
                'type': PydanticCustomError(
                    error['type'],  # pyright: ignore[reportArgumentType]
                    error['msg'],  # pyright: ignore[reportArgumentType]
                    error.get('ctx'),
                ),
                'loc': error['loc'],
                'input': error['input'],
            }
            for error in errors
        ],
    )


def _without_tag(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
    """``handler(value)`` for a tagged union, with the tag taken out of the place of each error."""
    try:
        return handler(value)
    except ValidationError as error:
        raise _validation_error(error.title, [{**item, 'loc': item['loc'][1:]} for item in error.errors()]) from None


class Part(BaseModel):
    """A part of a robot spec. Each field that the part does not have is an error."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    @model_validator(mode='wrap')
    @classmethod
    def _refuse_unknown_fields(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        """The part from ``data``. Each unknown field of a mapping is an error that names the fields of the part."""
        unknown = [key for key in data if key not in cls.model_fields] if isinstance(data, dict) else []
        if not unknown:
            return handler(data)
        message = f'not a field of {cls.__name__}; its fields are {", ".join(cls.model_fields)}'
        errors: list[ErrorDetails] = [
            {'type': 'unknown_field', 'loc': (key,), 'msg': message, 'input': data[key]} for key in unknown
        ]
        try:
            handler({key: value for key, value in data.items() if key in cls.model_fields})
        except ValidationError as error:
            errors += error.errors()
        raise _validation_error(cls.__name__, errors)


def _count(count: int) -> BeforeValidator:
    """A validator that refuses a sequence that does not have ``count`` numbers, and a value for each engine."""

    def counted(values: Any) -> Any:
        if isinstance(values, dict):
            raise PydanticCustomError(
                'one_value', 'needs {count} numbers; it takes no value for each engine', {'count': count}
            )
        if isinstance(values, list | tuple) and len(values) != count:
            raise PydanticCustomError(
                'count', 'needs {count} numbers, not {given}', {'count': count, 'given': len(values)}
            )
        return values

    return BeforeValidator(counted)


def _matches(pattern: str, message: LiteralString) -> AfterValidator:
    """A validator that refuses a string that ``pattern`` does not match, with ``message``."""

    def matched(text: str) -> str:
        if re.fullmatch(pattern, text) is None:
            raise PydanticCustomError('pattern', message)
        return text

    return AfterValidator(matched)


_ONE, _PER_ENGINE = 'one', 'per_engine'  # the tags of the two forms of a value of a per-engine type


def _form(one: type | tuple[type, ...], message: str) -> Discriminator:
    """The tag of the form of a value: an instance of ``one`` for every engine, or a mapping with one for each.
    ``message`` is the error for a value of neither form."""

    def form(value: Any) -> str | None:
        if isinstance(value, dict):
            return _PER_ENGINE
        return _ONE if isinstance(value, one) else None

    return Discriminator(form, custom_error_type='per_engine', custom_error_message=message)


# The name of a simulation engine, which the simulator package of the engine states.
Engine = Annotated[str, _matches(r'[A-Za-z0-9_]+', 'not an engine name of letters, digits and underscores')]
Vector3 = Annotated[tuple[float, float, float], _count(3)]
Quaternion = Annotated[tuple[float, float, float, float], _count(4)]
IDENTITY: Quaternion = (1.0, 0.0, 0.0, 0.0)
# The per-engine types: a value for every engine, or one value for each engine of the spec's ``models``. Each field of
# these types says which model a name is in, and which frame a value is in.
Names = Annotated[
    Annotated[str, Tag(_ONE)] | Annotated[dict[Engine, str], Tag(_PER_ENGINE)],
    _form(str, 'needs a name, or a name for each engine'),
    WrapValidator(_without_tag),
]
Positions = Annotated[
    Annotated[Vector3, Tag(_ONE)] | Annotated[dict[Engine, Vector3], Tag(_PER_ENGINE)],
    _form((list, tuple), 'needs 3 numbers, or 3 numbers for each engine'),
    WrapValidator(_without_tag),
]
Rotations = Annotated[
    Annotated[Quaternion, Tag(_ONE)] | Annotated[dict[Engine, Quaternion], Tag(_PER_ENGINE)],
    _form((list, tuple), 'needs a quaternion, or a quaternion for each engine'),
    WrapValidator(_without_tag),
]
# A name that a channel carries after a dot, such as the arm in ``robot_command.left``.
ChannelName = Annotated[str, _matches(r'[A-Za-z0-9_]+', 'not a name of letters, digits and underscores')]
ImportPath = Annotated[str, _matches(r'[\w.]+:\w+', 'not an import path module:attr')]
_Descriptor = Annotated[str, Field(min_length=1)]
Descriptors = Annotated[
    Annotated[_Descriptor, Tag(_ONE)] | Annotated[dict[Engine, _Descriptor], Tag(_PER_ENGINE)],
    _form(str, 'needs a descriptor, or a descriptor for each engine'),
    WrapValidator(_without_tag),
]


class ControlFrame(Part):
    """An arm's ``site`` measured from ``GRIPPER_SITE``, with ``pos`` in metres."""

    pos: Positions
    rot_wxyz: Rotations


class Arm(Part):
    mount: Vector3  # where the arm attaches in the robot's frame, in metres
    # The site that the env measures the arm at, and where the env solves a pose: a name in the model of each engine.
    site: Names
    control_frame: ControlFrame | None = None  # None means the site is at ``GRIPPER_SITE``


class Command(Part):
    """What the env server does with one positronic command channel."""

    kind: CommandKind


class Camera(Part):
    wire: str  # the observation key of the image
    parent: Names  # the body that holds the camera: a name in the built scene
    pos: Positions
    rot_wxyz: Rotations
    # The width and the height, in pixels.
    size: Annotated[tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]], _count(2)]
    focal_px: Annotated[float, Field(gt=0)]


class DataSpec(Part):
    """A robot spec. A code spec is any object whose attributes validate as one."""

    # What the harness sends to the policy and records. The eval config takes the value for the engine of its env.
    descriptor: Descriptors
    # The model entry of each engine that the robot runs on. The server half of each engine reads and checks its entry.
    models: dict[Engine, Any] = {}
    root_in_rig_world: Vector3 = (0.0, 0.0, 0.0)  # where the robot's frame is in the rig's world frame, in metres
    arms: Annotated[dict[ChannelName, Arm], Field(min_length=1)]
    commands: dict[str, Command]  # by positronic command channel
    cameras: dict[str, Camera] = {}
    camera_sets: dict[str, Annotated[tuple[str, ...], Field(min_length=1)]] = {}
    static_meta: ImportPath | None = None  # the function that gives the robot's static meta


# The suffix of a spec data file. Every other spec name is an import path ``module:attr``.
DATA_SUFFIX = '.robot.yaml'


class SpecError(ValueError):
    """A robot spec that is not complete or not consistent, with each of its problems."""

    def __init__(self, source: str, problems: list[str]):
        self.problems = problems
        super().__init__('\n  - '.join([f'robot spec {source} has {len(problems)} problem(s):', *problems]))


_MERGE_TAG = 'tag:yaml.org,2002:merge'  # the tag of a ``<<`` key, which merges another mapping in


class UniqueKeyLoader(yaml.SafeLoader):
    """A YAML loader that refuses a key given twice in one mapping. ``yaml.safe_load`` keeps the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == _MERGE_TAG:
                continue
            key = self.construct_object(key_node, deep=deep)
            # The base loader refuses a key that is not hashable.
            if not isinstance(key, Hashable):
                continue
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    problem=f'the key {key!r} is given twice', problem_mark=key_node.start_mark
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read(path: Path) -> Any:
    """The data in the spec file at ``path``. Raise ``SpecError`` when it cannot be read or is not valid YAML."""
    try:
        return yaml.load(path.read_text(), Loader=UniqueKeyLoader)
    except FileNotFoundError:
        raise SpecError(str(path), ['the file does not exist']) from None
    except OSError as error:
        raise SpecError(str(path), [f'cannot read the file: {error.strerror}']) from None
    except UnicodeDecodeError:
        raise SpecError(str(path), ['the file is not UTF-8 text']) from None
    except yaml.MarkedYAMLError as error:
        where = f'line {error.problem_mark.line + 1}: ' if error.problem_mark else ''
        raise SpecError(str(path), [f'the file is not valid YAML: {where}{error.problem}']) from None
    except yaml.YAMLError as error:
        raise SpecError(str(path), [f'the file is not valid YAML: {error}']) from None


def _problem(error: ErrorDetails) -> str:
    """The place and the rule of a pydantic error, in the words of a spec."""
    loc, message, context = error['loc'], error['msg'], error.get('ctx', {})
    match error['type']:
        case 'enum':
            message = f'must be {context["expected"]}'
        case 'too_short':
            message = f'has {context["actual_length"]} entries, and needs at least {context["min_length"]}'
        case 'missing' if len(loc) == 3 and loc[0] == 'commands' and loc[2] == 'kind':
            loc, message = loc[:-1], f'needs a kind: {", ".join(CommandKind)}'
    if loc and loc[-1] == '[key]':
        return f'{place(*loc[:-2])}: the key {loc[-2]!r}: {message}'
    return f'{place(*loc)}: {message}'


def parse(spec: object, source: str) -> DataSpec:
    """``spec`` as a ``DataSpec``: a mapping from a data file, or the attributes of a code spec.

    Raise ``SpecError`` with every field that has the wrong type or shape; ``source`` names the spec in the message.
    """
    try:
        return DataSpec.model_validate(spec, from_attributes=True)
    except ValidationError as error:
        raise SpecError(source, [_problem(item) for item in error.errors()]) from None


def place(*parts: str | int) -> str:
    """The place of a value in a spec, such as ``models.mujoco.commands['robot_command.left'].actuators``."""
    text = ''
    for part in map(str, parts):
        text += f"['{part}']" if '.' in part else f'.{part}' if text else part
    return text or 'spec'


T = TypeVar('T', bound=str | tuple[float, ...])  # the value of a per-engine type for one engine


def engine_value(value: T | dict[Engine, T], engine: Engine) -> T:
    """The value for ``engine`` of a field that takes one value for every engine, or one value for each engine."""
    return value[engine] if isinstance(value, dict) else value


class ArmChannels(NamedTuple):
    """One arm of a spec: the arm as its channels name it (None for one arm), its name in ``arms``, and the names of its
    command channel and its grip channel."""

    channel_arm: str | None
    name: str
    command: str
    grip: str


def arm_channels(spec: DataSpec) -> Iterator[ArmChannels]:
    """The channels of each arm of ``spec``, in the order of ``arms``."""
    for name in spec.arms:
        arm = None if len(spec.arms) == 1 else name
        yield ArmChannels(
            arm,
            name,
            protocol.arm_channel(protocol.ROBOT_COMMAND, arm),
            protocol.arm_channel(protocol.TARGET_GRIP, arm),
        )


def grip_arms(spec: DataSpec) -> tuple[str | None, ...]:
    """The arms of ``spec`` that have a grip command, as its command and observation channels name them."""
    return tuple(arm.channel_arm for arm in arm_channels(spec) if arm.grip in spec.commands)


def _command_problems(spec: DataSpec) -> Iterator[str]:
    channels = {
        name: channel
        for arm in arm_channels(spec)
        for name, channel in ((arm.command, protocol.ROBOT_COMMAND), (arm.grip, protocol.TARGET_GRIP))
    }
    for name, command in spec.commands.items():
        where = place('commands', name)
        channel = channels.get(name)
        if channel is None:
            yield f'{where}: not a command channel of this spec; its channels are {", ".join(channels)}'
            continue
        kinds = (CommandKind.JOINTS, CommandKind.POSE) if channel == protocol.ROBOT_COMMAND else (CommandKind.GRIP,)
        if command.kind not in kinds:
            yield f'{where}: the kind of a {channel} command is {" or ".join(kinds)}, not {command.kind}'
    for arm in arm_channels(spec):
        if arm.command not in spec.commands:
            yield f'commands: no {arm.command}; each arm needs one'


class _FieldKind(StrEnum):
    """What a field that takes one value for each engine holds, as the noun of its problems."""

    DESCRIPTOR = 'descriptor'
    NAME = 'name'
    POSITION = 'position'
    ROTATION = 'rotation'


def _per_engine_fields(spec: DataSpec) -> Iterator[tuple[str, _FieldKind, Any]]:
    """The place, the kind and the value of each field that takes one value for each engine."""
    yield 'descriptor', _FieldKind.DESCRIPTOR, spec.descriptor
    for name, arm in spec.arms.items():
        yield place('arms', name, 'site'), _FieldKind.NAME, arm.site
        if arm.control_frame is not None:
            yield place('arms', name, 'control_frame', 'pos'), _FieldKind.POSITION, arm.control_frame.pos
            yield place('arms', name, 'control_frame', 'rot_wxyz'), _FieldKind.ROTATION, arm.control_frame.rot_wxyz
    for name, camera in spec.cameras.items():
        yield place('cameras', name, 'parent'), _FieldKind.NAME, camera.parent
        yield place('cameras', name, 'pos'), _FieldKind.POSITION, camera.pos
        yield place('cameras', name, 'rot_wxyz'), _FieldKind.ROTATION, camera.rot_wxyz


def _engine_problems(spec: DataSpec) -> Iterator[str]:
    engines = tuple(spec.models)
    for where, kind, values in _per_engine_fields(spec):
        if isinstance(values, dict):
            yield from (f'{where}: no {kind} for {e}, which models has' for e in engines if e not in values)
            yield from (f'{where}: a {kind} for {e}, which models does not have' for e in values if e not in engines)


def _camera_problems(spec: DataSpec) -> Iterator[str]:
    wires = Counter(camera.wire for camera in spec.cameras.values())
    for name, camera in spec.cameras.items():
        if not camera.wire.startswith(protocol.IMAGE_PREFIX):
            yield f'{place("cameras", name, "wire")}: {camera.wire!r} does not start with {protocol.IMAGE_PREFIX!r}'
        if wires[camera.wire] > 1:
            yield f'{place("cameras", name, "wire")}: another camera has the same wire {camera.wire!r}'
    for name, members in spec.camera_sets.items():
        yield from (
            f'{place("camera_sets", name)}: no camera {member!r} in cameras'
            for member in members
            if member not in spec.cameras
        )


_UNIT_TOLERANCE = 1e-3  # how far the length of a rotation quaternion can be from 1


def quaternion_problems(rotations: Iterable[tuple[str, Quaternion]]) -> Iterator[str]:
    """A problem for each quaternion of ``rotations`` whose length is not 1. Each quaternion comes with its place."""
    for where, rotation in rotations:
        length = math.hypot(*rotation)
        if not math.isfinite(length) or abs(length - 1.0) > _UNIT_TOLERANCE:
            yield f'{where}: the length of the quaternion is {length:.4f}, not 1'


def _rotation_problems(spec: DataSpec) -> Iterator[str]:
    rotations = []
    for where, kind, value in _per_engine_fields(spec):
        if kind is _FieldKind.ROTATION:
            values = value.items() if isinstance(value, dict) else [('', value)]
            rotations += [(f'{where}.{engine}' if engine else where, rotation) for engine, rotation in values]
    yield from quaternion_problems(rotations)


def problems(spec: DataSpec) -> list[str]:
    """Each rule of a robot spec that ``spec`` breaks, with its place in the spec."""
    return [*_command_problems(spec), *_engine_problems(spec), *_camera_problems(spec), *_rotation_problems(spec)]


P = TypeVar('P', bound=Part)


def parse_entry(entry_type: type[P], entry: object, engine: Engine, source: str) -> P:
    """``entry``, the model entry of ``engine`` in a spec, as ``entry_type``: a mapping, or an object with attributes.

    Raise ``SpecError`` with every field that has the wrong type or shape; ``source`` names the spec in the message.
    """
    try:
        return entry_type.model_validate(entry, from_attributes=True)
    except ValidationError as error:
        problems = [_problem({**item, 'loc': ('models', engine, *item['loc'])}) for item in error.errors()]
        raise SpecError(source, problems) from None


def unknown_part_problems(
    spec: DataSpec, engine: Engine, arms: Iterable[str], commands: Iterable[str]
) -> Iterator[str]:
    """A problem for each arm and each command channel of the model entry of ``engine`` that ``spec`` does not have."""
    for arm in arms:
        if arm not in spec.arms:
            yield (
                f'{place("models", engine, "arms", arm)}: not an arm of this spec; its arms are {", ".join(spec.arms)}'
            )
    for channel in commands:
        if channel not in spec.commands:
            yield (
                f'{place("models", engine, "commands", channel)}: not a command channel of this spec; its channels '
                f'are {", ".join(spec.commands)}'
            )
