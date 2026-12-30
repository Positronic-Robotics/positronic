"""Registry and wire-spec decoding for client-side processors and codecs."""

from collections.abc import Callable
from functools import reduce
from importlib.metadata import EntryPoint, EntryPoints, entry_points
from operator import and_, or_
from typing import Any, cast

from positronic_model_server.serialization import DEFAULT_JPEG_QUALITY
from positronic_model_server.spec import ARGS, LATEST, NAME, PAR, SEQ, VERSION

from positronic import keys
from positronic.policy.base import Processor
from positronic.policy.codecs import (
    BinarizeGripInference,
    BinarizeGripTraining,
    ChangeEEFrame,
    Codec,
    EncodeDepth,
    EncodeImages,
    EncodeInBackground,
    EncodeVideo,
    EndCommand,
    FlipGrip,
    Metadata,
    Resample,
    TransformImages,
)
from positronic.policy.codecs.action import (
    AbsoluteJointsAction,
    AbsolutePositionAction,
    CartesianDeltaAction,
    JointDeltaAction,
    JointPositionAction,
    SetControlMode,
    SplitActionChunk,
)
from positronic.policy.codecs.geometry import ConvertPose
from positronic.policy.codecs.observation import (
    ChangesOnly,
    PackFields,
    RenameObservationFields,
    SelectObservationFields,
    StateObservationCodec,
)
from positronic.policy.compatibility import (
    BIMANUAL_CARTESIAN_ACTION,
    BIMANUAL_JOINTS_ACTION,
    CHUNKED_SCHEDULE,
    ObservationCodecV1,
    PauseOnUnavailable,
    RTCScheduleV1,
    bimanual_cartesian_action_v1,
    bimanual_joints_action_v1,
    chunked_schedule_v2,
    chunked_schedule_v3,
    pack_observation_fields_v1,
    restrict_image_size_v1,
    unpack_action_chunk_v1,
    without_legacy_defaults,
)
from positronic.policy.processors import EndOnField, HoldLatestCommands, InferenceSchedule, Periodic, TrajectoryPlayer
from positronic.policy.sequential import Sequential
from positronic.utils.versions import Version, resolve_version

ComponentFactory = Callable[..., Processor | Codec | dict[str, Any]]


COMPONENTS: dict[str, dict[int, Version[ComponentFactory]]] = {
    component.WIRE_NAME: {component.WIRE_VERSION: Version(component.from_spec_args)}
    for component in (
        EncodeDepth,
        EncodeImages,
        EncodeInBackground,
        EncodeVideo,
        EndCommand,
        EndOnField,
        HoldLatestCommands,
        InferenceSchedule,
        Periodic,
        TrajectoryPlayer,
        BinarizeGripTraining,
        BinarizeGripInference,
        FlipGrip,
        TransformImages,
        ChangeEEFrame,
        ConvertPose,
        ObservationCodecV1,
        StateObservationCodec,
        SelectObservationFields,
        ChangesOnly,
        PackFields,
        RenameObservationFields,
        AbsolutePositionAction,
        CartesianDeltaAction,
        AbsoluteJointsAction,
        JointDeltaAction,
        JointPositionAction,
        SetControlMode,
        SplitActionChunk,
    )
}


COMPONENTS.update({
    Metadata.WIRE_NAME: {Metadata.WIRE_VERSION: Version(lambda values: Metadata(without_legacy_defaults(values)))},
    BIMANUAL_CARTESIAN_ACTION: {1: Version(bimanual_cartesian_action_v1)},
    BIMANUAL_JOINTS_ACTION: {1: Version(bimanual_joints_action_v1)},
    PauseOnUnavailable.WIRE_NAME: {PauseOnUnavailable.WIRE_VERSION: Version(PauseOnUnavailable.from_spec_args)},
    'pack_observation_fields': {1: Version(pack_observation_fields_v1)},
    'unpack_action_chunk': {1: Version(unpack_action_chunk_v1)},
    'restrict_image_size': {1: Version(restrict_image_size_v1)},
})
COMPONENTS[CHUNKED_SCHEDULE] = {2: Version(chunked_schedule_v2), 3: Version(chunked_schedule_v3)}
COMPONENTS[RTCScheduleV1.WIRE_NAME] = {1: Version(RTCScheduleV1.from_spec_args)}
# Version 1 has no `close_only` argument and opens the gripper at or below the threshold.
COMPONENTS[BinarizeGripInference.WIRE_NAME][BinarizeGripInference.BINARY_VERSION] = Version(
    lambda threshold=0.5, key=keys.TARGET_GRIP: BinarizeGripInference(threshold, key)
)
# Version 1 takes no arguments and flips the one-arm channels.
COMPONENTS[FlipGrip.WIRE_NAME][FlipGrip.ONE_ARM_VERSION] = Version(lambda: FlipGrip())
COMPONENTS[HoldLatestCommands.WIRE_NAME][HoldLatestCommands.ASYNC_VERSION] = Version(
    lambda fps: HoldLatestCommands(fps)
)
# Version 1 has no `encoder` argument and encodes with Pillow.
COMPONENTS[EncodeImages.WIRE_NAME][EncodeImages.PILLOW_VERSION] = Version(
    lambda paths=None, quality=DEFAULT_JPEG_QUALITY: EncodeImages(paths, quality)
)
# Version 1 has no `optional` argument, so each field is required.
COMPONENTS[SelectObservationFields.WIRE_NAME][SelectObservationFields.REQUIRED_VERSION] = Version(
    lambda mapping: SelectObservationFields(mapping)
)
# Versions 1 and 2 have no `crop` argument.
COMPONENTS[TransformImages.WIRE_NAME] |= dict.fromkeys(
    (TransformImages.BILINEAR_OR_AREA_VERSION, TransformImages.LINEAR_VERSION),
    Version(
        lambda width, height, mode, resample=Resample.BILINEAR.value, paths=None: TransformImages.from_spec_args(
            width=width, height=height, mode=mode, resample=resample, paths=paths
        )
    ),
)


COMPONENT_ENTRY_POINTS = 'positronic.policy.components'


def _load_component(entry: EntryPoint) -> dict[int, Version[ComponentFactory]]:
    component = entry.load()
    if not (isinstance(component, type) and issubclass(component, Processor | Codec)):
        raise TypeError(f'Component {entry.name!r} names {entry.value}, which is not a Processor or Codec class')
    if component.WIRE_NAME != entry.name:
        raise ValueError(f'Component {entry.name!r} names {entry.value}, whose WIRE_NAME is {component.WIRE_NAME!r}')
    return {component.WIRE_VERSION: Version(component.from_spec_args)}


def _declared_versions(name: str, installed: EntryPoints) -> dict[int, Version[ComponentFactory]]:
    declared = installed.select(name=name)
    if len(declared) + (name in COMPONENTS) > 1:
        sources = [*(['COMPONENTS'] if name in COMPONENTS else []), *(entry.value for entry in declared)]
        raise ValueError(f'Component {name!r} has {len(sources)} declarations: {", ".join(sources)}')
    if name in COMPONENTS:
        return COMPONENTS[name]
    if not declared:
        raise ValueError(
            f'Unknown local-stack entry {name!r}; this build knows {sorted(COMPONENTS.keys() | installed.names)}'
        )
    return _load_component(next(iter(declared)))


def from_spec(node: dict[str, Any]) -> Processor | Codec:
    """Resolve versioned components and expand config translations before constructing their replacements.

    Missing versions mean v1; deprecations warn once per component version in this stack. A name outside
    ``COMPONENTS`` resolves only to a class that an installed package declares in ``COMPONENT_ENTRY_POINTS``.
    """
    installed = entry_points(group=COMPONENT_ENTRY_POINTS)
    catalog: dict[str, dict[int, Version[ComponentFactory]]] = {}
    selected: dict[str, dict[int, ComponentFactory]] = {}

    def build(node: dict[str, Any]) -> Processor | Codec:
        if SEQ in node:
            parts = [build(entry) for entry in node[SEQ]]
            if not parts:
                raise ValueError('A sequential spec must contain at least one component')
            if all(isinstance(part, Codec) for part in parts):
                return reduce(or_, cast(list[Codec], parts))
            return Sequential(parts[0], *parts[1:])
        if PAR in node:
            parts = [build(entry) for entry in node[PAR]]
            if not parts or not all(isinstance(part, Codec) for part in parts):
                raise ValueError('Parallel specs require at least one codec')
            return reduce(and_, cast(list[Codec], parts))
        name, version = node.get(NAME), node.get(VERSION, 1)
        if not isinstance(name, str):
            raise ValueError(f'Unknown local-stack entry {name!r}')
        if name not in catalog:
            catalog[name] = _declared_versions(name, installed)
        if version == LATEST:
            supported = [number for number, entry in catalog[name].items() if entry.implementation is not None]
            if not supported:
                raise ValueError(f'No supported versions of component {name!r}. Upgrade the client.')
            version = max(supported)
        versions = selected.setdefault(name, {})
        if type(version) is not int or version not in versions:
            factory = resolve_version(catalog[name], version, f'component {name!r}')
            versions[version] = factory
        result = versions[version](**node.get(ARGS, {}))
        return build(result) if isinstance(result, dict) else result

    return build(node)
