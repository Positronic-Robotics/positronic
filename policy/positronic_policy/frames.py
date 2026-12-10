"""Where each pose signal sits: the ``EE_FRAMES`` entry that a rig, a recording and a policy state."""

from collections.abc import Callable, Mapping
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, BeforeValidator, ConfigDict, PlainSerializer, TypeAdapter

from positronic_policy import geom
from positronic_policy.extensions import MODEL_FRAME_CHECK, extension
from positronic_policy.signal_keys import EE_FRAMES, POSE_SIGNALS, URDF

_QUAT = geom.Rotation.Representation.QUAT


def _transform_from_vector(value: Any) -> Any:
    if isinstance(value, geom.Transform3D):
        return value
    return geom.Transform3D.from_vector(np.asarray(value, dtype=np.float64), _QUAT)


# A ``[tx,ty,tz,qw,qx,qy,qz]`` vector in a dump.
Offset = Annotated[
    geom.Transform3D,
    BeforeValidator(_transform_from_vector),
    PlainSerializer(lambda transform: transform.as_vector(_QUAT).tolist(), return_type=list[float]),
]


class EEFrame(BaseModel):
    """Where a pose signal sits: ``offset`` from ``site``, a site of the robot model."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True, extra='forbid')

    site: str
    offset: Offset = geom.Transform3D.identity


_EE_FRAMES_SCHEMA = TypeAdapter(dict[str, EEFrame])


def ee_frames_entry(frames: Mapping[str, EEFrame]) -> dict[str, Any]:
    """The ``EE_FRAMES`` entry of a meta or statics dict that states ``frames``."""
    return {EE_FRAMES: _EE_FRAMES_SCHEMA.dump_python(dict(frames), mode='json')}


def parse_ee_frames(entry: Any) -> dict[str, EEFrame]:
    """The ``EEFrame`` per pose signal that an ``EE_FRAMES`` entry states."""
    return _EE_FRAMES_SCHEMA.validate_python(entry)


def stated_frames(
    statics: Any, check_model: Callable[[Any, Mapping[str, EEFrame]], None] | None = None
) -> dict[str, EEFrame]:
    """Where each pose signal of a rig, a recording or a policy sits, from its ``EE_FRAMES`` entry.

    Raise when a ``POSE_SIGNALS`` entry has no frame, or when the carried model has no site that a frame names. This
    layer cannot load a model: ``check_model`` checks the sites, by default the ``model_frame_check`` extension, and
    with neither the sites go unchecked.
    """
    frames = parse_ee_frames(statics[EE_FRAMES]) if EE_FRAMES in statics else {}
    pose_signals = statics[POSE_SIGNALS] if POSE_SIGNALS in statics else []
    unstated = [name for name in pose_signals if name not in frames]
    if unstated:
        raise ValueError(f'Pose signals {unstated} state no {EE_FRAMES} entry')
    if URDF in statics and (check := check_model or extension(MODEL_FRAME_CHECK)) is not None:
        check(statics[URDF], frames)
    return frames
