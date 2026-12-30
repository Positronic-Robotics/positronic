"""A check that each codec preset of a module states, as needs, each camera and camera output that its encoding reads.

Where the needs of a server name a camera, the client drops each camera that they do not name, and it drops each output
of a camera that they do not name. Call ``check_presets`` from the tests of each module of codec presets.
"""

import inspect
from collections.abc import Mapping
from types import ModuleType
from typing import Any

import configuronic as cfn
import numpy as np

from positronic import keys
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import Codec
from positronic.policy.needs import stated_needs

DEFAULT_TASK = 'pick up the cube'


def _binds(config: cfn.Config) -> bool:
    """Whether ``config`` gives each required argument of its target."""
    try:
        inspect.signature(config.target).bind(*config.args, **config.kwargs)
    except TypeError:
        return False
    return True


def presets(module: ModuleType) -> dict[str, cfn.Config]:
    """Each module-level config of ``module`` that builds a codec with no argument, by its name."""
    return {
        name: value
        for name, value in vars(module).items()
        if isinstance(value, cfn.Config) and _binds(value) and isinstance(value.instantiate(), Codec)
    }


def observation(task: str = DEFAULT_TASK) -> dict[str, Any]:
    """An observation of every camera of ``keys`` and of the depth of each exterior camera, with the state of a one-arm
    and of a two-arm rig."""
    rng = np.random.default_rng(0)
    pose = np.array([0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0])
    result: dict[str, Any] = {
        keys.EE_POSE: pose,
        keys.JOINTS: np.zeros(7),
        keys.GRIP: 0.0,
        keys.TASK: task,
        policy_keys.SAMPLE_INDEX: 0,
    }
    for arm in keys.BIMANUAL_ARMS:
        result[keys.arm_signal(keys.EE_POSE, arm)] = pose
        result[keys.arm_signal(keys.JOINTS, arm)] = np.zeros(6)
        result[keys.arm_channel(keys.GRIP, arm)] = 0.0
    for name in vars(keys).values():
        if isinstance(name, str) and keys.is_camera(name):
            result[name] = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    for camera in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2):
        result[keys.camera_output(camera, keys.DEPTH)] = rng.random((240, 320)).astype(np.float32)
    return result


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping):
        return isinstance(right, Mapping) and set(left) == set(right) and all(_same(left[n], right[n]) for n in left)
    if isinstance(left, list | tuple):
        return isinstance(right, list | tuple) and len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return np.array_equal(np.asarray(left), np.asarray(right))
    return left == right


def _encodes_as(preset: cfn.Config, data: dict[str, Any], dropped: set[str], expected: Any) -> bool:
    """Whether ``preset`` encodes ``data`` without the keys of ``dropped`` as ``expected``. A raise is a no."""
    try:
        encoded = preset.instantiate().encode({key: value for key, value in data.items() if key not in dropped})
    except Exception:
        return False
    return _same(encoded, expected)


def unstated_reads(preset: cfn.Config, data: dict[str, Any]) -> list[str]:
    """The cameras and camera outputs of ``data`` that ``preset`` does not state and whose absence changes its encoding
    of ``data``."""
    codec = preset.instantiate()
    stated = stated_needs(codec.meta()).observations
    expected = codec.encode(data)
    unstated = sorted(key for key in data if keys.camera_of(key) is not None and key not in stated)
    read = [key for key in unstated if not _encodes_as(preset, data, {key}, expected)]
    if not read and not _encodes_as(preset, data, set(unstated), expected):
        return unstated
    return read


def check_presets(module: ModuleType, task: str = DEFAULT_TASK) -> None:
    """Raise ``AssertionError`` that names each preset of ``module`` with a camera that it reads and does not state."""
    found = presets(module)
    assert found, f'{module.__name__} has no codec preset that builds with no argument'
    data = observation(task)
    failures = {name: read for name, preset in found.items() if (read := unstated_reads(preset, data))}
    assert not failures, f'{module.__name__}: each preset reads the cameras and does not state them: {failures}'
