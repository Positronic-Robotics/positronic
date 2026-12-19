"""Each codec preset states, as needs, each camera that its encoding reads.

A client drops each image that the needs of a server do not name, where those needs name an image. A codec that reads
a camera it does not state then loses that camera as soon as another codec of its stack states a camera.
"""

import importlib
import importlib.util
import inspect
import pkgutil
from collections.abc import Iterator, Mapping
from typing import Any

import configuronic as cfn
import numpy as np
import pytest

from positronic import keys
from positronic.policy import keys as policy_keys
from positronic.policy.codecs import Codec
from positronic.policy.needs import stated_needs
from positronic.vendors.abc_dit.codecs import MULTITASK_200K_PROMPTS


def _codec_modules() -> Iterator[str]:
    yield 'positronic.cfg.codecs'
    vendors = importlib.import_module('positronic.vendors')
    for vendor in pkgutil.iter_modules(vendors.__path__):
        if importlib.util.find_spec(f'positronic.vendors.{vendor.name}.codecs') is not None:
            yield f'positronic.vendors.{vendor.name}.codecs'


def _binds(config: cfn.Config) -> bool:
    """Whether ``config`` gives each required argument of its target."""
    try:
        inspect.signature(config.target).bind(*config.args, **config.kwargs)
    except TypeError:
        return False
    return True


def _presets() -> dict[str, cfn.Config]:
    """Each module-level config of a codec module that builds a codec with no argument, by its dotted name."""
    presets = {}
    for module_name in _codec_modules():
        for name, value in vars(importlib.import_module(module_name)).items():
            if isinstance(value, cfn.Config) and _binds(value) and isinstance(value.instantiate(), Codec):
                presets[f'{module_name}.{name}'] = value
    return presets


PRESETS = _presets()


def _is_camera(name: str) -> bool:
    return name.startswith((keys.IMAGE_PREFIX, *keys.ON_ASK_PREFIXES))


def _observation() -> dict[str, Any]:
    """An observation of every camera and depth key, with the state of a one-arm and of a two-arm rig."""
    rng = np.random.default_rng(0)
    pose = np.array([0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0])
    observation: dict[str, Any] = {
        keys.EE_POSE: pose,
        keys.JOINTS: np.zeros(7),
        keys.GRIP: 0.0,
        keys.TASK: next(iter(MULTITASK_200K_PROMPTS)),
        policy_keys.SAMPLE_INDEX: 0,
    }
    for arm in keys.BIMANUAL_ARMS:
        observation[keys.arm_signal(keys.EE_POSE, arm)] = pose
        observation[keys.arm_signal(keys.JOINTS, arm)] = np.zeros(6)
        observation[keys.arm_channel(keys.GRIP, arm)] = 0.0
    for name in vars(keys).values():
        if isinstance(name, str) and name.startswith(keys.IMAGE_PREFIX) and name != keys.IMAGE_PREFIX:
            observation[name] = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    for name in (keys.EXTERIOR_DEPTH, keys.EXTERIOR_DEPTH_2):
        observation[name] = rng.random((240, 320)).astype(np.float32)
    return observation


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping):
        return isinstance(right, Mapping) and set(left) == set(right) and all(_same(left[n], right[n]) for n in left)
    if isinstance(left, list | tuple):
        return isinstance(right, list | tuple) and len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return np.array_equal(np.asarray(left), np.asarray(right))
    return left == right


def _encodes_as(preset: cfn.Config, observation: dict[str, Any], dropped: set[str], expected: Any) -> bool:
    """Whether ``preset`` encodes ``observation`` without the keys of ``dropped`` as ``expected``."""
    try:
        encoded = preset.instantiate().encode({key: value for key, value in observation.items() if key not in dropped})
    except Exception:
        return False
    return _same(encoded, expected)


@pytest.mark.parametrize('name', sorted(PRESETS))
def test_a_codec_preset_states_each_camera_that_its_encoding_reads(name: str):
    preset, observation = PRESETS[name], _observation()
    codec = preset.instantiate()
    stated = stated_needs(codec.meta).observations
    expected = codec.encode(observation)

    unstated = sorted(key for key in observation if _is_camera(key) and key not in stated)
    read = [key for key in unstated if not _encodes_as(preset, observation, {key}, expected)]
    assert not read, f'{name} reads {read} and states only {list(stated)}'
    assert _encodes_as(preset, observation, set(unstated), expected)


def test_the_walk_reaches_the_codecs_of_each_vendor():
    walked = {name.rsplit('.', 1)[0] for name in PRESETS}

    assert walked == set(_codec_modules())
