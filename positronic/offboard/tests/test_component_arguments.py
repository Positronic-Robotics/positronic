"""The spec arguments of each published component version: the names a spec can give, and the names it must give.

The rule is ``positronic/offboard/README.md`` § Compatibility and deprecation: a change to these names goes in a new
version. ``FROZEN`` holds them for each supported version in ``spec.COMPONENTS``, and a new version adds its entry.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest

from positronic.drivers.roboarm.models import GRIPPER_SITE
from positronic.policy import spec
from positronic.policy.codecs import ChangeEEFrame


@dataclass(frozen=True)
class Arguments:
    required: frozenset[str] = field(default_factory=frozenset)
    optional: frozenset[str] = field(default_factory=frozenset)


def _args(required: tuple[str, ...] = (), optional: tuple[str, ...] = ()) -> Arguments:
    return Arguments(frozenset(required), frozenset(optional))


FROZEN: dict[tuple[str, int], Arguments] = {
    ('absolute_joints_action', 1): _args(
        optional=('tgt_joints_key', 'tgt_grip_key', 'num_joints', 'channel_suffix', 'commands_path')
    ),
    ('absolute_position_action', 1): _args(
        optional=('tgt_ee_pose_key', 'tgt_grip_key', 'rotation_rep', 'channel_suffix', 'commands_path')
    ),
    ('bimanual_cartesian_action', 1): _args(optional=('commands_path',)),
    ('bimanual_joints_action', 1): _args(optional=('num_joints', 'commands_path')),
    ('binarize_grip_inference', 1): _args(optional=('threshold', 'key')),
    ('binarize_grip_inference', 2): _args(optional=('threshold', 'key', 'close_only')),
    ('binarize_grip_training', 1): _args(required=('keys',), optional=('threshold',)),
    ('cartesian_delta_action', 1): _args(optional=('action_key', 'channel_suffix', 'rotation_rep', 'commands_path')),
    ('change_ee_frame', 2): _args(required=('site', 'transform'), optional=('keys', 'commands_path')),
    ('changes_only', 1): _args(required=('fields',), optional=('comparators',)),
    ('chunked_schedule', 2): _args(required=('fps',), optional=('horizon_sec', 'record_stats', 'inference_lead')),
    ('chunked_schedule', 3): _args(
        required=('fps',), optional=('horizon_sec', 'record_stats', 'inference_lead', 'replan_on_error')
    ),
    ('convert_pose', 1): _args(required=('output_rotation',), optional=('keys', 'input_rotation', 'rotation_offset')),
    ('encode_depth', 1): _args(required=('depths',)),
    ('encode_images', 1): _args(optional=('paths', 'quality')),
    ('encode_images', 2): _args(optional=('paths', 'quality', 'encoder')),
    ('encode_in_background', 1): _args(required=('codec', 'fps')),
    ('encode_video', 1): _args(required=('paths', 'bitrate', 'fps')),
    ('end_command', 1): _args(optional=('field',)),
    ('end_on_field', 1): _args(),
    ('flip_grip', 1): _args(),
    ('flip_grip', 2): _args(optional=('arms', 'commands_path')),
    ('hold_latest_commands', 1): _args(required=('fps',)),
    ('hold_latest_commands', 2): _args(required=('fps',), optional=('synchronous',)),
    ('inference_schedule', 1): _args(
        required=('fps', 'request_timing', 'merge', 'latency_estimate'), optional=('obs_time_key',)
    ),
    ('joint_delta_action', 1): _args(optional=('num_joints', 'channel_suffix', 'commands_path')),
    ('joint_position_action', 1): _args(
        required=('joints_key', 'grip_key'), optional=('num_joints', 'channel_suffix', 'commands_path')
    ),
    ('metadata', 1): _args(required=('values',)),
    ('observation_codec', 1): _args(required=('state', 'images'), optional=('task_field',)),
    ('pack_fields', 1): _args(optional=('encode_layout', 'decode_layout', 'unsqueeze_dims', 'squeeze_dims')),
    ('pack_observation_fields', 1): _args(required=('layout',), optional=('unsqueeze_dims',)),
    ('periodic', 1): _args(required=('fps',), optional=('obs_time_key',)),
    ('rename_observation_fields', 1): _args(required=('mapping',)),
    ('restrict_image_size', 1): _args(optional=('width', 'height', 'resample')),
    ('rtc_schedule', 1): _args(required=('fps', 'call_after_sec', 'latency_estimate')),
    ('select_observation_fields', 1): _args(required=('mapping',)),
    ('select_observation_fields', 2): _args(required=('mapping',), optional=('optional',)),
    ('set_control_mode', 1): _args(required=('mode',)),
    ('split_action_chunk', 1): _args(),
    ('state_observation', 1): _args(required=('state',), optional=('task_field',)),
    ('stop_on_fault', 2): _args(),
    ('trajectory_player', 1): _args(optional=('plan_key', 'record_stats', 'replan_on_error')),
    ('transform_images', 1): _args(required=('width', 'height', 'mode'), optional=('resample', 'paths')),
    ('transform_images', 2): _args(required=('width', 'height', 'mode'), optional=('resample', 'paths')),
    ('transform_images', 3): _args(required=('width', 'height', 'mode'), optional=('resample', 'paths', 'crop')),
    ('unpack_action_chunk', 1): _args(required=('fields',), optional=('squeeze_dims',)),
}

# A ``from_spec_args`` override that builds a constructor argument from other spec arguments, which it reads by name.
_SPEC_FORMS: dict[type, dict[str, tuple[str, ...]]] = {ChangeEEFrame: {'frame': ('site', 'transform')}}


def _spec_arguments(factory: Callable[..., Any]) -> Arguments:
    """The spec arguments that ``factory`` accepts. A class's ``from_spec_args`` passes them to its constructor."""
    forms: dict[str, tuple[str, ...]] = {}
    built = getattr(factory, '__self__', None)
    if isinstance(built, type) and factory.__name__ == 'from_spec_args':
        if built.__init__ is object.__init__:
            return Arguments()
        forms = _SPEC_FORMS.get(built, {})
        factory = built.__init__
    required, optional = set(), set()
    for parameter in inspect.signature(factory).parameters.values():
        if parameter.name == 'self':
            continue
        assert parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD), (
            f'{factory.__qualname__} takes *{parameter.name}, so its accepted arguments have no fixed set'
        )
        names = forms.get(parameter.name, (parameter.name,))
        (required if parameter.default is parameter.empty else optional).update(names)
    return Arguments(frozenset(required), frozenset(optional))


def _published_versions() -> set[tuple[str, int]]:
    return {
        (name, number)
        for name, versions in spec.COMPONENTS.items()
        for number, version in versions.items()
        if version.implementation is not None
    }


def test_each_supported_component_version_has_a_frozen_argument_set():
    published = _published_versions()
    assert published - FROZEN.keys() == set(), 'add the arguments of each new version to FROZEN'
    assert FROZEN.keys() - published == set(), 'a removed or unregistered version keeps no entry in FROZEN'


@pytest.mark.parametrize(('name', 'number'), sorted(FROZEN))
def test_a_published_component_version_keeps_its_arguments(name, number):
    implementation = spec.COMPONENTS[name][number].implementation
    assert implementation is not None
    assert _spec_arguments(implementation) == FROZEN[name, number], (
        f'{name} v{number} changed the arguments it accepts. Keep them, and put the change in a new version. '
        'Where only the constructor changed and `from_spec_args` still reads the same spec names, map them in '
        '_SPEC_FORMS.'
    )


def test_change_ee_frame_takes_the_spec_forms_of_its_frame():
    factory = spec.COMPONENTS[ChangeEEFrame.WIRE_NAME][ChangeEEFrame.WIRE_VERSION].implementation
    assert factory is not None
    identity = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert isinstance(factory(site=GRIPPER_SITE, transform=identity), ChangeEEFrame)
