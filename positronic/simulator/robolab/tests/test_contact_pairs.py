"""The pair sensors that ``contact_pairs`` takes out of a scene, for fakes of RoboLab's env cfg and of its checks.

Each fake check carries the signature and the module of the RoboLab or Isaac Lab check of the same name.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations
from types import SimpleNamespace
from typing import Any

import pytest

from positronic.simulator.robolab import contact_pairs


def _in_module(module: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def move(check: Callable[..., Any]) -> Callable[..., Any]:
        check.__module__ = module
        return check

    return move


@_in_module('isaaclab.envs.mdp.terminations')
def time_out(env: Any) -> None: ...


@_in_module('robolab.core.task.conditionals')
def object_in_container(env: Any, object: str | list[str], container: str) -> None: ...


@_in_module('robolab.core.task.conditionals')
def object_groups_in_containers(env: Any, groups: list[dict]) -> None: ...


@_in_module('robolab.core.task.conditionals')
def stacked(env: Any, objects: list[str], order: str | None = None) -> None: ...


@_in_module('robolab.core.task.conditionals')
def object_count_on_surface(env: Any, surface: str, count: int, object: str | list[str] | None = None) -> None: ...


@_in_module('a_task_library')
def library_goal(env: Any, task_id: str) -> None: ...


@dataclass
class _Term:
    func: Callable[..., Any]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Subtask:
    conditions: dict[str, list[tuple[Callable[..., Any], float]]]


_OBJECTS = ['table', 'bin', 'lizard', 'cube']


def _env_cfg(success: _Term, subtasks: list[_Subtask] | None = None) -> Any:
    """An env cfg with the sensors that RoboLab makes for ``_OBJECTS`` and one gripper."""
    names = ['gripper__all_objs', *(f'gripper__{name}' for name in _OBJECTS)]
    names += [f'{first}__{second}' for first, second in combinations(_OBJECTS, 2)]
    return SimpleNamespace(
        contact_object_list=list(_OBJECTS),
        scene=SimpleNamespace(num_envs=8, **{name: object() for name in names}),
        terminations=SimpleNamespace(time_out=_Term(time_out), success=success),
        subtasks=subtasks,
    )


def _remove_unread_and_list_pairs(env_cfg: Any) -> set[str]:
    contact_pairs.remove_unread(env_cfg)
    return {name for name in vars(env_cfg.scene) if '__' in name and not name.startswith('gripper__')}


@pytest.mark.parametrize(
    ('success', 'left'),
    [
        (_Term(object_in_container, {'object': 'cube', 'container': 'bin'}), {'bin__cube'}),
        (
            _Term(object_in_container, {'object': ['lizard', 'cube'], 'container': 'bin'}),
            {'bin__lizard', 'bin__cube', 'lizard__cube'},
        ),
        (_Term(object_groups_in_containers, {'groups': [{'object': ['lizard'], 'container': 'bin'}]}), {'bin__lizard'}),
        (
            _Term(stacked, {'objects': ['cube', 'lizard', 'bin'], 'order': None}),
            {'bin__lizard', 'bin__cube', 'lizard__cube'},
        ),
        (_Term(object_count_on_surface, {'surface': 'table', 'count': 1, 'object': ['cube']}), {'table__cube'}),
    ],
)
def test_the_pairs_that_one_check_names_stay(success: _Term, left: set[str]):
    assert _remove_unread_and_list_pairs(_env_cfg(success)) == left


def test_the_pairs_of_a_subtask_condition_stay_beside_those_of_the_success_check():
    condition = partial(object_in_container, object='lizard', container='table')
    env_cfg = _env_cfg(
        _Term(object_in_container, {'object': 'cube', 'container': 'bin'}), [_Subtask({'lizard': [(condition, 1.0)]})]
    )

    assert _remove_unread_and_list_pairs(env_cfg) == {'bin__cube', 'table__lizard'}


def test_the_gripper_sensors_and_the_other_scene_fields_stay():
    env_cfg = _env_cfg(_Term(object_in_container, {'object': 'cube', 'container': 'bin'}))
    before = dict(vars(env_cfg.scene))

    pairs = _remove_unread_and_list_pairs(env_cfg)

    kept = {name for name in before if name.startswith('gripper__')} | {'num_envs'} | pairs
    assert vars(env_cfg.scene) == {name: before[name] for name in before if name in kept}


@pytest.mark.parametrize(
    'success',
    [
        _Term(library_goal, {'task_id': 'cube_in_bin'}),
        _Term(object_count_on_surface, {'surface': 'table', 'count': 1}),
        _Term(object_count_on_surface, {'surface': 'table', 'count': 1, 'object': None}),
    ],
)
def test_every_pair_stays_when_a_check_does_not_name_the_objects_it_reads(success: _Term):
    assert len(_remove_unread_and_list_pairs(_env_cfg(success))) == 6
