"""The contact sensors between two scene objects that the checks of a RoboLab task can read.

RoboLab makes one contact sensor for each pair of a task's contact objects
(``robolab.core.sensors.contact_sensor_utils.create_contact_sensors``), and Isaac Lab updates each of them at every
physics substep. A check of ``robolab.core.task.conditionals`` reads only pairs of the objects that its own arguments
name, so the other pair sensors add time to a step and no result.

This module must work in RoboLab's isolated interpreter without Positronic installed.
"""

from collections.abc import Callable, Iterator, Mapping
from functools import partial
from inspect import signature
from itertools import combinations
from typing import Any


def _checks(env_cfg: Any) -> Iterator[tuple[Callable[..., Any], Mapping[str, Any]]]:
    """Each check of the task's terminations and subtasks, with its keyword arguments."""
    for term in vars(env_cfg.terminations).values():
        if term is not None:
            yield term.func, term.params
    for subtask in env_cfg.subtasks or ():
        for chain in subtask.conditions.values():
            for condition, _score in chain:
                if isinstance(condition, partial):
                    yield condition.func, condition.keywords
                else:
                    yield condition, {}


def _names(value: Any) -> Iterator[str]:
    """Every string in ``value``, at any depth of its lists and mappings."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        yield from _names(list(value.values()))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _names(item)


# The modules whose checks read only pairs of the objects in their arguments, or no contact. A module below one of
# them counts too.
_KNOWN_CHECK_MODULES = ('robolab.core.task.conditionals', 'isaaclab.envs.mdp')


def _states_its_reads(check: Callable[..., Any], arguments: Mapping[str, Any]) -> bool:
    """Whether the ``arguments`` of ``check`` name every object whose contact it reads."""
    if not any(check.__module__ == known or check.__module__.startswith(f'{known}.') for known in _KNOWN_CHECK_MODULES):
        return False
    # A counting check of ``conditionals`` with ``object=None``, its default, counts every contact object.
    counted = signature(check).parameters.get('object')
    return counted is None or arguments.get('object', counted.default) is not None


def unread_pairs(env_cfg: Any) -> list[tuple[str, str]]:
    """The pairs of contact objects that no check of the task can read, each in the order of ``contact_object_list``.

    The list is empty when the task has a check whose reads its arguments do not state.
    """
    objects = env_cfg.contact_object_list
    read: set[frozenset[str]] = set()
    for check, arguments in _checks(env_cfg):
        if not _states_its_reads(check, arguments):
            return []
        named = set(objects).intersection(_names(arguments))
        read.update(frozenset(pair) for pair in combinations(named, 2))
    return [pair for pair in combinations(objects, 2) if frozenset(pair) not in read]


def remove_unread(env_cfg: Any) -> None:
    """Take the sensor of each of ``unread_pairs`` out of the scene of ``env_cfg``, before the env is built."""
    for first, second in unread_pairs(env_cfg):
        delattr(env_cfg.scene, f'{first}__{second}')
