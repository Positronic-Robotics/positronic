"""Gates on RoboLab's subtask conditions: a chain earns its conditions in order, one new condition per step, and a
condition that holds at the reset of an episode counts only after it fails once. ``SubtaskSpec`` describes a subtask
as RoboLab scores it.

``SubtaskCredit.observe`` must run once per step, before RoboLab's chain machine steps. ``reset_credit.SuccessCredit``
gates the success terms. This module runs in RoboLab's isolated interpreter, so it imports nothing from Positronic.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np


class GatedCondition(partial):
    """A subtask condition behind its ``SubtaskCredit``, at position ``index`` of the chain ``chain``.

    It holds the function and the keywords of the condition that it gates, because RoboLab names and logs a condition
    by them (``robolab.core.utils.function_loader.get_callable_info``).
    """

    credit: 'SubtaskCredit'
    chain: int
    index: int

    def __call__(self, /, *args: Any, **kwargs: Any) -> bool:
        env_id = kwargs['env_id']
        if not (self.credit.admits(self, env_id) and self in self.credit.holding(env_id)):
            return False
        # Only the chain machine reads a gated condition, and a condition that counts moves its chain past it.
        self.credit.earn(self, env_id)
        return True

    def holds(self, env: Any, env_id: int) -> bool:
        result = super().__call__(env=env, env_id=env_id)
        # A task condition can answer for every clone at once; RoboLab's chain machine reads the clone it steps.
        return bool(result[env_id] if np.ndim(result) > 0 else result)


class SubtaskCredit:
    """Per scene clone, how far each chain of conditions has come in its episode, the conditions that held at the
    first step of the episode and have not failed since, and the conditions that held at the last step.

    It puts a ``GatedCondition`` in place of each condition of ``subtasks``, which are RoboLab ``Subtask`` objects.
    """

    def __init__(self, num_envs: int, subtasks: Iterable[Any]):
        self._conditions: list[GatedCondition] = []
        chains = 0
        for subtask in subtasks:
            chains += self._gate_subtask(subtask, chains)
        self._started = [False] * num_envs
        self._holding: list[frozenset[GatedCondition]] = [frozenset()] * num_envs
        self._held: list[set[GatedCondition]] = [set() for _ in range(num_envs)]
        # Per clone and chain, the number of conditions at the front of the chain that it has earned in the episode.
        self._earned = [[0] * chains for _ in range(num_envs)]
        self._earning = [[0] * chains for _ in range(num_envs)]

    def _gate_subtask(self, subtask: Any, first_chain: int) -> int:
        """Gate the conditions of ``subtask`` as the chains from ``first_chain`` on, and return how many it takes."""
        groups = subtask.conditions
        # A list expands to one-condition chains: under ``all`` it is one chain, at the place of each in the list.
        as_list = subtask.logical == 'all' and all(len(chain) == 1 for chain in groups.values())
        for position, (group, chain) in enumerate(list(groups.items())):
            number, start = (first_chain, position) if as_list else (first_chain + position, 0)
            groups[group] = [
                (self._gate(condition, number, start + index), score) for index, (condition, score) in enumerate(chain)
            ]
        return 1 if as_list else len(groups)

    def _gate(self, condition: Callable[..., Any], chain: int, index: int) -> GatedCondition:
        # A condition that an earlier ``SubtaskCredit`` gated is a partial of the original condition.
        if isinstance(condition, partial):
            gated = GatedCondition(condition.func, *condition.args, **condition.keywords)
        else:
            gated = GatedCondition(condition)
        gated.credit, gated.chain, gated.index = self, chain, index
        self._conditions.append(gated)
        return gated

    def reset(self, env_ids: Iterable[int] | None = None) -> None:
        """Start the episode of the clones ``env_ids``, or of every clone, again."""
        for env_id in range(len(self._started)) if env_ids is None else env_ids:
            env_id = int(env_id)
            self._started[env_id] = False
            self._holding[env_id] = frozenset()
            self._held[env_id].clear()
            self._earned[env_id] = [0] * len(self._earned[env_id])
            self._earning[env_id] = [0] * len(self._earning[env_id])

    def observe(self, env: Any) -> None:
        """Take in what each chain earned at the last step, and read every condition of every subtask for every clone
        at this step, before the chain machine steps. The chain machine reads these values, so a condition runs once
        per step."""
        for env_id, started in enumerate(self._started):
            self._earned[env_id] = list(self._earning[env_id])
            holding = frozenset(gated for gated in self._conditions if gated.holds(env, env_id))
            self._held[env_id] = self._held[env_id] & holding if started else set(holding)
            self._holding[env_id] = holding
            self._started[env_id] = True

    def holding(self, env_id: int) -> frozenset[GatedCondition]:
        """The conditions that held for clone ``env_id`` at the step that ``observe`` read last. Empty until
        ``observe`` reads the first step of the episode."""
        return self._holding[env_id]

    def observed(self, env_id: int) -> bool:
        """Whether ``observe`` has read a step of the episode of clone ``env_id``."""
        return self._started[env_id]

    def admits(self, condition: GatedCondition, env_id: int) -> bool:
        """Whether ``condition`` counts for clone ``env_id`` at this step when it holds: its chain has earned the
        condition before it, and it has failed since the first step of the episode or did not hold there."""
        if not self.observed(env_id):
            raise RuntimeError(f'clone {env_id} read a condition before SubtaskCredit.observe read its first step')
        in_reach = condition.index <= self._earned[env_id][condition.chain]
        return in_reach and condition not in self._held[env_id]

    def earn(self, condition: GatedCondition, env_id: int) -> None:
        """Record that the chain of ``condition`` earns it at this step. The next condition counts from the next
        step."""
        earning = self._earning[env_id]
        earning[condition.chain] = max(earning[condition.chain], condition.index + 1)


@dataclass(frozen=True)
class ConditionSpec:
    """A condition of a chain, by the name of its function, and its share of the chain's score."""

    name: str
    score: float


@dataclass(frozen=True)
class ChainSpec:
    """A group of a subtask: the conditions that RoboLab's chain machine reads in this order."""

    group: str
    conditions: tuple[ConditionSpec, ...]


def condition_name(condition: Callable[..., Any]) -> str:
    """The name that RoboLab gives ``condition`` (``robolab.core.utils.function_loader.get_callable_info``)."""
    return condition.func.__name__ if isinstance(condition, partial) else condition.__name__


@dataclass(frozen=True)
class SubtaskSpec:
    """A RoboLab ``Subtask`` as RoboLab scores it.

    ``score`` is the weight of the subtask in the task score, and ``k`` the count of chains that ``logical='choose'``
    needs.
    """

    name: str
    score: float
    logical: Literal['all', 'any', 'choose']
    k: int | None
    chains: tuple[ChainSpec, ...]

    @classmethod
    def of(cls, subtask: Any) -> 'SubtaskSpec':
        """The spec of ``subtask``, a RoboLab ``Subtask``, in the order of its groups and of each chain."""
        chains = tuple(
            ChainSpec(group, tuple(ConditionSpec(condition_name(condition), score) for condition, score in chain))
            for group, chain in subtask.conditions.items()
        )
        return cls(subtask.name, subtask.score, subtask.logical, subtask.K, chains)
