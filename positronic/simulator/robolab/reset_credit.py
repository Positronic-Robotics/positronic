"""No subtask credit for a RoboLab condition that holds at the reset of an episode, until it fails once.

RoboLab's chain machine (``robolab.core.task.conditionals_state_machine``) advances a chain of conditions to the last
one that holds, and credits every condition up to it. So a condition that the reset scene satisfies scores with no
action: ``object_dropped`` holds while the gripper touches no object, and some scenes start an object in its goal
(``orange_02`` on the plate of ``fruits_out_of_basket.usda``). ``ResetCredit`` gates the conditions of a task's
subtasks: a condition that holds at the first step of an episode counts only after it has failed once in that
episode. Its ``observe`` runs once per step, before the chain machine.

``SuccessCredit`` applies the same rule to the task's final success signal: a clone whose first surviving step
already satisfies the goal cannot score final success until the condition fails once.

This module must work in RoboLab's isolated interpreter without Positronic installed.
"""

from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

import numpy as np


class GatedCondition(partial):
    """A subtask condition behind its ``ResetCredit``.

    It holds the function and the keywords of the condition that it gates, because RoboLab names and logs a condition
    by them (``robolab.core.utils.function_loader.get_callable_info``).
    """

    credit: 'ResetCredit'

    def __call__(self, /, *args: Any, **kwargs: Any) -> bool:
        return self.credit.counts(self, kwargs['env'], kwargs['env_id'])

    def holds(self, env: Any, env_id: int) -> bool:
        result = super().__call__(env=env, env_id=env_id)
        # A task condition can answer for every clone at once; RoboLab's chain machine reads the clone it steps.
        return bool(result[env_id] if np.ndim(result) > 0 else result)


class ResetCredit:
    """Per scene clone, the subtask conditions that held at the first step of its episode and have not failed since.

    It puts a ``GatedCondition`` in place of each condition of ``subtasks``, which are RoboLab ``Subtask`` objects.
    """

    def __init__(self, num_envs: int, subtasks: Iterable[Any]):
        self._conditions: list[GatedCondition] = []
        for subtask in subtasks:
            for group, chain in subtask.conditions.items():
                subtask.conditions[group] = [(self._gate(condition), score) for condition, score in chain]
        self._started = [False] * num_envs
        self._held: list[set[GatedCondition]] = [set() for _ in range(num_envs)]

    def _gate(self, condition: Callable[..., Any]) -> GatedCondition:
        # A condition that an earlier ``ResetCredit`` gated is a partial of the original condition.
        if isinstance(condition, partial):
            gated = GatedCondition(condition.func, *condition.args, **condition.keywords)
        else:
            gated = GatedCondition(condition)
        gated.credit = self
        self._conditions.append(gated)
        return gated

    def reset(self, env_ids: Iterable[int] | None = None) -> None:
        """Start the episode of the clones ``env_ids``, or of every clone, again."""
        for env_id in range(len(self._started)) if env_ids is None else env_ids:
            self._started[int(env_id)] = False
            self._held[int(env_id)].clear()

    def observe(self, env: Any) -> None:
        """Read the conditions of every clone at this step, before the chain machine steps.

        At the first step of an episode it reads every condition of every subtask. After that it reads the conditions
        that still block, because the chain machine reads only the conditions of the subtask that runs.
        """
        for env_id, started in enumerate(self._started):
            candidates = self._held[env_id] if started else self._conditions
            self._held[env_id] = {gated for gated in candidates if gated.holds(env, env_id)}
            self._started[env_id] = True

    def counts(self, condition: GatedCondition, env: Any, env_id: int) -> bool:
        """Whether ``condition`` holds for clone ``env_id`` now and has failed since the first step of the episode."""
        if not self._started[env_id]:
            raise RuntimeError(f'clone {env_id} read a condition before ResetCredit.observe read its first step')
        return condition.holds(env, env_id) and condition not in self._held[env_id]


class SuccessCredit:
    """Per scene clone, whether the task's final success condition held at the first step of its episode.

    A clone whose first step already satisfies the goal stays blocked from final success until the condition fails
    once in that episode.
    """

    def __init__(self, num_envs: int):
        self._started = np.zeros(num_envs, dtype=bool)
        self._blocked = np.zeros(num_envs, dtype=bool)

    def reset(self, slots: Iterable[int] | None = None) -> None:
        """Start the success credit of ``slots``, or of every clone, again."""
        if slots is None:
            self._started[:] = False
            self._blocked[:] = False
            return
        for slot in slots:
            index = int(slot)
            self._started[index] = False
            self._blocked[index] = False

    def apply(self, fired: np.ndarray) -> np.ndarray:
        """Filter per-clone final success flags ``fired`` through the reset-credit guard."""
        fired_bool = np.asarray(fired, dtype=bool)
        first = ~self._started
        self._blocked[first] = fired_bool[first]
        self._started[first] = True
        self._blocked &= fired_bool
        return fired_bool & ~self._blocked


def step_success_gate(
    credit: SuccessCredit,
    tail: Any,
    fired: np.ndarray,
    timed_out: np.ndarray,
    faulted: np.ndarray,
    episode_steps: np.ndarray,
    *,
    reset_in_place_steps: int,
) -> np.ndarray:
    """Compose ``SuccessCredit`` and ``SuccessTail`` for one RoboLab termination step.

    ``SuccessCredit`` runs first so a pre-satisfied step-1 scene is blocked immediately instead of looping
    in-place resets. If a clone that started non-satisfied fires a physics-artifact termination within
    ``reset_in_place_steps``, ``SuccessTail`` lets RoboLab reset it in place and this helper clears its credit
    so the fresh attempt is guarded from its own first step.
    """
    gated = credit.apply(fired)
    ended = tail.step(gated, timed_out, faulted, episode_steps)
    in_place = gated & (np.asarray(episode_steps) <= reset_in_place_steps)
    if in_place.any():
        credit.reset(np.flatnonzero(in_place).tolist())
    return ended
