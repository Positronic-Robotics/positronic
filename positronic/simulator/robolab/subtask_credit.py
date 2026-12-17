"""The two rules on top of RoboLab's subtask credit: a chain earns its conditions in order, and a condition that holds
at the reset of an episode counts only after it fails once.

RoboLab's chain machine (``robolab.core.task.conditionals_state_machine``) advances a chain of conditions to the last
one that holds, and credits every condition up to it. So a chain earns a condition that did not happen: a banana
grabbed and let go above its bin satisfies ``object_dropped`` at the end of ``grabbed → outside_of → dropped``, and
the chain credits ``outside_of`` too. And a condition that the reset scene satisfies scores with no action:
``object_dropped`` holds while the gripper touches no object, and some scenes start an object in its goal
(``orange_02`` on the plate of ``fruits_out_of_basket.usda``).

``SubtaskCredit`` gates the conditions of a task's subtasks. A condition counts only when its chain has earned the
condition before it in this episode, so a chain earns at most one new condition per step. When RoboLab moves a chain
back, the chain can earn its conditions again up to the furthest one it has earned. RoboLab expands a list of
conditions into one chain per condition. Under ``logical='all'`` the order rule reads such a subtask as one chain in
list order; under ``'any'`` and ``'choose'`` each condition stays a chain of its own. A condition that holds at the
first step of an episode counts only after it has failed once in that episode. Its ``observe`` runs once per step,
before the chain machine. The success terms of a task are other conditions, which it does not gate.

This module must work in RoboLab's isolated interpreter without Positronic installed.
"""

from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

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
        env, env_id = kwargs['env'], kwargs['env_id']
        if not (self.credit.admits(self, env_id) and self.holds(env, env_id)):
            return False
        # Only the chain machine reads a gated condition, and a condition that counts moves its chain past it.
        self.credit.earn(self, env_id)
        return True

    def holds(self, env: Any, env_id: int) -> bool:
        result = super().__call__(env=env, env_id=env_id)
        # A task condition can answer for every clone at once; RoboLab's chain machine reads the clone it steps.
        return bool(result[env_id] if np.ndim(result) > 0 else result)


class SubtaskCredit:
    """Per scene clone, how far each chain of conditions has come in its episode, and the conditions that held at the
    first step of the episode and have not failed since.

    It puts a ``GatedCondition`` in place of each condition of ``subtasks``, which are RoboLab ``Subtask`` objects.
    """

    def __init__(self, num_envs: int, subtasks: Iterable[Any]):
        self._conditions: list[GatedCondition] = []
        chains = 0
        for subtask in subtasks:
            chains += self._gate_subtask(subtask, chains)
        self._started = [False] * num_envs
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
            self._held[env_id].clear()
            self._earned[env_id] = [0] * len(self._earned[env_id])
            self._earning[env_id] = [0] * len(self._earning[env_id])

    def observe(self, env: Any) -> None:
        """Take in what each chain earned at the last step, and read the conditions of every clone at this step,
        before the chain machine steps.

        At the first step of an episode it reads every condition of every subtask. After that it reads the conditions
        that still block, because the chain machine reads only the conditions of the subtask that runs.
        """
        for env_id, started in enumerate(self._started):
            self._earned[env_id] = list(self._earning[env_id])
            candidates = self._held[env_id] if started else self._conditions
            self._held[env_id] = {gated for gated in candidates if gated.holds(env, env_id)}
            self._started[env_id] = True

    def admits(self, condition: GatedCondition, env_id: int) -> bool:
        """Whether ``condition`` counts for clone ``env_id`` at this step when it holds: its chain has earned the
        condition before it, and it has failed since the first step of the episode or did not hold there."""
        if not self._started[env_id]:
            raise RuntimeError(f'clone {env_id} read a condition before SubtaskCredit.observe read its first step')
        in_reach = condition.index <= self._earned[env_id][condition.chain]
        return in_reach and condition not in self._held[env_id]

    def earn(self, condition: GatedCondition, env_id: int) -> None:
        """Record that the chain of ``condition`` earns it at this step. The next condition counts from the next
        step."""
        earning = self._earning[env_id]
        earning[condition.chain] = max(earning[condition.chain], condition.index + 1)
