"""RoboLab's subtask credit, with the conditions of a task gated by ``SubtaskCredit``.

The chains copy the subtasks of three RoboLab v0.3.3 benchmark tasks as RoboLab expands them
(``Subtask.__post_init__``), with the conditions that hold in the reset scene of each.
"""

import json
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any

import numpy as np
import pytest
from pydantic import TypeAdapter

from positronic.simulator.robolab import subtask_credit


@dataclass
class _World:
    """The scene state that the fake conditions read: the conditions that hold now, by name and object."""

    holds: set[tuple[str, str]] = field(default_factory=set)


def object_grabbed(env: _World, env_id: int, object: str) -> bool:
    return ('object_grabbed', object) in env.holds


def object_outside_of(env: _World, env_id: int, object: str) -> bool:
    return ('object_outside_of', object) in env.holds


def object_dropped(env: _World, env_id: int, object: str) -> bool:
    return ('object_dropped', object) in env.holds


def object_on_top(env: _World, env_id: int, object: str) -> bool:
    return ('object_on_top', object) in env.holds


def object_right_of(env: _World, env_id: int, object: str) -> bool:
    return ('object_right_of', object) in env.holds


@dataclass
class _Subtask:
    """The fields of RoboLab's ``Subtask`` that ``SubtaskCredit``, ``SubtaskSpec`` and the chain machine read."""

    conditions: dict[str, list[tuple[Any, float]]]
    logical: str = 'all'
    name: str = 'unnamed_subtask'
    score: float = 1.0
    K: int | None = None


def _bananas_out_of_bin() -> _Subtask:
    third = 1 / 3
    return _Subtask({
        banana: [
            (partial(object_grabbed, object=banana), third),
            (partial(object_outside_of, object=banana), third),
            (partial(object_dropped, object=banana), third),
        ]
        for banana in ('banana_02', 'banana_04')
    })


def _fruits_oranges_on_plate() -> _Subtask:
    return _Subtask({
        orange: [(partial(object_grabbed, object=orange), 0.0), (partial(object_on_top, object=orange), 1.0)]
        for orange in ('orange_01', 'orange_02')
    })


def _rubiks_cube_right_of_bowl(logical: str = 'all') -> _Subtask:
    # A list of conditions expands to one chain per condition, and each chain's scores add up to 1.
    return _Subtask(
        {
            f'group{i}': [(partial(condition, object='rubiks_cube'), 1.0)]
            for i, condition in enumerate((object_grabbed, object_right_of, object_dropped), start=1)
        },
        logical,
    )


class _Chains:
    """RoboLab's chain machine for one clone of a ``logical='all'`` subtask (``ConditionalsStateMachine``, v0.3.3).

    A step moves each chain to the last condition from its position on that holds, and credits every condition up to
    it. When none holds, it moves the chain back over the conditions before its position that fail. The chain has
    earned the conditions before its position.
    """

    def __init__(self, subtask: _Subtask):
        self.subtask = subtask
        self.position = dict.fromkeys(subtask.conditions, 0)

    def step(self, world: _World) -> None:
        for group, chain in self.subtask.conditions.items():
            start = self.position[group]
            held = [i for i in range(start, len(chain)) if chain[i][0](env=world, env_id=0)]
            if held or start == len(chain):
                self.position[group] = held[-1] + 1 if held else start
                continue
            while self.position[group] > 0 and not chain[self.position[group] - 1][0](env=world, env_id=0):
                self.position[group] -= 1

    @property
    def score(self) -> float:
        chains = self.subtask.conditions
        return sum(sum(s for _c, s in chains[g][: self.position[g]]) for g in chains) / len(chains)


# The conditions that each reset scene satisfies: the gripper touches no object, and orange_02 starts on the plate.
_AT_RESET = {
    'BananasOutOfBinTask': (_bananas_out_of_bin, {('object_dropped', 'banana_02'), ('object_dropped', 'banana_04')}),
    'FruitsOrangesOnPlateTask': (_fruits_oranges_on_plate, {('object_on_top', 'orange_02')}),
    'RubiksCubeRightOfBowlTask': (_rubiks_cube_right_of_bowl, {('object_dropped', 'rubiks_cube')}),
}


def _first_step_score(subtask: _Subtask, world: _World) -> float:
    """The score of a ``logical='all'`` subtask after the first step of RoboLab's chain machine."""
    chains = _Chains(subtask)
    chains.step(world)
    return chains.score


@pytest.mark.parametrize(
    ('task', 'ungated'),
    [('BananasOutOfBinTask', 1.0), ('FruitsOrangesOnPlateTask', 0.5), ('RubiksCubeRightOfBowlTask', 1 / 3)],
)
def test_a_reset_with_no_action_scores_no_subtask_credit(task: str, ungated: float) -> None:
    make, at_reset = _AT_RESET[task]
    world = _World(set(at_reset))
    assert _first_step_score(make(), world) == pytest.approx(ungated)

    subtask = make()
    subtask_credit.SubtaskCredit(1, [subtask]).observe(world)

    assert _first_step_score(subtask, world) == 0.0


def test_a_condition_that_held_at_reset_counts_after_it_fails_once():
    subtask = _rubiks_cube_right_of_bowl('any')
    credit = subtask_credit.SubtaskCredit(1, [subtask])
    dropped = subtask.conditions['group3'][0][0]
    world = _World()
    steps = [{('object_dropped', 'rubiks_cube')}, set(), {('object_dropped', 'rubiks_cube')}]  # touch it, let it go

    seen = []
    for holds in steps:
        world.holds = holds
        credit.observe(world)
        seen.append(dropped(env=world, env_id=0))

    assert seen == [False, False, True]


def test_a_condition_that_fails_at_reset_counts_as_soon_as_it_holds():
    subtask = _rubiks_cube_right_of_bowl('any')
    credit = subtask_credit.SubtaskCredit(1, [subtask])
    right_of = subtask.conditions['group2'][0][0]
    world = _World()

    seen = []
    for holds in (set(), {('object_right_of', 'rubiks_cube')}):
        world.holds = holds
        credit.observe(world)
        seen.append(right_of(env=world, env_id=0))

    assert seen == [False, True]


def test_the_first_step_of_an_episode_reads_every_condition_of_every_subtask():
    first, second = _fruits_oranges_on_plate(), _rubiks_cube_right_of_bowl('any')
    credit = subtask_credit.SubtaskCredit(1, [first, second])
    world = _World({('object_dropped', 'rubiks_cube')})

    for _step in range(2):
        credit.observe(world)
        first.conditions['orange_01'][0][0](env=world, env_id=0)  # the chain machine steps the first subtask alone

    assert not second.conditions['group3'][0][0](env=world, env_id=0)


def test_a_later_subtask_condition_that_fails_while_an_earlier_subtask_runs_counts_when_it_holds_again():
    first, second = _fruits_oranges_on_plate(), _rubiks_cube_right_of_bowl('any')
    credit = subtask_credit.SubtaskCredit(1, [first, second])
    grabbed = first.conditions['orange_01'][0][0]
    dropped = second.conditions['group3'][0][0]
    world = _World({('object_dropped', 'rubiks_cube')})

    credit.observe(world)
    grabbed(env=world, env_id=0)
    world.holds.clear()  # the policy touches the cube while the chain machine steps the first subtask
    credit.observe(world)
    grabbed(env=world, env_id=0)
    world.holds.add(('object_dropped', 'rubiks_cube'))  # and lets it go
    credit.observe(world)

    assert dropped(env=world, env_id=0)


def _scores(subtask: _Subtask, steps: list[set[tuple[str, str]]]) -> list[float]:
    """The score of ``subtask`` after each step of an episode, with its conditions gated; ``steps`` hold the world."""
    credit = subtask_credit.SubtaskCredit(1, [subtask])
    chains, world, scores = _Chains(subtask), _World(), []
    for holds in steps:
        world.holds = holds
        credit.observe(world)
        chains.step(world)
        scores.append(chains.score)
    return scores


def test_a_banana_dropped_back_in_the_bin_earns_no_credit_past_grabbed():
    others = {('object_dropped', 'banana_04')}
    steps = [
        {('object_dropped', 'banana_02')} | others,  # reset
        {('object_grabbed', 'banana_02')} | others,
        {('object_dropped', 'banana_02')} | others,  # let go above the bin
    ]

    assert _scores(_bananas_out_of_bin(), steps) == pytest.approx([0.0, 1 / 6, 0.0])


def test_a_chain_earns_one_condition_per_step_in_order():
    others = {('object_dropped', 'banana_04')}
    out = {('object_outside_of', 'banana_02'), ('object_dropped', 'banana_02')} | others
    steps = [{('object_dropped', 'banana_02')} | others, {('object_grabbed', 'banana_02')} | others, out, out]

    assert _scores(_bananas_out_of_bin(), steps) == pytest.approx([0.0, 1 / 6, 1 / 3, 1 / 2])


def test_an_object_pushed_to_its_goal_without_a_grab_earns_no_credit():
    steps = [set(), {('object_on_top', 'orange_01')}, {('object_on_top', 'orange_01')}]

    assert _scores(_fruits_oranges_on_plate(), steps) == [0.0, 0.0, 0.0]


def test_an_object_let_go_above_its_goal_earns_the_goal_when_it_lands():
    # RoboLab moves the chain back to the grab while the orange falls.
    steps = [set(), {('object_grabbed', 'orange_01')}, set(), {('object_on_top', 'orange_01')}]

    assert _scores(_fruits_oranges_on_plate(), steps) == [0.0, 0.0, 0.0, 0.5]


def test_a_condition_list_earns_its_conditions_in_order():
    dropped, grabbed = {('object_dropped', 'rubiks_cube')}, {('object_grabbed', 'rubiks_cube')}
    steps = [dropped, grabbed, dropped]  # touch the cube and let it go where it is

    assert _scores(_rubiks_cube_right_of_bowl(), steps) == pytest.approx([0.0, 1 / 3, 1 / 3])


def test_a_condition_list_earns_nothing_for_a_push_with_no_grab():
    dropped, right_of = ('object_dropped', 'rubiks_cube'), ('object_right_of', 'rubiks_cube')
    steps = [{dropped}, {dropped, right_of}, {dropped, right_of}]

    assert _scores(_rubiks_cube_right_of_bowl(), steps) == [0.0, 0.0, 0.0]


def test_a_condition_list_done_in_order_earns_all_of_it():
    grabbed, right_of = ('object_grabbed', 'rubiks_cube'), ('object_right_of', 'rubiks_cube')
    dropped = ('object_dropped', 'rubiks_cube')
    steps = [{dropped}, {grabbed}, {grabbed, right_of}, {right_of, dropped}]

    assert _scores(_rubiks_cube_right_of_bowl(), steps) == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])


def test_each_chain_of_an_any_condition_list_earns_its_condition_alone():
    bagels = ('bagel_02', 'bagel_01')
    subtask = _Subtask(
        {f'group{i}': [(partial(object_grabbed, object=b), 1.0)] for i, b in enumerate(bagels, start=1)}, 'any'
    )
    credit = subtask_credit.SubtaskCredit(1, [subtask])
    world = _World()
    credit.observe(world)
    world.holds.add(('object_grabbed', 'bagel_01'))
    credit.observe(world)

    assert subtask.conditions['group2'][0][0](env=world, env_id=0)


def test_a_reset_starts_the_progress_of_each_chain_again():
    subtask = _bananas_out_of_bin()
    credit = subtask_credit.SubtaskCredit(1, [subtask])
    world = _World({('object_grabbed', 'banana_02')})
    credit.observe(world)
    _Chains(subtask).step(world)

    credit.reset()
    chains = _Chains(subtask)
    for holds in (set(), {('object_outside_of', 'banana_02')}):
        world.holds = holds
        credit.observe(world)
        chains.step(world)

    assert chains.score == 0.0


def test_a_reset_starts_the_credit_of_its_clones_again():
    subtask = _rubiks_cube_right_of_bowl('any')
    credit = subtask_credit.SubtaskCredit(2, [subtask])
    dropped = subtask.conditions['group3'][0][0]
    world = _World()
    credit.observe(world)
    world.holds.add(('object_dropped', 'rubiks_cube'))

    credit.reset([1])
    credit.observe(world)

    assert [dropped(env=world, env_id=env_id) for env_id in (0, 1)] == [True, False]


def test_a_clone_that_reads_a_condition_before_its_first_step_is_observed_raises():
    subtask = _rubiks_cube_right_of_bowl()
    subtask_credit.SubtaskCredit(1, [subtask])

    with pytest.raises(RuntimeError, match='before SubtaskCredit.observe'):
        subtask.conditions['group3'][0][0](env=_World(), env_id=0)


def test_a_gated_condition_keeps_the_function_and_keywords_that_robolab_names_it_by():
    subtask = _bananas_out_of_bin()
    subtask_credit.SubtaskCredit(1, [subtask])
    credit = subtask_credit.SubtaskCredit(1, [subtask])  # a rebuild of the same task gates its conditions again
    world = _World({('object_dropped', 'banana_04')})
    credit.observe(world)

    gated = subtask.conditions['banana_04'][1][0]

    assert isinstance(gated, partial)
    assert (gated.func, gated.keywords) == (object_outside_of, {'object': 'banana_04'})
    assert _first_step_score(subtask, world) == 0.0


def test_a_condition_that_answers_for_every_clone_counts_for_the_clone_asked():
    answers = [np.array([True, False])]

    def object_dropped(env: _World, env_id: int) -> np.ndarray:
        return answers[-1]

    subtask = _Subtask({'cube': [(object_dropped, 1.0)]})
    credit = subtask_credit.SubtaskCredit(2, [subtask])
    gated = subtask.conditions['cube'][0][0]
    world = _World()

    credit.observe(world)
    first = [gated(env=world, env_id=env_id) for env_id in (0, 1)]
    answers.append(np.array([True, True]))
    credit.observe(world)
    second = [gated(env=world, env_id=env_id) for env_id in (0, 1)]

    assert (first, second) == ([False, False], [False, True])


def test_a_condition_records_whether_it_holds_now_while_its_chain_keeps_it_done():
    subtask = _fruits_oranges_on_plate()
    credit = subtask_credit.SubtaskCredit(1, [subtask])
    chains, world = _Chains(subtask), _World()
    grabbed, on_top = (condition for condition, _score in subtask.conditions['orange_01'])
    for holds in (set(), {('object_grabbed', 'orange_01')}, {('object_on_top', 'orange_01')}):
        world.holds = holds
        credit.observe(world)
        chains.step(world)

    assert chains.position['orange_01'] == 2  # RoboLab counts both conditions done
    assert [condition in credit.holding(0) for condition in (grabbed, on_top)] == [False, True]


def test_observe_reads_every_condition_of_every_subtask_at_each_step():
    first, second = _fruits_oranges_on_plate(), _rubiks_cube_right_of_bowl('any')
    credit = subtask_credit.SubtaskCredit(1, [first, second])
    world = _World()
    right_of = second.conditions['group2'][0][0]

    credit.observe(world)
    world.holds = {('object_right_of', 'rubiks_cube')}  # while the chain machine steps the first subtask alone
    credit.observe(world)

    assert credit.holding(0) == {right_of}


def test_the_chain_machine_reads_the_value_that_observe_read_and_runs_no_condition_again():
    calls = []

    def object_grabbed(env: _World, env_id: int) -> bool:
        calls.append(env_id)
        return bool(env.holds)

    subtask = _Subtask({'cube': [(object_grabbed, 1.0)]})
    credit = subtask_credit.SubtaskCredit(2, [subtask])
    gated = subtask.conditions['cube'][0][0]
    world = _World()
    credit.observe(world)
    world.holds = {('object_grabbed', 'cube')}
    credit.observe(world)

    assert [gated(env=world, env_id=env_id) for env_id in (0, 1)] == [True, True]
    assert calls == [0, 1, 0, 1]


def test_a_clone_holds_no_condition_until_observe_reads_the_first_step_of_its_episode():
    subtask = _rubiks_cube_right_of_bowl()
    credit = subtask_credit.SubtaskCredit(2, [subtask])
    world = _World({('object_dropped', 'rubiks_cube')})
    before = [credit.observed(0), credit.holding(0)]
    credit.observe(world)

    credit.reset([1])

    assert before == [False, frozenset()]
    assert [credit.observed(env_id) for env_id in (0, 1)] == [True, False]
    assert [len(credit.holding(env_id)) for env_id in (0, 1)] == [1, 0]


def test_a_spec_describes_an_all_list_and_an_any_list_of_conditions_in_order():
    names = ('object_grabbed', 'object_right_of', 'object_dropped')
    chains = tuple(
        subtask_credit.ChainSpec(f'group{i}', (subtask_credit.ConditionSpec(name, 1.0),))
        for i, name in enumerate(names, start=1)
    )

    specs = [subtask_credit.SubtaskSpec.of(_rubiks_cube_right_of_bowl(logical)) for logical in ('all', 'any')]

    assert specs == [
        subtask_credit.SubtaskSpec('unnamed_subtask', 1.0, logical, None, chains) for logical in ('all', 'any')
    ]


def test_a_spec_names_the_conditions_of_a_gated_subtask_as_robolab_does():
    subtask = _bananas_out_of_bin()
    ungated = subtask_credit.SubtaskSpec.of(subtask)
    subtask_credit.SubtaskCredit(1, [subtask])

    assert subtask_credit.SubtaskSpec.of(subtask) == ungated
    assert [c.name for c in ungated.chains[0].conditions] == ['object_grabbed', 'object_outside_of', 'object_dropped']


def test_a_spec_round_trips_through_the_json_of_the_episode_statics():
    choose = _Subtask(
        {b: [(partial(object_grabbed, object=b), 1.0)] for b in ('bagel_01', 'bagel_02')}, 'choose', 'pick', 0.5, 1
    )
    specs = [subtask_credit.SubtaskSpec.of(subtask) for subtask in (_fruits_oranges_on_plate(), choose)]

    loaded = TypeAdapter(list[subtask_credit.SubtaskSpec]).validate_json(json.dumps([asdict(s) for s in specs]))

    assert loaded == specs
