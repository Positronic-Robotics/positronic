"""RoboLab's subtask credit at the reset of an episode, with the conditions of a task gated by ``ResetCredit``.

The chains copy the subtasks of three RoboLab v0.3.3 benchmark tasks as RoboLab expands them
(``Subtask.__post_init__``), with the conditions that hold in the reset scene of each.
"""

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
import pytest

from positronic.simulator.robolab import reset_credit, success_tail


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
    """The fields of RoboLab's ``Subtask`` that ``ResetCredit`` and the chain machine read."""

    conditions: dict[str, list[tuple[Any, float]]]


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


def _rubiks_cube_right_of_bowl() -> _Subtask:
    # A list of conditions expands to one chain per condition, and each chain's scores add up to 1.
    return _Subtask({
        f'group{i}': [(partial(condition, object='rubiks_cube'), 1.0)]
        for i, condition in enumerate((object_grabbed, object_right_of, object_dropped), start=1)
    })


# The conditions that each reset scene satisfies: the gripper touches no object, and orange_02 starts on the plate.
_AT_RESET = {
    'BananasOutOfBinTask': (_bananas_out_of_bin, {('object_dropped', 'banana_02'), ('object_dropped', 'banana_04')}),
    'FruitsOrangesOnPlateTask': (_fruits_oranges_on_plate, {('object_on_top', 'orange_02')}),
    'RubiksCubeRightOfBowlTask': (_rubiks_cube_right_of_bowl, {('object_dropped', 'rubiks_cube')}),
}


def _first_step_score(subtask: _Subtask, world: _World) -> float:
    """The score of a ``logical='all'`` subtask after the first step of RoboLab's chain machine.

    RoboLab advances each chain to the last condition that holds and credits every condition up to it
    (``ConditionalsStateMachine._find_target_condition_iteratively``, v0.3.3), and averages the chains.
    """
    scores = []
    for chain in subtask.conditions.values():
        held = [i for i, (condition, _score) in enumerate(chain) if condition(env=world, env_id=0)]
        reached = held[-1] + 1 if held else 0
        scores.append(sum(score for _condition, score in chain[:reached]))
    return sum(scores) / len(scores)


@pytest.mark.parametrize(
    ('task', 'ungated'),
    [('BananasOutOfBinTask', 1.0), ('FruitsOrangesOnPlateTask', 0.5), ('RubiksCubeRightOfBowlTask', 1 / 3)],
)
def test_a_reset_with_no_action_scores_no_subtask_credit(task, ungated):
    make, at_reset = _AT_RESET[task]
    world = _World(set(at_reset))
    assert _first_step_score(make(), world) == pytest.approx(ungated)

    subtask = make()
    reset_credit.ResetCredit(1, [subtask]).observe(world)

    assert _first_step_score(subtask, world) == 0.0


def test_a_condition_that_held_at_reset_counts_after_it_fails_once():
    subtask = _bananas_out_of_bin()
    credit = reset_credit.ResetCredit(1, [subtask])
    dropped = subtask.conditions['banana_02'][2][0]
    world = _World({('object_dropped', 'banana_02')})
    steps = [{('object_dropped', 'banana_02')}, set(), {('object_dropped', 'banana_02')}]  # touch it, let it go

    seen = []
    for holds in steps:
        world.holds = holds
        credit.observe(world)
        seen.append(dropped(env=world, env_id=0))

    assert seen == [False, False, True]


def test_a_condition_that_fails_at_reset_counts_as_soon_as_it_holds():
    subtask = _fruits_oranges_on_plate()
    credit = reset_credit.ResetCredit(1, [subtask])
    on_plate = subtask.conditions['orange_01'][1][0]
    world = _World()

    seen = []
    for holds in (set(), {('object_on_top', 'orange_01')}):
        world.holds = holds
        credit.observe(world)
        seen.append(on_plate(env=world, env_id=0))

    assert seen == [False, True]


def test_the_first_step_of_an_episode_reads_every_condition_of_every_subtask():
    first, second = _rubiks_cube_right_of_bowl(), _fruits_oranges_on_plate()
    credit = reset_credit.ResetCredit(1, [first, second])
    world = _World({('object_dropped', 'rubiks_cube'), ('object_on_top', 'orange_02')})

    for _step in range(2):
        credit.observe(world)
        first.conditions['group1'][0][0](env=world, env_id=0)  # the chain machine steps the first subtask alone

    assert not second.conditions['orange_02'][1][0](env=world, env_id=0)


def test_a_later_subtask_condition_that_fails_while_an_earlier_subtask_runs_counts_when_it_holds_again():
    first, second = _rubiks_cube_right_of_bowl(), _fruits_oranges_on_plate()
    credit = reset_credit.ResetCredit(1, [first, second])
    grabbed = first.conditions['group1'][0][0]
    on_plate = second.conditions['orange_02'][1][0]
    world = _World({('object_on_top', 'orange_02')})

    credit.observe(world)
    grabbed(env=world, env_id=0)
    world.holds.clear()  # the policy lifts orange_02 while the chain machine steps the first subtask
    credit.observe(world)
    grabbed(env=world, env_id=0)
    world.holds.add(('object_on_top', 'orange_02'))  # and puts it back on the plate
    credit.observe(world)

    assert on_plate(env=world, env_id=0)


def test_a_reset_starts_the_credit_of_its_clones_again():
    subtask = _rubiks_cube_right_of_bowl()
    credit = reset_credit.ResetCredit(2, [subtask])
    dropped = subtask.conditions['group3'][0][0]
    world = _World()
    credit.observe(world)
    world.holds.add(('object_dropped', 'rubiks_cube'))

    credit.reset([1])
    credit.observe(world)

    assert [dropped(env=world, env_id=env_id) for env_id in (0, 1)] == [True, False]


def test_a_clone_that_reads_a_condition_before_its_first_step_is_observed_raises():
    subtask = _rubiks_cube_right_of_bowl()
    reset_credit.ResetCredit(1, [subtask])

    with pytest.raises(RuntimeError, match='before ResetCredit.observe'):
        subtask.conditions['group3'][0][0](env=_World(), env_id=0)


def test_a_gated_condition_keeps_the_function_and_keywords_that_robolab_names_it_by():
    subtask = _bananas_out_of_bin()
    reset_credit.ResetCredit(1, [subtask])
    credit = reset_credit.ResetCredit(1, [subtask])  # a rebuild of the same task gates its conditions again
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
    credit = reset_credit.ResetCredit(2, [subtask])
    gated = subtask.conditions['cube'][0][0]
    world = _World()

    credit.observe(world)
    first = [gated(env=world, env_id=env_id) for env_id in (0, 1)]
    answers.append(np.array([True, True]))
    credit.observe(world)
    second = [gated(env=world, env_id=env_id) for env_id in (0, 1)]

    assert (first, second) == ([False, False], [False, True])


def test_final_success_holding_at_first_step_is_withheld_until_it_fails_once() -> None:
    credit = reset_credit.SuccessCredit(1)

    seen = [bool(credit.apply(np.array([holds]))[0]) for holds in (True, True, False, True)]

    assert seen == [False, False, False, True]


def test_final_success_failing_at_first_step_counts_as_soon_as_it_holds() -> None:
    credit = reset_credit.SuccessCredit(1)

    seen = [bool(credit.apply(np.array([holds]))[0]) for holds in (False, True)]

    assert seen == [False, True]


def test_resetting_one_slot_restarts_only_that_slots_success_credit() -> None:
    credit = reset_credit.SuccessCredit(2)
    credit.apply(np.array([False, False]))

    credit.reset([1])
    out = credit.apply(np.array([True, True]))

    assert out.tolist() == [True, False]


def test_step_success_gate_blocks_presatisfied_step1_start_without_in_place_reset_loop() -> None:
    credit = reset_credit.SuccessCredit(1)
    tail = success_tail.SuccessTail(1, 1 / 15)
    zeros = np.array([False])

    # Pre-satisfied from step 1 through step 20: never triggers an in-place reset and never succeeds.
    ended = [
        bool(
            reset_credit.step_success_gate(
                credit,
                tail,
                np.array([True]),
                zeros,
                zeros,
                np.array([step]),
                reset_in_place_steps=success_tail.RESET_IN_PLACE_STEPS,
            )[0]
        )
        for step in range(1, 21)
    ]

    assert ended == [False] * 20
    assert not tail.succeeded()[0]


def test_step_success_gate_unblocks_presatisfied_start_after_it_fails_once_and_runs_tail() -> None:
    credit = reset_credit.SuccessCredit(1)
    tail = success_tail.SuccessTail(1, 1 / 15)  # 15 tail steps at 15 Hz
    zeros = np.array([False])
    trajectory = [True, True, True, False, False] + [True] * 20

    ended = [
        bool(
            reset_credit.step_success_gate(
                credit,
                tail,
                np.array([holds]),
                zeros,
                zeros,
                np.array([step]),
                reset_in_place_steps=success_tail.RESET_IN_PLACE_STEPS,
            )[0]
        )
        for step, holds in enumerate(trajectory, start=1)
    ]

    # First real success fires on step 6 (index 5); 1 s tail ends 15 steps later at index 20.
    assert [i for i, done in enumerate(ended) if done][0] == 5 + 15


def test_step_success_gate_preserves_step2_artifact_reset_and_guards_fresh_attempt() -> None:
    credit = reset_credit.SuccessCredit(2)
    tail = success_tail.SuccessTail(2, 1 / 15)
    zeros = np.array([False, False])

    def _step(fired: list[bool], steps: list[int]) -> list[bool]:
        return reset_credit.step_success_gate(
            credit,
            tail,
            np.array(fired),
            zeros,
            zeros,
            np.array(steps),
            reset_in_place_steps=success_tail.RESET_IN_PLACE_STEPS,
        ).tolist()

    # Step 1: neither clone holds.
    assert _step([False, False], [1, 1]) == [False, False]
    # Step 2: clone 0 spikes (physics artifact -> passes through for in-place reset & clears credit).
    assert _step([True, False], [2, 2]) == [True, False]
    assert not tail.succeeded()[0]
    # Clone 0 reset in place (episode_steps back to 1) into a pre-satisfied scene: blocked!
    # Clone 1 continues to step 3 and genuinely succeeds (starts its tail).
    assert _step([True, True], [1, 3]) == [False, False]
    assert not tail.succeeded()[0]
    assert tail.succeeded()[1]
    # Clone 0 staying satisfied on steps 2..5 still never succeeds.
    for step in range(2, 6):
        assert _step([True, True], [step, step + 2]) == [False, False]
    assert not tail.succeeded()[0]
