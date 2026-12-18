"""RoboLab's final success at the reset of an episode, gated by ``SuccessCredit``."""

import numpy as np

from positronic.simulator.robolab import reset_credit, success_tail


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
        bool(success_tail.step_success_gate(credit, tail, np.array([True]), zeros, zeros, np.array([step]))[0])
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
        bool(success_tail.step_success_gate(credit, tail, np.array([holds]), zeros, zeros, np.array([step]))[0])
        for step, holds in enumerate(trajectory, start=1)
    ]

    # First real success fires on step 6 (index 5); 1 s tail ends 15 steps later at index 20.
    assert [i for i, done in enumerate(ended) if done][0] == 5 + 15


def test_step_success_gate_preserves_step2_artifact_reset_and_guards_fresh_attempt() -> None:
    credit = reset_credit.SuccessCredit(2)
    tail = success_tail.SuccessTail(2, 1 / 15)
    zeros = np.array([False, False])

    def _step(fired: list[bool], steps: list[int]) -> list[bool]:
        return success_tail.step_success_gate(credit, tail, np.array(fired), zeros, zeros, np.array(steps)).tolist()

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
