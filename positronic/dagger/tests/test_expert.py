from enum import Enum

import numpy as np

from positronic import geom
from positronic.dagger.expert import PATH_TUNING, CommandedPose, CommandTuning, Console, PathTuning


class _Phase(Enum):
    FAR = 'far'
    NEAR = 'near'
    HELD = 'held'


RANK = {_Phase.FAR: 0, _Phase.NEAR: 1, _Phase.HELD: 2}


def _drives(console: Console, steps: list[tuple[_Phase, float, int]]) -> list[bool]:
    """Whether the expert drives after each step: the phase of the arm, its distance from the sub-goal, and the time."""
    drives = []
    for phase, distance, now_ns in steps:
        console.update(phase, distance, now_ns)
        drives.append(console.drives)
    return drives


def test_an_expert_that_takes_over_from_a_driver_that_did_not_move_the_arm_drives_to_the_end_and_never_hands_back():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PathTuning(stall_sec=1.0))
    steps = [(_Phase.FAR, 1.0, 0), (_Phase.FAR, 1.0, 1_100_000_000), (_Phase.NEAR, 0.5, 1_200_000_000)]
    steps.append((_Phase.HELD, 0.1, 1_300_000_000))
    assert _drives(console, steps) == [False, True, True, True]


def test_an_expert_hands_back_once_for_each_takeover():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PATH_TUNING)
    steps = [(_Phase.NEAR, 0.2, 10), (_Phase.NEAR, 0.1, 20), (_Phase.FAR, 0.1, 30), (_Phase.NEAR, 0.1, 40)]
    steps.append((_Phase.HELD, 0.1, 50))
    assert _drives(console, steps) == [False, False, True, False, False]


def test_an_expert_takes_over_when_the_driver_gets_past_the_leave_distance_and_hands_back_at_a_higher_phase():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PathTuning(leave_m=0.2))
    on_path = [(_Phase.FAR, distance, 10 + i) for i, distance in enumerate((1.0, 0.9, 1.05))]
    left = [(_Phase.FAR, 1.15, 20), (_Phase.FAR, 0.5, 30), (_Phase.NEAR, 0.5, 40)]
    assert _drives(console, on_path + left) == [False] * 3 + [True, True, False]


def test_an_expert_takes_over_when_the_driver_gets_less_than_the_progress_distance_nearer_for_the_stall_time():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PathTuning(progress_m=0.1, stall_sec=1.0))
    steps = [(1.0, 0), (0.95, 500_000_000), (0.91, 1_000_000_000), (0.91, 1_100_000_000)]
    assert _drives(console, [(_Phase.FAR, d, t) for d, t in steps]) == [False] * 3 + [True]


def test_an_expert_takes_over_when_the_driver_goes_back_to_an_earlier_phase():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PATH_TUNING)
    steps = [(_Phase.NEAR, 0.1, 10), (_Phase.NEAR, 0.1, 20), (_Phase.FAR, 0.1, 30)]
    assert _drives(console, steps) == [False, False, True]


def test_an_expert_that_takes_over_before_the_hand_back_phase_drives_past_its_next_phase_and_hands_back_there():
    console = Console(RANK, hand_back_from=_Phase.HELD, path=PATH_TUNING)
    steps = [(_Phase.NEAR, 0.2, 10), (_Phase.NEAR, 0.1, 20), (_Phase.FAR, 0.1, 30), (_Phase.NEAR, 0.1, 40)]
    steps.append((_Phase.HELD, 0.1, 50))
    assert _drives(console, steps) == [False, False, True, True, False]


def test_a_commanded_pose_moves_at_the_speed_of_its_tuning_and_goes_back_to_a_grip_point_past_its_track_distance():
    command = CommandedPose(geom.Transform3D(), 0, CommandTuning(speed=0.2, turn_speed=1.0, track_m=0.1, track_rad=0.5))

    moved = command.advance(geom.Transform3D(np.array([1.0, 0.0, 0.0])), 500_000_000)
    np.testing.assert_allclose(moved.translation, [0.1, 0.0, 0.0])
    command.follow(geom.Transform3D(np.array([0.05, 0.0, 0.0])))
    np.testing.assert_allclose(command.pose.translation, [0.1, 0.0, 0.0])
    command.follow(geom.Transform3D(np.array([0.1, 0.0, -0.11])))
    np.testing.assert_allclose(command.pose.translation, [0.1, 0.0, -0.11])
