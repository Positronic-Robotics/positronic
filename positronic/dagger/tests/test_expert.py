from enum import Enum

import numpy as np

from positronic import geom
from positronic.dagger.expert import PATH_TUNING, CommandedPose, CommandTuning, Console, PathTuning
from positronic.dagger.keys import PRESS_HAND_BACK, PRESS_TAKE_OVER
from positronic.dagger.takeover import ControlObservation, Driver


class _Phase(Enum):
    FAR = 'far'
    NEAR = 'near'
    HELD = 'held'


RANK = {_Phase.FAR: 0, _Phase.NEAR: 1, _Phase.HELD: 2}
POLICY_DRIVES = ControlObservation(source=Driver.POLICY)
EXPERT = ControlObservation(source=Driver.TELEOPERATOR)
COMMANDS = {'motor': 1.0}


def _presses(element: dict) -> tuple[int | None, int | None]:
    return element[PRESS_TAKE_OVER], element[PRESS_HAND_BACK]


def test_an_expert_that_drives_from_its_first_element_never_presses_take_over_or_hand_back():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PATH_TUNING)
    elements = [console.element(EXPERT, phase, 0.0, COMMANDS, 10 + i) for i, phase in enumerate(_Phase)]
    assert [_presses(element) for element in elements] == [(None, None)] * 3
    assert [element['motor'] for element in elements] == [1.0] * 3


def test_an_expert_hands_back_once_for_each_takeover():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PATH_TUNING)
    console.element(POLICY_DRIVES, _Phase.NEAR, 0.1, COMMANDS, 10)
    console.element(POLICY_DRIVES, _Phase.NEAR, 0.1, COMMANDS, 20)
    taken = console.element(POLICY_DRIVES, _Phase.FAR, 0.1, COMMANDS, 30)
    handed_back = console.element(EXPERT, _Phase.NEAR, 0.1, COMMANDS, 40)
    still_drives = console.element(EXPERT, _Phase.HELD, 0.1, COMMANDS, 50)
    assert [_presses(element) for element in (taken, handed_back, still_drives)] == [(30, None), (30, 40), (30, 40)]


def test_an_expert_takes_over_when_the_driver_gets_past_the_leave_distance_and_hands_back_at_a_higher_phase():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PathTuning(leave_m=0.2))
    on_path = [
        console.element(POLICY_DRIVES, _Phase.FAR, distance, COMMANDS, 10 + i)
        for i, distance in enumerate((1.0, 0.9, 1.05))
    ]
    left = console.element(POLICY_DRIVES, _Phase.FAR, 1.15, COMMANDS, 20)
    same_phase = console.element(EXPERT, _Phase.FAR, 0.5, COMMANDS, 30)
    next_phase = console.element(EXPERT, _Phase.NEAR, 0.5, COMMANDS, 40)
    assert [_presses(element) for element in on_path] == [(None, None)] * 3
    assert [_presses(element) for element in (left, same_phase, next_phase)] == [(20, None), (20, None), (20, 40)]


def test_an_expert_takes_over_when_the_driver_gets_less_than_the_progress_distance_nearer_for_the_stall_time():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PathTuning(progress_m=0.1, stall_sec=1.0))
    steps = [(1.0, 0), (0.95, 500_000_000), (0.9, 1_000_000_000), (0.86, 1_400_000_000), (0.86, 1_600_000_000)]
    presses = [_presses(console.element(POLICY_DRIVES, _Phase.FAR, d, COMMANDS, t)) for d, t in steps]
    assert presses == [(None, None)] * 4 + [(1_600_000_000, None)]


def test_an_expert_takes_over_when_the_driver_goes_back_to_an_earlier_phase():
    console = Console(RANK, hand_back_from=_Phase.NEAR, path=PATH_TUNING)
    console.element(POLICY_DRIVES, _Phase.NEAR, 0.1, COMMANDS, 10)
    console.element(POLICY_DRIVES, _Phase.NEAR, 0.1, COMMANDS, 20)
    assert _presses(console.element(POLICY_DRIVES, _Phase.FAR, 0.1, COMMANDS, 30)) == (30, None)


def test_an_expert_that_takes_over_before_the_hand_back_phase_drives_past_its_next_phase_and_hands_back_there():
    console = Console(RANK, hand_back_from=_Phase.HELD, path=PATH_TUNING)
    console.element(POLICY_DRIVES, _Phase.NEAR, 0.1, COMMANDS, 10)
    console.element(POLICY_DRIVES, _Phase.NEAR, 0.1, COMMANDS, 20)
    taken = console.element(POLICY_DRIVES, _Phase.FAR, 0.1, COMMANDS, 30)
    next_phase = console.element(EXPERT, _Phase.NEAR, 0.1, COMMANDS, 40)
    held = console.element(EXPERT, _Phase.HELD, 0.1, COMMANDS, 50)
    assert [_presses(element) for element in (taken, next_phase, held)] == [(30, None), (30, None), (30, 50)]


def test_a_commanded_pose_moves_at_the_speed_of_its_tuning_and_goes_back_to_a_grip_point_past_its_track_distance():
    command = CommandedPose(geom.Transform3D(), 0, CommandTuning(speed=0.2, turn_speed=1.0, track_m=0.1, track_rad=0.5))

    moved = command.advance(geom.Transform3D(np.array([1.0, 0.0, 0.0])), 500_000_000)
    np.testing.assert_allclose(moved.translation, [0.1, 0.0, 0.0])
    command.follow(geom.Transform3D(np.array([0.05, 0.0, 0.0])))
    np.testing.assert_allclose(command.pose.translation, [0.1, 0.0, 0.0])
    command.follow(geom.Transform3D(np.array([0.1, 0.0, -0.11])))
    np.testing.assert_allclose(command.pose.translation, [0.1, 0.0, -0.11])
