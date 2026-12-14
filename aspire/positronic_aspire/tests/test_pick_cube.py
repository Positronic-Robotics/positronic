from contextlib import closing

import pytest
from positronic_aspire.example import stand_in
from positronic_aspire.pick_cube import HELD, PickCube

from positronic import geom
from positronic.eval import InferenceCharge
from positronic.policy.base import Policy, PolicyEnd, Processor, Step
from positronic.policy.control import CONTROL_HAS_HELPER
from positronic.policy.executor import Executor
from positronic.policy.help import Help, HelpKind
from positronic.policy.needs import Needs, stated_needs
from positronic.policy.routines import OperatorAnswer, WithTimeout
from positronic.policy.sequential import Sequential
from positronic.policy.tests.fakes import DueAnswer

STEP_NS = 100_000_000
CUBE = geom.Transform3D(translation=[0.5, 0.0, 0.0])
ABOVE = [0.5, 0.0, 0.1]


class Move(Policy):
    """Send one step toward its goal, then return ``end``. Keep each goal."""

    def __init__(self, end=PolicyEnd.COMPLETE):
        self.end, self.goals = end, []

    def run(self, runtime, goal):
        self.goals.append(goal.translation.tolist())
        yield
        yield Step({'target': goal.translation.tolist()}, runtime.time_ns)
        return self.end


class Grasp(Policy):
    """Close the gripper on one step, then complete."""

    def run(self, runtime):
        yield
        yield Step({'grip': 1.0}, runtime.time_ns)
        return PolicyEnd.COMPLETE


class Forever(Policy):
    """Close the gripper on each step, and never end."""

    def run(self, runtime):
        yield
        while True:
            yield Step({'grip': 1.0}, runtime.time_ns)


class Check(Processor):
    """Answer the question at once with ``held``. Keep each question."""

    def __init__(self, held):
        self.held, self.questions = held, []

    def run(self, runtime, question):
        self.questions.append(question)
        yield
        return self.held


@pytest.fixture
def drive(monkeypatch):
    """Run a policy for at most ``limit`` steps on a clock that advances one step at a time. Return its end, or
    ``None`` when it does not end, and the commands of its steps."""

    def run(policy, obs, limit=100):
        clock = [0]
        with closing(Executor(lambda: clock[0], simulated=True, charge=InferenceCharge.NONE)) as runtime:
            monkeypatch.setattr(
                runtime, 'submit', lambda function, *args: DueAnswer(runtime, function(*args), runtime.time_ns)
            )
            commands = []
            with closing(runtime.start(policy)) as policy_run:
                for _ in range(limit):
                    try:
                        step = policy_run.send(obs)
                    except StopIteration as end:
                        return end.value, commands
                    assert step is not None
                    commands.append(step.commands)
                    clock[0] += STEP_NS
        return None, commands

    return run


def test_pick_cube_moves_above_the_cube_grasps_checks_and_lifts(drive):
    move, check = Move(), Check(held=True)
    end, commands = drive(PickCube(locate=lambda obs: CUBE, move_to=move, grasp=Grasp(), check=check), {})
    assert end is PolicyEnd.COMPLETE
    assert commands == [{'target': ABOVE}, {'grip': 1.0}, {'target': ABOVE}]
    assert move.goals == [ABOVE, ABOVE]
    assert check.questions == [HELD]


def test_pick_cube_gives_up_when_it_does_not_find_the_cube(drive):
    move = Move()
    end, commands = drive(PickCube(locate=lambda obs: None, move_to=move, grasp=Grasp(), check=Check(held=True)), {})
    assert end is PolicyEnd.GIVE_UP
    assert commands == []
    assert move.goals == []


def test_pick_cube_does_not_grasp_when_the_move_gives_up(drive):
    end, commands = drive(
        PickCube(locate=lambda obs: CUBE, move_to=Move(PolicyEnd.GIVE_UP), grasp=Grasp(), check=Check(held=True)), {}
    )
    assert end is PolicyEnd.GIVE_UP
    assert commands == [{'target': ABOVE}]


def test_pick_cube_asks_the_check_once_a_grasp_that_does_not_end_reaches_the_limit_that_its_caller_gives(drive):
    check = Check(held=True)
    grasp = Sequential(WithTimeout(0.3), Forever())
    end, commands = drive(PickCube(locate=lambda obs: CUBE, move_to=Move(), grasp=grasp, check=check), {})
    assert end is PolicyEnd.COMPLETE
    assert commands == [{'target': ABOVE}, {'grip': 1.0}, {'grip': 1.0}, {'grip': 1.0}, {'target': ABOVE}]
    assert check.questions == [HELD]


@pytest.mark.parametrize('held', [None, False])
def test_pick_cube_with_no_operator_gives_up_when_the_check_does_not_say_held(drive, held):
    move = Move()
    end, commands = drive(PickCube(locate=lambda obs: CUBE, move_to=move, grasp=Grasp(), check=Check(held=held)), {})
    assert end is PolicyEnd.GIVE_UP
    assert commands == [{'target': ABOVE}, {'grip': 1.0}]
    assert move.goals == [ABOVE]


def test_pick_cube_asks_the_operator_when_no_check_is_given_and_holds_the_rig_while_the_request_waits(drive):
    obs = {CONTROL_HAS_HELPER: True}
    end, commands = drive(PickCube(locate=lambda obs: CUBE, move_to=Move(), grasp=Grasp()), obs, limit=5)
    request = Help(kind=HelpKind.APPROVE, reason=HELD).to_commands()
    assert end is None
    assert commands == [{'target': ABOVE}, {'grip': 1.0}, {}, request, request]


def test_pick_cube_states_its_own_needs_and_the_meta_of_each_call():
    needs = Needs(observations=('image',))
    meta = PickCube(locate=lambda obs: CUBE, move_to=Move(), grasp=Grasp(), check=Check(held=True), needs=needs).meta()
    assert stated_needs(meta) == needs
    assert {'move_to', 'grasp', 'check'} <= meta.keys()


@pytest.mark.parametrize('approach_m', [0.0, -0.1, float('nan')])
def test_pick_cube_refuses_an_approach_that_is_not_a_positive_distance(approach_m):
    with pytest.raises(ValueError, match='approach_m'):
        PickCube(locate=lambda obs: CUBE, move_to=Move(), grasp=Grasp(), approach_m=approach_m)


def test_the_example_asks_the_operator_and_with_no_operator_gives_up_at_the_check(drive):
    policy = stand_in.instantiate()
    assert isinstance(policy.check, OperatorAnswer)
    end, commands = drive(policy, {})
    assert end is PolicyEnd.GIVE_UP
    assert commands == [{}, {}]
