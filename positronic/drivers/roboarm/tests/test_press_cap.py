"""How hard an arm presses a finger pad on a desk with ``ArmGuard.step``. The arm rests where the spring of its joints
and a desk with no friction hold it."""

from dataclasses import dataclass

import numpy as np
import pytest

from positronic import geom
from positronic.drivers.roboarm import BoxSide
from positronic.drivers.roboarm.guard import ArmGuard, Guard, JointSpring, Side, WorkspaceBox
from positronic.drivers.roboarm.trossen.guard import TrossenGuard
from positronic.drivers.roboarm.trossen.kinematics import TrossenKinematics
from positronic.drivers.roboarm.yam.guard import YamGuard
from positronic.drivers.roboarm.yam.kinematics import YamKinematics

sk = pytest.importorskip('shared_kinematics')

CAP = 10.0
ALLOWANCE = 0.03
DESK_Z = -0.001  # the desk top, just under its side of the box, so a pad on the desk is past the side
DT = 1.0 / 200
STEP_RAD = 0.004  # the farthest that a joint sent moves in a tick
MOST_TICKS = 1500  # of one move
OVER_RELAXATION = 1.7  # of the solve for the pad forces: the two pads of a gripper press nearly as one
DOWN = geom.Rotation.from_euler([np.pi, 0.0, 0.0])


@dataclass
class PressedArm:
    guard: ArmGuard
    spring: JointSpring
    sent: np.ndarray

    def _pads(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = [row for row in self.guard._guard.distances(q).planes if row.floor < 0.0]
        return np.array([row.distance for row in rows]) - DESK_Z, np.array([row.gradient for row in rows])

    def rest(self) -> tuple[np.ndarray, float]:
        """The joints where the arm rests on the desk, and the force of its pads on the desk, in N."""
        free = self.sent + self.spring.sag
        q, force = free, np.zeros(0)
        for _ in range(8):  # the desk holds the pads where the forces, each 0 or more, take them out of it
            height, gradient = self._pads(q)
            give = gradient / self.spring.stiffness
            compliance = give @ gradient.T
            above = height + gradient @ (free - q)
            force = np.zeros(len(height))
            for _ in range(200):
                before = force.copy()
                for i in range(len(height)):
                    rise = above[i] + compliance[i] @ force
                    force[i] = max(0.0, force[i] - OVER_RELAXATION * rise / compliance[i, i])
                if np.abs(force - before).max(initial=0.0) < 1e-4:
                    break
            last, q = q, free + force @ give
            if np.abs(q - last).max() < 1e-7:
                break
        return q, float(force.sum())

    def move(self, target: np.ndarray, spring: JointSpring | None) -> tuple[float, float]:
        """Step toward ``target``, and return the most force on the desk and the force at the end."""
        most = force = 0.0
        for _ in range(MOST_TICKS):
            q, force = self.rest()
            most = max(most, force)
            step = target - self.sent
            step *= min(1.0, STEP_RAD / max(np.max(np.abs(step)), 1e-12))
            sent = self.guard.step(self.sent, q, self.sent + step, DT, spring=spring)
            if np.abs(sent - self.sent).max() < 1e-5:
                break
            self.sent = sent
        return max(most, self.rest()[1]), self.rest()[1]


@dataclass
class OverTheDesk:
    """An arm with its tool down over the desk, and two joint targets with its pads 40 mm under the desk."""

    pressed: PressedArm
    kinematics: YamKinematics | TrossenKinematics
    under: np.ndarray  # straight below the start
    aside: np.ndarray  # 80 mm to the side of ``under``


BOX = WorkspaceBox({BoxSide.DESK: Side('surface', (0.0, 0.0, 1.0), 0.0)}, finger_bend_travel=ALLOWANCE, press_cap=CAP)


def _yam() -> tuple[ArmGuard, YamKinematics, JointSpring, np.ndarray]:
    side = sk.Side(name=BoxSide.DESK, kind='surface', n=(0.0, 0.0, 1.0), d=0.0)
    box = sk.Box(sides=[side], finger_bend_travel=ALLOWANCE, press_cap=CAP)
    spring = JointSpring(np.array([80.0, 80.0, 80.0, 10.0, 10.0, 10.0]), sag=np.zeros(6))
    return YamGuard(box, geom.Transform3D()), YamKinematics(), spring, np.array([0.0, 1.3, 1.3, -0.9, 0.0, 0.0])


def _trossen() -> tuple[ArmGuard, TrossenKinematics, JointSpring, np.ndarray]:
    stiffness = np.array([128.0, 128.0, 128.0, 80.0, 40.0, 40.0])
    # The arm hangs under the joints sent, as with a gravity torque of 8, 6 and 2 Nm on joints 1 to 3
    spring = JointSpring(stiffness, sag=np.array([0.0, 8.0, -6.0, -2.0, 0.0, 0.0]) / stiffness)
    return (
        TrossenGuard(Guard(box=BOX, gripper_hulls=True)),
        TrossenKinematics(),
        spring,
        np.array([0.0, 1.3, 1.3, -1.2, 0.0, 0.0]),
    )


@pytest.fixture(params=[_yam, _trossen], ids=['yam', 'trossen'])
def arm(request: pytest.FixtureRequest) -> OverTheDesk:
    guard, kinematics, spring, seed = request.param()

    def over(aside: float, z: float, start: np.ndarray) -> np.ndarray:
        target = geom.Transform3D(np.array([0.32, aside, z]), DOWN)
        return kinematics.reach(target, start, kinematics.lower, kinematics.upper)

    high = over(0.0, 0.15, seed)
    pads = min(row.distance for row in guard._guard.distances(high).planes if row.floor < 0.0)
    above, below = 0.15 - pads + 0.04, 0.15 - pads - 0.04
    pressed = PressedArm(guard, spring, over(0.0, above, high))
    return OverTheDesk(pressed, kinematics, over(0.0, below, high), over(0.08, below, high))


def test_a_pad_presses_on_the_desk_with_at_most_the_cap(arm: OverTheDesk):
    pressed, under = arm.pressed, arm.under
    most, rest = pressed.move(under, pressed.spring)
    assert most < 1.02 * CAP
    assert rest > 0.9 * CAP


def test_with_no_spring_the_same_target_presses_over_the_cap(arm: OverTheDesk):
    pressed, under = arm.pressed, arm.under
    most, _ = pressed.move(under, None)
    assert most > 1.5 * CAP


def test_a_pad_at_the_cap_slides_along_the_desk(arm: OverTheDesk):
    pressed, aside = arm.pressed, arm.aside
    pressed.move(arm.under, pressed.spring)
    most, rest = pressed.move(aside, pressed.spring)
    q, _ = pressed.rest()
    assert most < 1.02 * CAP
    assert rest > 0.9 * CAP
    assert abs(q[0] - aside[0]) < 0.03  # joint 0 turns the arm to the side by 0.18 to 0.25 rad


def test_the_press_counts_at_the_opening_of_the_gripper_now_or_at_each_opening_after_an_old_report(arm: OverTheDesk):
    guard, kinematics, spring = arm.pressed.guard, arm.kinematics, arm.pressed.spring
    tilted = DOWN * geom.Rotation.from_euler([0.4, 0.4, 0.0])

    def lowest(q: np.ndarray, opening: float) -> float:
        return min(row.distance for row in guard._guard.distances(q, opening=opening).planes if row.floor < 0.0)

    def closed_pad_at(height: float) -> np.ndarray:
        q, z = arm.pressed.sent, 0.2
        for _ in range(5):
            q = kinematics.reach(
                geom.Transform3D(np.array([0.32, 0.0, z]), tilted), q, kinematics.lower, kinematics.upper
            )
            z += height - lowest(q, 0.0)
        return q

    q, sent, target = closed_pad_at(0.015), closed_pad_at(-0.010), closed_pad_at(-0.011)
    assert lowest(q, 0.0) > 0.0 > lowest(q, 1.0)
    opens = sk.GripperReport(0.0, 1.0, at=0.0)

    def step(now: float, limit: JointSpring | None) -> np.ndarray:
        return guard.step(sent, q, target, DT, opens.to_commanded(now), spring=limit, measured=opens.measured(now))

    np.testing.assert_array_equal(step(0.0, spring), step(0.0, None))
    # The report is old, so the fingers can be open: the open pad presses at the joints read
    old = sk.GripperReport.FRESH_S
    assert lowest(step(old, spring), 1.0) > lowest(sent, 1.0) > lowest(step(old, None), 1.0)


def test_a_step_off_the_desk_stays_whole(arm: OverTheDesk):
    pressed, under = arm.pressed, arm.under
    above = pressed.sent.copy()
    pressed.move(under, pressed.spring)
    pressed.move(above, pressed.spring)
    np.testing.assert_allclose(pressed.sent, above, atol=1e-3)


def test_a_box_that_lets_no_pad_past_a_side_leaves_the_step_as_it_is(arm: OverTheDesk):
    pressed, under = arm.pressed, arm.under
    side = sk.Side(name=BoxSide.DESK, kind='surface', n=(0.0, 0.0, 1.0), d=0.0)
    guard = YamGuard(sk.Box(sides=[side]), geom.Transform3D())
    q, _ = pressed.rest()
    step = pressed.sent + 0.001 * (under - pressed.sent)
    with_spring = guard.step(pressed.sent, q, step, DT, spring=pressed.spring)
    np.testing.assert_array_equal(with_spring, guard.step(pressed.sent, q, step, DT, spring=None))
