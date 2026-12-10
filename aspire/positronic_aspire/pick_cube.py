"""``PickCube``, a policy made of calls."""

from collections.abc import Callable
from typing import Any

from positronic_policy import geom
from positronic_policy.base import Obs, Policy, PolicyEnd, PolicyRun, Processor, Runtime, Step
from positronic_policy.needs import Needs
from positronic_policy.routines import OperatorAnswer, OperatorControl, ask, joined_meta, run_policy, wait_for
from positronic_policy.utils import check_finite_positive

GRASP = 'Grasp the cube'
HELD = 'Is the cube in the gripper?'
FINISH = 'Finish the grasp'


class PickCube(Policy):
    """Find the cube with ``locate``, move ``approach_m`` above it with ``move_to``, grasp it with ``grasp``, ask
    ``check`` whether it holds, and lift it. ``needs`` is what ``locate`` reads.

    ``PickCube`` sets no time limit: pass a ``grasp`` that ends, such as ``Sequential(WithTimeout(20), model)``. When
    the cube is not held, the operator takes control and then says that the grasp is done. The policy gives up with no
    cube, a failed move, no answer or no finish from the operator.
    """

    def __init__(
        self,
        *,
        locate: Callable[[Obs], geom.Transform3D | None],
        move_to: Policy,
        grasp: Policy,
        approach_m: float = 0.1,
        check: Processor[Obs, Step, bool | None] | None = None,
        needs: Needs | None = None,
    ) -> None:
        check_finite_positive(approach_m, 'approach_m')
        self.locate, self.move_to, self.grasp, self.approach_m = locate, move_to, grasp, approach_m
        self.check = OperatorAnswer() if check is None else check
        self.needs = Needs() if needs is None else needs

    def meta(self) -> dict[str, Any]:
        return joined_meta(self.needs, move_to=self.move_to, grasp=self.grasp, check=self.check)

    def run(self, runtime: Runtime) -> PolicyRun:
        obs = yield
        cube, obs = yield from wait_for(runtime, runtime.submit(self.locate, obs), obs)
        if cube is None:
            return PolicyEnd.GIVE_UP
        above = geom.Transform3D(translation=[0.0, 0.0, self.approach_m]) * cube
        moved, obs = yield from run_policy(runtime, self.move_to, obs, above, name='move_to')
        if moved is not PolicyEnd.COMPLETE:
            return PolicyEnd.GIVE_UP
        # A grasp that gives up can still hold the cube, so the check decides.
        _, obs = yield from run_policy(runtime, self.grasp, obs, name='grasp', instruction=GRASP)
        held, obs = yield from ask(runtime, HELD, obs, by=self.check, name='check')
        if held is None:
            return PolicyEnd.GIVE_UP
        if not held:
            finished, obs = yield from run_policy(runtime, OperatorControl(), obs, name='finish', instruction=FINISH)
            if finished is not True:
                return PolicyEnd.GIVE_UP
        lifted, _ = yield from run_policy(runtime, self.move_to, obs, above, name='move_to')
        return PolicyEnd.COMPLETE if lifted is PolicyEnd.COMPLETE else PolicyEnd.GIVE_UP
