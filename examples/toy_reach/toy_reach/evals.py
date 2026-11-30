"""The reach eval of the toy rig. Run it with ``positronic eval run --eval=@toy_reach.evals.reach``."""

from functools import partial

import configuronic as cfn

from positronic.cfg.eval import build_tasks
from positronic.eval import Command, Embodiment, Eval, Observation, Task
from positronic.eval import keys as eval_keys
from toy_reach import keys
from toy_reach.sim import PointArm


@cfn.config(speed=0.2, tolerance=0.01, step_s=0.02)
def point_arm(speed: float, tolerance: float, step_s: float) -> tuple[Embodiment, PointArm]:
    arm = PointArm(speed, tolerance, step_s)
    embodiment = Embodiment(
        descriptor='toy_reach.point_arm',
        observations={keys.POSITION: Observation(arm.position, None), keys.MARKER: Observation(arm.marker, None)},
        commands={keys.TARGET: Command(arm.target, None)},
        prepare_handlers={eval_keys.SCENE: arm.scene},
        static_meta={},
        meta_source=None,
        control_systems=(arm,),
        simulated=True,
    )
    return embodiment, arm


@cfn.config(rig=point_arm, markers=((0.3, 0.1), (-0.2, 0.25), (0.1, -0.3)), timeout=10.0, seed=None, trial_count=1)
def _reach(rig, markers, timeout, seed, trial_count) -> Eval:
    """Each marker is a scene: the scene prepare puts the arm tip at the origin and the marker at its place."""
    embodiment, arm = rig
    task = Task(instruction='Touch the marker.', timeout_sec=timeout)
    scenes = [(task, {keys.SCENE_START: (0.0, 0.0), keys.SCENE_MARKER: tuple(marker)}) for marker in markers]
    return Eval(embodiment, partial(build_tasks, scenes, seed, trial_count), done=arm.done)


reach = _reach.override()
