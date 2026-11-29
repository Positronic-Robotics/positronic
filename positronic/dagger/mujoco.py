"""The simulated rig of the DAgger rounds on CPU: ``MujocoSim`` in the process, with the ``lift_cube`` scene. The
teleoperator is its scripted expert, or a person at the teleop service."""

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from functools import cached_property
from typing import Any

import numpy as np
from eval_vocabulary.episode import GT_STATE_GRIPPER_CONTACT, GT_STATE_OBJECTS, GT_STATE_POSE, GT_STATE_SIGNAL

import pimm
from positronic import wire
from positronic.cfg.embodiment import mujoco_franka
from positronic.dagger.lift_cube import CUBE, CUBE_NAME, LiftCubeDone
from positronic.dagger.rounds import MakeTeleoperator, Rig, run_harness
from positronic.dagger.teleoperator import Teleoperator
from positronic.dataset.serializers import Serializer
from positronic.eval import Embodiment
from positronic.policy.base import Policy
from positronic.policy.harness import Harness, Rollout
from positronic.simulator.mujoco.sim import MujocoSim
from positronic.simulator.mujoco.transforms import MujocoSceneTransform

# The rate of the ground truth: once for each step of the expert.
GT_STATE_FPS = 50.0


class GroundTruthSim(MujocoSim):
    """``MujocoSim`` that also emits ``gt_state``, the privileged ground truth of the objects that ``objects`` names
    by body: ``.objects.<name>.pose`` as [x, y, z, qw, qx, qy, qz], and ``.objects.<name>.gripper_contact``, whether a
    finger touches the object. It emits at ``gt_state_fps`` and with each frame that it publishes."""

    def __init__(
        self,
        mujoco_model_path: str,
        loaders: Sequence[MujocoSceneTransform],
        *,
        objects: Mapping[str, str],
        gt_state_fps: float,
        suffix: str = '_ph',
    ):
        self._objects = dict(objects)
        self._finger_bodies = (f'left_finger{suffix}', f'right_finger{suffix}')
        self._gt_state_period = 1.0 / gt_state_fps
        self._gt_state_due = 0.0
        super().__init__(mujoco_model_path, loaders, suffix=suffix)
        self.gt_state = pimm.ControlSystemEmitter[Mapping[str, Any]](self)

    def _bind_model(self):
        super()._bind_model()
        self._finger_ids = [self.model.body(name).id for name in self._finger_bodies]

    def _publish_frame(self):
        super()._publish_frame()
        self._emit_gt_state()

    def _step_and_emit(self, now: float) -> None:
        super()._step_and_emit(now)
        if now >= self._gt_state_due:
            self._gt_state_due = now + self._gt_state_period
            self._emit_gt_state()

    def _emit_gt_state(self):
        if not self.gt_state.num_bound:
            return
        contact = self.data.contact
        touching = self.model.geom_bodyid[np.stack([contact.geom1, contact.geom2])]
        truth: dict[str, Any] = {}
        for name, body_name in self._objects.items():
            body = self.data.body(body_name)
            pair = touching == body.id
            touched = bool(
                np.any(
                    (pair[0] & np.isin(touching[1], self._finger_ids))
                    | (pair[1] & np.isin(touching[0], self._finger_ids))
                )
            )
            truth[f'.{GT_STATE_OBJECTS}.{name}.{GT_STATE_POSE}'] = np.concatenate([body.xpos, body.xquat])
            truth[f'.{GT_STATE_OBJECTS}.{name}.{GT_STATE_GRIPPER_CONTACT}'] = touched
        self.gt_state.emit(truth)


class MujocoRig(Rig):
    """``GroundTruthSim`` of the model ``mujoco_model_path`` with the scene of ``loaders``, on a virtual clock, for each
    Collect step. The embodiment has the cameras ``cameras``: the name of each observation, and the camera of the
    model that gives it. An episode ends with success when the cube is up.

    ``teleoperator`` is a person, as ``HardwareRig`` takes one, or it makes the scripted expert of each Collect step,
    such as ``LiftCubeExpert``, which reads the ground truth of the cube. A world that a person drives runs no faster
    than the wall clock. The person takes over in round 0 as on a rig, after the episode starts.
    """

    def __init__(
        self,
        mujoco_model_path: str,
        loaders: Sequence[MujocoSceneTransform],
        *,
        teleoperator: Teleoperator | MakeTeleoperator,
        cameras: Mapping[str, str] | None = None,
    ):
        self._model_path = mujoco_model_path
        self._loaders = tuple(loaders)
        self._teleoperator = teleoperator
        self._cameras = dict(cameras or {})

    def _sim(self) -> GroundTruthSim:
        return GroundTruthSim(
            self._model_path, self._loaders, objects={CUBE_NAME: CUBE.body_name}, gt_state_fps=GT_STATE_FPS
        )

    @cached_property
    def _unrun(self) -> Embodiment:
        return mujoco_franka(self._sim(), self._cameras)

    @property
    def observations(self) -> Collection[str]:
        return self._unrun.observations.keys()

    @property
    def commands(self) -> Mapping[str, Serializer | None]:
        return {name: command.serializer for name, command in self._unrun.commands.items()}

    @contextmanager
    def harness(self, *, takes_over_at_start: bool) -> Iterator[tuple[Callable[[Rollout], dict[str, Any]], Policy]]:
        sim = self._sim()
        embodiment = mujoco_franka(sim, self._cameras)
        done = LiftCubeDone()
        teleoperator = self._teleoperator
        person_drives = isinstance(teleoperator, Teleoperator)
        with pimm.World(virtual_time=True, wall_paced=person_drives) as world:
            harness = Harness(embodiment)
            world.connect(sim.gt_state, done.gt_state)
            wire.wire_embodiment(world, harness, embodiment, privileged={GT_STATE_SIGNAL: sim.gt_state}, done=done.done)
            if not person_drives:
                teleoperator = teleoperator(world.pair(sim.gt_state), takes_over_at_start=takes_over_at_start)
            with run_harness(world, harness, [done, *embodiment.control_systems]) as perform:
                yield perform, teleoperator
