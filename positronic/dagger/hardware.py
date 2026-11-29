"""The rig of the DAgger rounds on hardware with no platform: the drivers of the rig, the inputs of the rig operator,
and the teleoperator, a person at the teleop service."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Protocol

import pimm
from positronic import telemetry
from positronic.dagger.rounds import Rig, Station
from positronic.dagger.takeover import Driver, StepLimit
from positronic.eval import Embodiment
from positronic.eval import keys as eval_keys
from positronic.policy.base import Policy


class RigOperatorInputs(Protocol):
    """The control system of the inputs of the rig operator. ``scene`` answers when the scene is ready. ``done`` ends
    an episode, and its payload goes into the answer."""

    scene: pimm.calls.ControlSystemHandler[Any, None]
    done: pimm.ControlSystemEmitter


class HardwareRig(Rig):
    """A real rig with no platform. ``embodiment`` makes the drivers, and ``rig_operator`` the inputs of the rig
    operator, in the world of each Collect step. ``teleoperator`` is the person, who takes over by a press of their
    own, also in round 0. ``step_limits`` gives the step limit of each arm. The drivers run in processes of their own,
    and the rest in the process of the world. A driver opens its device only when its world starts it."""

    def __init__(
        self,
        embodiment: Callable[[], Embodiment],
        rig_operator: Callable[[], RigOperatorInputs],
        teleoperator: Policy,
        step_limits: Mapping[str | None, StepLimit],
    ):
        self._embodiment = embodiment
        self._rig_operator = rig_operator
        self._teleoperator = teleoperator
        self._step_limits = dict(step_limits)

    @property
    def step_limits(self) -> Mapping[str | None, StepLimit]:
        return self._step_limits

    @property
    def round_0_driver(self) -> Driver:
        return Driver.POLICY

    @contextmanager
    def station(self) -> Iterator[Station]:
        rig_operator = self._rig_operator()
        if not isinstance(rig_operator, pimm.ControlSystem):
            raise TypeError(f'The inputs of the rig operator are a control system, not {rig_operator!r}')
        embodiment = self._embodiment()
        if embodiment.simulated:
            raise ValueError(
                'HardwareRig runs on the system clock, and the embodiment is simulated. Use EnvServerRig or '
                'LiftCubeRig for a simulated rig'
            )
        if eval_keys.SCENE in embodiment.prepare_handlers:
            raise ValueError(f'The rig operator gives the {eval_keys.SCENE!r} handler, but the embodiment has one')
        embodiment = replace(
            embodiment, prepare_handlers={**embodiment.prepare_handlers, eval_keys.SCENE: rig_operator.scene}
        )
        with telemetry.one_run_id(), pimm.World(process_scope=telemetry.bind_from_env) as world:
            yield Station(world, embodiment, self._teleoperator, rig_operator.done, control_systems=(rig_operator,))
