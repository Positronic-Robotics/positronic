"""The rig of the DAgger rounds on hardware with no platform: the drivers of the rig, the inputs of the rig operator,
and the teleoperator, a person at the teleop service."""

from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from functools import cached_property
from typing import Any, Protocol

import pimm
from positronic import telemetry, wire
from positronic.dagger.rounds import Rig, run_harness
from positronic.dagger.takeover import StepLimit
from positronic.dataset.serializers import Serializer
from positronic.eval import Embodiment
from positronic.eval import keys as eval_keys
from positronic.policy.base import Policy
from positronic.policy.harness import Harness, Rollout


class RigOperatorInputs(Protocol):
    """The control system of the inputs of the rig operator. ``scene`` answers when the scene is ready. ``done`` ends
    an episode, and its payload goes into the answer."""

    scene: pimm.calls.ControlSystemHandler[Any, None]
    done: pimm.ControlSystemEmitter


class HardwareRig(Rig):
    """A real rig with no platform. ``embodiment`` makes the drivers, and ``rig_operator`` the inputs of the rig
    operator, in the world of each Collect step. ``teleoperator`` is the helper. ``step_limits`` gives the step limit
    of each arm. The drivers run in processes of their own, and the rest in the process of the world. A driver opens
    its device only when its world starts it, because the rig also makes an embodiment that no world starts."""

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

    @cached_property
    def _unstarted(self) -> Embodiment:
        return self._embodiment()

    @property
    def observations(self) -> Collection[str]:
        return self._unstarted.observations.keys()

    @property
    def commands(self) -> Mapping[str, Serializer | None]:
        return {name: command.serializer for name, command in self._unstarted.commands.items()}

    @property
    def step_limits(self) -> Mapping[str | None, StepLimit]:
        return self._step_limits

    @contextmanager
    def harness(self, *, takes_over_at_start: bool) -> Iterator[tuple[Callable[[Rollout], dict[str, Any]], Policy]]:
        with telemetry.one_run_id(), pimm.World(process_scope=telemetry.bind_from_env) as world:
            rig_operator = self._rig_operator()
            if not isinstance(rig_operator, pimm.ControlSystem):
                raise TypeError(f'The inputs of the rig operator are a control system, not {rig_operator!r}')
            embodiment = self._embodiment()
            if embodiment.simulated:
                raise ValueError(
                    'HardwareRig runs on the system clock, and the embodiment is simulated. Use EnvServerRig or '
                    'MujocoRig for a simulated rig'
                )
            if eval_keys.SCENE in embodiment.prepare_handlers:
                raise ValueError(f'The rig operator gives the {eval_keys.SCENE!r} handler, but the embodiment has one')
            embodiment = replace(
                embodiment, prepare_handlers={**embodiment.prepare_handlers, eval_keys.SCENE: rig_operator.scene}
            )
            harness = Harness(embodiment)
            wire.wire_embodiment(world, harness, embodiment, done=rig_operator.done)
            with run_harness(world, harness, [rig_operator], embodiment.control_systems) as perform:
                yield perform, self._teleoperator
