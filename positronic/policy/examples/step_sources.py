"""A harness runs a ``Dagger`` for four steps and records the episode. ``step_sources`` reads the source of each step.

    uv run --locked python positronic/policy/examples/step_sources.py

The manager sends a command on the second and the third step, so it drives these steps. The base drives the others.
"""

import tempfile
from pathlib import Path

import pimm
from positronic import wire
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.eval import Command, Embodiment, Task
from positronic.policy.base import At, Capabilities, Policy, PolicyEnd, Step
from positronic.policy.control import step_sources
from positronic.policy.dagger import Dagger
from positronic.policy.harness import Harness, Rollout
from positronic.policy.keys import OBS

JOINT = 'joint'
PERIOD_NS = 10_000_000


class Scripted(Policy):
    """Send ``commands``, one dict for each step."""

    def __init__(self, *commands: dict[str, float]):
        self._commands = commands

    def run(self, runtime, capabilities: Capabilities):
        obs = yield
        for commands in self._commands:
            obs = yield Step(commands, At(obs[OBS.TIME_NS] + PERIOD_NS))
        return PolicyEnd.COMPLETE


class Idle(pimm.ControlSystem):
    """The owner of the receiver of the rig's commands."""

    def run(self, should_stop, clock):
        while not should_stop.value:
            yield pimm.Sleep(0.001)


def main() -> tuple[str, ...]:
    base = Scripted(*({JOINT: 0.0} for _ in range(4)))
    manager = Scripted({}, {JOINT: 1.0}, {JOINT: 1.0}, {})
    rig = Idle()
    embodiment = Embodiment(
        descriptor='example',
        observations={},
        commands={JOINT: Command(pimm.FakeReceiver(rig), None)},
        prepare_handlers={},
        static_meta={},
        meta_source=None,
        simulated=True,
    )
    harness = Harness(embodiment)
    with tempfile.TemporaryDirectory() as root, pimm.World(virtual_time=True) as world:
        wire.wire_embodiment(world, harness, embodiment)
        perform = world.pair(harness.perform_task)
        loop = world.start([harness, rig])
        answer = perform(Rollout(Task('move', None), Dagger(base, manager), LocalDatasetWriter(Path(root))))
        while not answer.done():
            next(loop)
        answer.result()
        source = step_sources(LocalDataset(Path(root))[0])
    print(source)
    return source


if __name__ == '__main__':
    main()
