"""Legacy ``positronic-inference`` CLI: the attended ``real`` (keyboard), ``web`` and ``web_eval`` (browser console)
paths, plus the ``sim`` and ``stats`` aliases over ``cli.eval.run``."""

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

import configuronic as cfn
import pos3

import pimm
import positronic.cfg.embodiment
import positronic.cfg.eval.real.droid
import positronic.cfg.policy as policy_cfg
from pimm.logging import init_logging
from positronic import keys, telemetry, wire
from positronic.cfg.eval.sim.positronic import stack_cubes
from positronic.cli.eval.run import prepare_output_dir, run, run_world, scoped_env_var
from positronic.dataset.dataset import DatasetFactory, DatasetWriter
from positronic.dataset.local_dataset import LocalDatasetWriter, load_all_datasets
from positronic.drivers.keyboard import KeyboardControl
from positronic.eval import Embodiment, Eval, Task
from positronic.eval import keys as eval_keys
from positronic.gui.web import StationConsole
from positronic.policy import Policy
from positronic.policy.harness import Harness, Rollout
from positronic.simulator.env_server.telemetry import ENV_TELEMETRY_DIR

logger = logging.getLogger(__name__)


class KeyboardOperator(KeyboardControl):
    """The keyboard that runs episodes: ``s`` asks for one through ``perform_task``, ``p`` ends the live one,
    ``q`` ends the run.

    One episode is in flight at a time: a press while one runs is declined here, with a warning. It holds
    the pending answer because that is where the episode's terminal, its error or a refused ask arrives, and
    it logs that as it lands. ``next_task`` makes the trial and the policy opens its session, once per accepted
    press. Every episode records through ``writer``, and none records when that is ``None``.
    """

    def __init__(self, next_task: Callable[[], Task], policy: Policy, writer: DatasetWriter | None):
        super().__init__(quit_key='q')
        self._next_task = next_task
        self._policy = policy
        self._writer = writer
        self._pending: pimm.calls.Answer[dict[str, Any]] | None = None
        self.instruction = pimm.ControlSystemEmitter[str](self)
        self.perform_task = pimm.calls.ControlSystemCaller[Rollout, dict[str, Any]](self)
        self.done = pimm.ControlSystemEmitter[dict[str, Any]](self)

    def _each_round(self, key: str | None) -> None:
        super()._each_round(key)
        if self._pending is not None and self._pending.done():
            try:  # rules-allow: swallowed-error — the operator is who this failure is for
                logger.info(f'Episode ended: {self._pending.result()}')
            except Exception as e:
                logger.error(f'Episode failed: {e}')
            self._pending = None
        match key:
            case 's' if self._pending is not None:
                logger.warning('An episode is already running: press [p] to stop it')
            case 's':
                try:
                    rollout = Rollout(self._next_task(), self._policy, self._writer)
                    self.instruction.emit(rollout.task.instruction)
                    self._pending = self.perform_task(rollout)
                except Exception as e:  # rules-allow: swallowed-error — the operator is who this failure is for
                    logger.error(f'Episode failed to open: {e}')
            case 'p':
                self.done.emit({eval_keys.ENDED_BY: eval_keys.EndedBy.OPERATOR})


def real(
    policy,
    embodiment: Embodiment,
    next_task: Callable[[], Task],
    output_dir=None,
    dataset_factory: DatasetFactory = LocalDatasetWriter,
):
    """Run one hardware embodiment attended and headless, the keyboard deciding when an episode starts and
    finishes.

    The keyboard shows nothing; ``web`` shows the cameras. A run ends when the operator returns — on ``q``, or on
    a stdin that is not a terminal — since a control system returning stops the world.
    """
    if embodiment.simulated:
        raise ValueError('the keyboard path drives hardware in real time; run a simulated embodiment as `sim`')

    with scoped_env_var(ENV_TELEMETRY_DIR):
        output_path = prepare_output_dir(output_dir)
        operator = KeyboardOperator(
            next_task, policy, dataset_factory(output_path) if output_path is not None else None
        )
        logger.info('Keyboard controls: [s]tart, sto[p], [q]uit')
        run_world(embodiment, operator, done=operator.done)


real_cfg = cfn.Config(
    real,
    embodiment=positronic.cfg.embodiment.droid,
    next_task=positronic.cfg.eval.real.droid.attended_trials,
    policy=policy_cfg.placeholder,
)


@scoped_env_var(ENV_TELEMETRY_DIR)
def web(
    policy,
    embodiment: Embodiment,
    next_task: Callable[[], Task],
    output_dir=None,
    host: str = '127.0.0.1',
    port: int = 8080,
    dataset_factory: DatasetFactory = LocalDatasetWriter,
    privileged: dict[str, pimm.ControlSystemEmitter] | None = None,
):
    """Run one hardware embodiment attended from a browser, at ``http://{host}:{port}/``.

    The page shows each camera that the policy observes, starts an episode on the trial ``next_task`` makes, and ends
    it with a pass or fail verdict. The run ends on the page's End run or on Ctrl-C. The policy's metadata is read once
    before the page opens, so a policy that cannot answer stops the run there. Each episode also records the
    ``privileged`` signals, which neither the policy nor the page gets.
    """
    if embodiment.simulated:
        raise ValueError('the web console drives hardware in real time; run a simulated embodiment as `sim`')

    output_path = prepare_output_dir(output_dir)
    writer = dataset_factory(output_path) if output_path is not None else None
    console = StationConsole(next_task, policy, writer, host=host, port=port)
    harness = Harness(embodiment)
    with telemetry.one_run_id(), pimm.World(process_scope=telemetry.bind_from_env) as world:
        recorded = privileged if writer is not None else None
        wire.wire_embodiment(world, harness, embodiment, privileged=recorded, done=console.done)
        world.connect(console.instruction, harness.instruction)
        world.connect(console.perform_task, harness.perform_task)
        for name, observation in embodiment.observations.items():
            if keys.is_camera(name):
                world.connect(observation.source, console.cameras[name])
        producers = [cs for cs in embodiment.control_systems if cs is not None]
        world.run([harness], [*producers, console])


web_cfg = cfn.Config(
    web,
    embodiment=positronic.cfg.embodiment.droid,
    next_task=positronic.cfg.eval.real.droid.attended_trials,
    policy=policy_cfg.placeholder,
)


class RepeatedTrials:
    """The trials of an eval in order, one per call. The first follows the last."""

    def __init__(self, tasks: Callable[[], Iterable[Task]]):
        self._tasks = tasks
        self._left: list[Task] = []

    def __call__(self) -> Task:
        self._left = self._left or list(self._tasks())
        if not self._left:
            raise ValueError('the eval has no trial to run')
        trial = self._left.pop(0)
        # The operator decides how many episodes the run has.
        return replace(trial, meta={key: value for key, value in trial.meta.items() if key != eval_keys.TRIAL_COUNT})


@cfn.config(eval=positronic.cfg.eval.real.droid.pick_place, policy=policy_cfg.placeholder)
def web_eval(
    policy: Policy,
    eval: Eval,
    output_dir: str | None = None,
    host: str = '127.0.0.1',
    port: int = 8080,
    dataset_factory: DatasetFactory = LocalDatasetWriter,
):
    """Run the trials of ``eval`` as ``web`` does, one per Start, and record the eval's privileged signals."""
    web(
        policy,
        eval.embodiment,
        RepeatedTrials(eval.tasks),
        output_dir=output_dir,
        host=host,
        port=port,
        dataset_factory=dataset_factory,
        privileged=eval.privileged,
    )


# Console entry point for [project.scripts].
@pos3.with_mirror()
def _internal_main():
    init_logging()
    cfn.cli({
        'run': real_cfg,
        'real': real_cfg,  # `real` is the documented name for the hardware path
        'web': web_cfg,
        'web_eval': web_eval,
        'sim': run.override(eval=stack_cubes),
        'stats': stats,
    })


@cfn.config(fields=['eval.object', 'eval.external_camera', 'eval.tote_placement'])
def stats(output_dir: str, fields: list[str]):
    dataset = load_all_datasets(pos3.download(output_dir))
    counts = Counter()
    for i in range(len(dataset)):
        static = dataset[i].static
        counts[tuple(static.get(f, 'N/A') for f in fields)] += 1

    n = len(fields)
    subtotals = [0] * n
    prev_key = None

    def _print_subtotal(level):
        row = list(prev_key[:level]) + ['Total'] + [''] * (n - level - 1) + [str(subtotals[level])]
        print('\t'.join(row))
        subtotals[level] = 0

    print('\t'.join(fields + ['count']))
    for key, count in sorted(counts.items()):
        if prev_key is not None:
            change_level = next((i for i in range(n) if key[i] != prev_key[i]), n)
            for level in range(n - 1, change_level, -1):
                _print_subtotal(level)

        print('\t'.join([*key, str(count)]))
        for level in range(n):
            subtotals[level] += count
        prev_key = key

    if prev_key is not None:
        for level in range(n - 1, -1, -1):
            _print_subtotal(level)


if __name__ == '__main__':
    _internal_main()
