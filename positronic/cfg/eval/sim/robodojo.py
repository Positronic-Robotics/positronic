import itertools
import logging
import random
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import replace

import configuronic as cfn

from positronic.cfg.eval import env_server_address, number_trials, require_finite_positive, spec
from positronic.drivers.roboarm.models import bundled_arx_x5_model
from positronic.eval import Eval, Observation, Task
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem, remote_embodiment
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter
from positronic.simulator.robodojo.launcher import serve_robodojo

# The layouts that RoboDojo finds unstable every time, by the task and the layout set.
_UNSTABLE_LAYOUTS = {('fill_egg_holder', 0): {10, 14, 29, 48}, ('general_pickup', 0): {29}}


def _first_layouts(task: str, layout_set: int, count: int) -> list[int]:
    """The first ``count`` layouts of ``task`` in ``layout_set``, without the ones that are unstable every time."""
    unstable = _UNSTABLE_LAYOUTS.get((task, layout_set), set())
    return list(itertools.islice((layout for layout in itertools.count() if layout not in unstable), count))


def _with_reruns(trials: list[Task], adapter: RobodojoAdapter) -> Iterator[Task]:
    """Each of ``trials``, and again while its episode ends unstable and its layout has attempts left.

    A trial runs again only for a driver that runs its episode before it asks for the next trial. A driver that lists
    the trials first gets each one once.
    """
    for trial in trials:
        attempt = 1
        while attempt <= robodojo_keys.MAX_LAYOUT_ATTEMPTS:
            scene = {**trial.prepare_args[eval_keys.SCENE], robodojo_keys.LAYOUT_ATTEMPT: attempt}
            # The episode of an earlier trial says nothing about this one.
            adapter.unstable_attempts = None
            yield replace(trial, prepare_args={**trial.prepare_args, eval_keys.SCENE: scene})
            if adapter.unstable_attempts is None:
                break
            attempt = adapter.unstable_attempts + 1


@cfn.config(
    task=None, dimension=None, layout_set=0, seed=None, trial_count=None, timeout=None, env_server=None, batch_size=None
)
def _robodojo_eval(
    task: str | list[str] | None,
    dimension: str | None,
    layout_set: int,
    seed: int | None,
    trial_count: int | None,
    timeout: float | None,
    env_server: str | None,
    batch_size: int | None,
) -> Eval:
    """A RoboDojo eval: the embodiment proxies a remote RoboDojo env with two ARX X5 arms, and the task carries the
    scenario.

    ``task`` is a task name or a list of them. ``dimension`` is a dimension of the benchmark: ``generalization``,
    ``memory``, ``precision``, ``long-horizon`` or ``open``. A ``_random`` task is in the dimension of its base task.
    An unbound selection selects every task. The env resolves the selection when the run starts.

    Each trial is one layout of ``layout_set`` (0, 1 or 2), which RoboDojo makes in advance. The seed of its episode is
    ``seed`` plus the number of the layout, and each trial records it. The seed changes only the random choices of
    RoboDojo in the episode, and ``seed`` 0 gives the seeds of RoboDojo's own eval. With no ``seed``, each run draws one
    for all its trials. ``trial_count`` runs that many layouts of each task, from the first. Without it, each task runs
    as many episodes as RoboDojo's own eval (``eval_nums``).

    RoboDojo finds some layouts unstable. A layout that is unstable every time is left out, and the next one takes its
    place. The env resets another unstable layout again. When the task marks a layout unstable during the episode, the
    episode ends with the fault ``unstable_layout``, and the eval runs the same layout and seed again. A trial has 3
    attempts in all, and each of its episodes records the attempts so far as ``eval.layout_attempts``. The fault with 3
    attempts means that the trial has no score. The fault with fewer means that another episode of the trial follows.
    A score leaves out each episode with the fault. RoboDojo's own eval has no second attempt: it runs the next layout
    in place of each unstable one.

    The default deadline is 10 s after the step limit of the task, so the verdict of the env ends a trial. The reset
    of each trial gives the text of its layout as the instruction. The embodiment publishes the X5 model, and reports
    and takes the pose of each arm at its ``gripper`` site. RoboDojo's own IK solves a pose command.

    ``env_server`` is the ``host:port`` of a RoboDojo env server that already runs, which this eval shares with other
    evals: each drives one slot. Start that server with
    ``python -m positronic.simulator.robodojo.launcher --max-envs <n> --port <port>``: it serves batch after batch
    until Ctrl-C stops it. Without ``env_server``, the eval launches a server of its own, with one slot.
    ``batch_size`` is how many evals start each batch on that server; the server builds that many slots for them.
    Without it, a batch waits for every slot of the server. One batch holds one task and one layout set: the server
    refuses a batch whose resets differ. Each eval runs all its own trials, so evals with the same arguments run the
    same layouts.

    The policy gets the measured closure of each gripper as ``grip.<arm>``, and the gripper command that RoboDojo last
    applied as ``commanded_grip.<arm>``, with 1 for open. RoboDojo's own eval gives a policy the applied command as the
    state of the gripper.

    The eval records three privileged signals at each step, and never gives them to the policy. ``object_pose`` holds
    the pose of each object of the layout. ``checks`` holds RoboDojo's counters of the task's checks, from which
    RoboDojo derives its reward. ``process_score`` is RoboDojo's process score, from 0 to 100.
    """
    require_finite_positive('trial_count', trial_count)
    require_finite_positive('timeout', timeout)
    if timeout is not None:
        logging.warning('--eval.timeout %ss replaces the deadline after the step limit of each task', timeout)
    serve = serve_robodojo() if env_server is None else nullcontext(env_server_address(env_server))
    adapter = RobodojoAdapter(CAMERAS)
    proxy = RemoteEnvControlSystem(adapter, serve, batch_size)
    embodiment = remote_embodiment(
        proxy, CAMERAS, descriptor='remote.robodojo.arx_x5_bimanual', static_meta=bundled_arx_x5_model()
    )
    commanded_grip = robodojo_keys.COMMANDED_GRIP
    suffixes = tuple(f'.{arm}' for arm in robodojo_keys.ARMS)
    embodiment.observations[commanded_grip] = Observation(proxy.observations[commanded_grip], None, suffixes)

    def tasks() -> Iterator[Task]:
        # The seconds between the step limit of a task and the default deadline of its trial.
        timeout_margin_sec = 10.0
        # RoboDojo's random generators take a seed of 32 bits, and the layout number is added to this one.
        run_seed = seed if seed is not None else random.randrange(2**31)
        trials = []
        selection = spec(**{robodojo_keys.SELECT_TASK: task, robodojo_keys.SELECT_DIMENSION: dimension})
        for listed in proxy.tasks(selection):
            params = listed.params
            length = params[robodojo_keys.STEP_LIMIT] * params[robodojo_keys.CONTROL_DT]
            deadline = timeout if timeout is not None else length + timeout_margin_sec
            trial = Task(instruction=listed.instruction, timeout_sec=deadline)
            count = trial_count if trial_count is not None else params[robodojo_keys.EVAL_NUMS]
            trials += [
                (
                    trial,
                    {
                        **params,
                        robodojo_keys.LAYOUT_SET: layout_set,
                        robodojo_keys.LAYOUT: layout,
                        eval_keys.SEED: run_seed + layout,
                    },
                )
                for layout in _first_layouts(params[eval_keys.TASK], layout_set, count)
            ]
        return _with_reruns(number_trials(trials), adapter)

    privileged = {
        robodojo_keys.OBJECT_POSE: proxy.privileged[robodojo_keys.OBJECT_POSE],
        robodojo_keys.CHECKS: proxy.privileged[robodojo_keys.CHECKS],
        robodojo_keys.PROCESS_SCORE: proxy.privileged[robodojo_keys.PROCESS_SCORE],
    }
    return Eval(embodiment, tasks, privileged=privileged, done=proxy.done, instruction=proxy.instruction)


# Every task of the benchmark on layout set 0, with the episodes of RoboDojo's own eval.
benchmark = _robodojo_eval.override(task=None)

# One dimension each: the five axes that RoboDojo reports scores on.
generalization = _robodojo_eval.override(dimension='generalization')
memory = _robodojo_eval.override(dimension='memory')
precision = _robodojo_eval.override(dimension='precision')
long_horizon = _robodojo_eval.override(dimension='long-horizon')
open = _robodojo_eval.override(dimension='open')

# Single-task smoke targets: one episode on the first layout.
stack_bowls = _robodojo_eval.override(task='stack_bowls', trial_count=1)
stack_blocks = _robodojo_eval.override(task='stack_blocks', trial_count=1)
