import logging

import configuronic as cfn

from positronic.cfg.eval import number_trials, require_finite_positive, spec
from positronic.eval import NO_MODEL_ROBOT_META, Eval, Task
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem, remote_embodiment
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter
from positronic.simulator.robodojo.launcher import serve_robodojo


@cfn.config(task=None, dimension=None, layout_set=0, trial_count=None, timeout=None)
def _robodojo_eval(
    task: str | list[str] | None, dimension: str | None, layout_set: int, trial_count: int | None, timeout: float | None
) -> Eval:
    """A RoboDojo eval: the embodiment proxies a remote RoboDojo env with two ARX X5 arms, and the task carries the
    scenario.

    ``task`` is a task name or a list of them. ``dimension`` is a dimension of the benchmark: ``generalization``,
    ``memory``, ``precision``, ``long-horizon`` or ``open``. A ``_random`` task is in the dimension of its base task.
    An unbound selection selects every task. The env resolves the selection when the run starts.

    Each trial is one layout of ``layout_set`` (0, 1 or 2): RoboDojo makes each layout in advance, and seeds the
    episode with the index of the layout. ``trial_count`` runs that many layouts of each task, from the first.
    Without it, each task runs the episodes of RoboDojo's own eval (``eval_nums``). A layout that RoboDojo finds
    unstable ends its trial with the fault ``unstable_layout``. RoboDojo's own eval leaves such a layout out of its
    count, and runs the next layout in its place. This sweep runs no layout in its place.

    The default deadline is 10 s after the step limit of the task, so the verdict of the env ends a trial. The reset
    of each trial gives the text of its layout as the instruction. The embodiment publishes no arm model, so it runs
    only policies that send joint commands.
    """
    require_finite_positive('trial_count', trial_count)
    require_finite_positive('timeout', timeout)
    if timeout is not None:
        logging.warning('--eval.timeout %ss replaces the deadline after the step limit of each task', timeout)
    proxy = RemoteEnvControlSystem(RobodojoAdapter(CAMERAS), serve_robodojo())
    # positronic bundles no model of the X5, so no pose signal has a frame.
    embodiment = remote_embodiment(
        proxy, CAMERAS, descriptor='remote.robodojo.arx_x5_bimanual', static_meta=NO_MODEL_ROBOT_META
    )

    def tasks() -> list[Task]:
        # The seconds between the step limit of a task and the default deadline of its trial.
        timeout_margin_sec = 10.0
        trials = []
        selection = spec(**{robodojo_keys.SELECT_TASK: task, robodojo_keys.SELECT_DIMENSION: dimension})
        for listed in proxy.tasks(selection):
            params = listed.params
            length = params[robodojo_keys.STEP_LIMIT] * params[robodojo_keys.CONTROL_DT]
            deadline = timeout if timeout is not None else length + timeout_margin_sec
            trial = Task(instruction=listed.instruction, timeout_sec=deadline)
            # TODO: run the next layout in place of an unstable one, as RoboDojo's own eval does.
            layouts = trial_count if trial_count is not None else params[robodojo_keys.EVAL_NUMS]
            trials += [
                (trial, {**params, robodojo_keys.LAYOUT_SET: layout_set, robodojo_keys.LAYOUT: layout})
                for layout in range(layouts)
            ]
        return number_trials(trials)

    return Eval(embodiment, tasks, done=proxy.done, instruction=proxy.instruction)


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
