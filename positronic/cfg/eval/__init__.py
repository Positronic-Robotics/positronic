import random
from dataclasses import replace
from typing import Any

import configuronic as cfn
import numpy as np

from positronic.eval import Task
from positronic.eval import keys as eval_keys
from positronic.utils import check_finite_positive


@cfn.config()
def unset():
    """No eval. It lives in this package so a relative ``--eval=.sim.positronic.stack_cubes`` resolves
    against it, and it instantiates to None so ``run`` can act on the absence."""
    return None


def require_finite_positive(arg: str, value: float | None) -> None:
    if value is not None:
        check_finite_positive(value, f'--eval.{arg}')


def load_reference_image(path: str | None) -> np.ndarray | None:
    """Decode a configured image file once for the trials that use it."""
    if path is None:
        return None
    import cv2

    pixels = cv2.imread(path, cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError(f'Cannot read reference image: {path}')
    return cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)


def env_server_address(env_server: str) -> tuple[str, int]:
    """The ``(host, port)`` of an ``--eval.env_server`` given as ``host:port``."""
    host, _, port = env_server.rpartition(':')
    if not host or not port.isdigit():
        raise ValueError(f'--eval.env_server is host:port, not {env_server!r}')
    return host, int(port)


def spec(**selection) -> dict[str, Any]:
    """The spec an env resolves: the selection arguments an eval binds, an unbound (``None``) one absent."""
    return {name: value for name, value in selection.items() if value is not None}


def number_trials(trials: list[tuple[Task, dict]]) -> list[Task]:
    """One trial per ``(task, params)`` pair: its scene prepare is asked with the params, and its episode records
    them beside the trial's place in the sweep."""
    return [
        replace(
            task,
            prepare_args={**task.prepare_args, eval_keys.SCENE: params},
            meta={**task.meta, **params, eval_keys.TRIAL_INDEX: i, eval_keys.TRIAL_COUNT: len(trials)},
        )
        for i, (task, params) in enumerate(trials)
    ]


def build_tasks(task_scenes: list[tuple[Task, dict]], seed: int | None, trial_count: int) -> list[Task]:
    """The sweep an eval runs: one copy of each task per seed, with the seed beside its scene.

    Each ``task_scenes`` entry is a task and its scene-spec base (LIBERO's suite and task id, say), swept over the seed
    set; an eval with no scene axis passes one task with an empty scene. ``seed`` ``None`` draws an independent
    random seed per trial; an int runs ``seed .. seed + trial_count - 1`` for every scene.
    """
    return number_trials([
        (task, {**scene, eval_keys.SEED: seed + s if seed is not None else random.randrange(2**31)})
        for task, scene in task_scenes
        for s in range(trial_count)
    ])
