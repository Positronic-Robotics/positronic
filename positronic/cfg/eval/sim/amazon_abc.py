import configuronic as cfn
from eval_vocabulary.episode import ABC_TASK_EVAL_SIGNAL

from positronic.cfg.eval import build_tasks, require_finite_positive, spec
from positronic.drivers.roboarm.models import bundled_yam_model
from positronic.eval import Eval, Task
from positronic.simulator.amazon_abc import keys as abc_keys
from positronic.simulator.amazon_abc import mapping
from positronic.simulator.amazon_abc.adapter import CAMERAS, AbcAdapter
from positronic.simulator.amazon_abc.launcher import serve_abc
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem, remote_embodiment


@cfn.config(
    camera_dict=CAMERAS,
    camera_height=260,
    camera_width=416,
    camera_view=mapping.CameraView.ZED_X,
    timeout=(mapping.ABC_EVAL_STEPS + 1) * mapping.ABC_CONTROL_DT,
    seed=None,
    task=None,
    trial_count=1,
    scene_hook=None,
    scene_hook_kwargs=None,
)
def all_tasks(
    task,
    trial_count,
    timeout,
    camera_dict,
    camera_height,
    camera_width,
    camera_view,
    seed,
    scene_hook,
    scene_hook_kwargs,
):
    """An ABC eval on the bimanual i2rt YAM.

    ``task`` is a name, an alias, a prompt, or a list of them; unbound, it sweeps every task ABC lists.
    ``camera_view`` is a ``mapping.CameraView`` or its value. ABC truncates each trial one or two actions before
    ``timeout``, so the verdict of its last action arrives by then. The default timeout gives the horizon of ABC's own
    eval, and ``timeout=None`` gives that horizon with no deadline. A run with another timeout is not comparable with
    ABC's own scores.

    A task's instruction is the prompt ABC lists for it. A seeded reset draws the prompt of some tasks, and some
    tasks move the prompt during an episode: the env publishes each such prompt as a new goal.

    ``scene_hook`` is ``<file>.py:<function>``: the env server calls it with each ABC env it builds, with the keyword
    arguments ``scene_hook_kwargs``, before the seeded reset. A hook that gives the env its own layout makes the run
    not comparable with ABC's own scores.
    """
    require_finite_positive('timeout', timeout)
    view = mapping.CameraView(camera_view)
    episode_steps = mapping.ABC_EVAL_STEPS if timeout is None else mapping.episode_steps(timeout)
    proxy = RemoteEnvControlSystem(
        AbcAdapter(camera_dict),
        serve_abc(mapping.task_names(task), scene_hook=scene_hook, scene_hook_kwargs=scene_hook_kwargs),
    )
    embodiment = remote_embodiment(
        proxy, camera_dict, descriptor='remote.abc.yam_bimanual', static_meta=bundled_yam_model()
    )
    privileged = {
        mapping.OBS_SIM_STATE: proxy.privileged[mapping.OBS_SIM_STATE],
        ABC_TASK_EVAL_SIGNAL: proxy.privileged[mapping.OBS_TASK_EVAL],
    }

    def tasks() -> list[Task]:
        task_scenes = [
            (
                Task(instruction=listed.instruction, timeout_sec=timeout),
                {
                    **listed.params,
                    abc_keys.CAMERA_HEIGHT: camera_height,
                    abc_keys.CAMERA_WIDTH: camera_width,
                    abc_keys.CAMERA_VIEW: view.value,
                    abc_keys.EPISODE_STEPS: episode_steps,
                },
            )
            for listed in proxy.tasks(spec(**{mapping.SELECT_TASKS: task}))
        ]
        return build_tasks(task_scenes, seed, trial_count)

    return Eval(embodiment, tasks, privileged=privileged, done=proxy.done, instruction=proxy.instruction)


put_bottles = all_tasks.override(task='put_plastic_bottles_in_bin')
