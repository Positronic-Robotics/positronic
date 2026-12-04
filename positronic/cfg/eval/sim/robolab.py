from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path

import configuronic as cfn
from eval_vocabulary.episode import GT_STATE_SIGNAL, SUBTASK_SIGNAL

from positronic import keys
from positronic.cfg.eval import env_server_address, number_trials, require_finite_positive, spec
from positronic.drivers.roboarm.models import bundled_franka_model, bundled_yam_model
from positronic.eval import Embodiment, Eval, Task
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem, remote_embodiment
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab.adapter import RobolabDroidAdapter, RobolabRobot, RobolabYamAdapter
from positronic.simulator.robolab.launcher import ROBOT_DIR, serve_robolab


def _camera_set(robot: str, sets: Mapping[str, tuple[str, ...]], name: str) -> tuple[str, ...]:
    if name not in sets:
        raise ValueError(f'the {robot} has the camera sets {sorted(sets)}, not {name!r}')
    return sets[name]


def _droid_camera_dict(cameras: str) -> dict[str, str]:
    """A set with one exterior binds it to ``EXTERIOR_IMAGE``, so a two-camera policy reads the same key whichever
    exterior the run renders."""
    exteriors = [keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2]
    names = _camera_set('DROID rig', robolab_keys.CAMERA_SETS, cameras)
    return {keys.WRIST_IMAGE if name == robolab_keys.WRIST_CAMERA else exteriors.pop(0): name for name in names}


def _droid_embodiment(proxy: RemoteEnvControlSystem, camera_dict: dict[str, str]) -> Embodiment:
    # The env server holds no positronic, so the client carries the rig's model (Franka arm + Robotiq 2F-85).
    return remote_embodiment(proxy, camera_dict, descriptor='remote.robolab.droid', static_meta=bundled_franka_model())


# The DROID rig: one Franka arm with a Robotiq 2F-85, driven by a joint or a pose command.
droid = cfn.Config(
    RobolabRobot,
    env='droid_env:DroidEnv',
    env_dir=ROBOT_DIR,
    default_cameras=robolab_keys.WRIST_LEFT_RIGHT,
    camera_dict=_droid_camera_dict,
    adapter=RobolabDroidAdapter,
    embodiment=_droid_embodiment,
)

# The observation name of each YAM camera, as the YAM rig names its cameras.
_YAM_CAMERAS = {
    robolab_keys.TOP_CAMERA: keys.EXTERIOR_IMAGE,
    robolab_keys.LEFT_WRIST_CAMERA: keys.WRIST_LEFT_IMAGE,
    robolab_keys.RIGHT_WRIST_CAMERA: keys.WRIST_RIGHT_IMAGE,
}


def _yam_camera_dict(cameras: str) -> dict[str, str]:
    return {_YAM_CAMERAS[name]: name for name in _camera_set('YAM', robolab_keys.YAM_CAMERA_SETS, cameras)}


def _yam_embodiment(proxy: RemoteEnvControlSystem, camera_dict: dict[str, str]) -> Embodiment:
    # The env server holds no positronic, so the client carries the arm model, as the rig records it.
    return remote_embodiment(
        proxy, camera_dict, descriptor='remote.robolab.yam_bimanual', static_meta=bundled_yam_model()
    )


# The two-arm YAM: its env solves the pose command of an arm to its joints, and reports every pose in the YAM rig frame.
yam = cfn.Config(
    RobolabRobot,
    env='yam_env:YamEnv',
    env_dir=ROBOT_DIR,
    default_cameras=robolab_keys.TOP_AND_WRISTS,
    camera_dict=_yam_camera_dict,
    adapter=RobolabYamAdapter,
    embodiment=_yam_embodiment,
)


def _task_lib_paths(task_libs: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    """Each task library directory as an absolute path; one path alone is a list of one."""
    libs = [task_libs] if isinstance(task_libs, str | Path) else task_libs
    return tuple(Path(lib).expanduser().resolve() for lib in libs)


@cfn.config(
    robot=droid,
    cameras=None,
    instruction_type='default',
    trial_count=1,
    timeout=None,
    horizon_sec=None,
    env_server=None,
    batch_size=None,
    task_libs=(),
    refill=False,
)
def _robolab_eval(
    task, instruction_type, trial_count, timeout, horizon_sec, robot, cameras, env_server, batch_size, task_libs, refill
):
    """A RoboLab eval: the embodiment proxies a remote RoboLab env, the task carries the scenario.

    Each RoboLab task has a fixed scene, a language instruction in three phrasings (``instruction_type``
    ``default``/``vague``/``specific``), a time budget and a scripted success check. A task can sit in several of
    the categories ``visual``, ``relational`` and ``procedural``, so the category sweeps overlap.

    ``_robolab_eval`` leaves ``task`` unbound; each named config below is a ``.override`` binding it — to a
    single task name, a category, or ``None`` for every task. A list of names also works. The env resolves it
    when the run starts, and lists each task's instruction in the ``instruction_type`` phrasing.

    ``robot`` is the ``RobolabRobot`` in the task scenes: ``droid``, ``yam`` or the config of a robot from another
    package (``--eval.robot=@package.module.config``).

    ``cameras`` names the set the run renders, one of the robot's sets. For the DROID rig: both exteriors and the
    wrist, or one exterior and the wrist. For the YAM: the top camera and both wrists. Without it, the run renders the
    robot's ``default_cameras``. The set rides each trial's reset token, so evals of two sets can share one env
    server. One batch holds one task and one set: the server refuses a batch whose resets differ.

    ``horizon_sec`` replaces the episode length of every task of the run, and the default deadline follows it. A
    run with it is not comparable with RoboLab's own scores.

    ``env_server`` is the ``host:port`` of a RoboLab env server that already runs, which this eval shares with
    other evals: each drives one clone of its scene. The server's robot must be ``robot``, and every eval that
    shares it must set the same ``horizon_sec``. Without it, the eval launches a server of its own.
    ``batch_size`` is how many evals start each batch on that server; the server builds that many clones for them.
    Without it, a batch waits for every clone of the server.
    ``refill`` resets this eval's clone alone into the batch that runs on ``env_server``, while the other clones run.
    Its task, its ``cameras``, its ``horizon_sec`` and its ``batch_size`` must be those of the batch. Only a frozen
    clone, or a clone whose eval left, takes it.

    ``task_libs`` are task library directories on the env server's host (``positronic.simulator.robolab.task_catalog``);
    ``task`` may name their tasks, and no category or ``None`` sweep includes them. A DROID run also takes the
    camera sets of their ``cameras.py``. A shared ``env_server`` must serve the same libraries.

    positronic launches a single task-agnostic env server in RoboLab's own Isaac Lab interpreter; the proxy
    drives it over the socket and the task name, instruction type, camera set and episode length override ride each
    trial's reset token.
    The eval records two privileged signals and never gives them to the policy. ``subtask`` is the env's live
    subtask progress ``[status, completed, total, score]``. ``gt_state`` is the scene state: object poses, gripper
    contacts and progress per condition chain.
    """
    require_finite_positive('timeout', timeout)
    require_finite_positive('horizon_sec', horizon_sec)
    cameras = cameras or robot.default_cameras
    camera_dict = robot.camera_dict(cameras)
    if env_server is None:
        serve = serve_robolab(robot.env, robot.env_dir, task_libs=_task_lib_paths(task_libs))
    else:
        serve = nullcontext(env_server_address(env_server))
    if refill and env_server is None:
        raise ValueError('refill resets a clone into the batch of a shared env_server, and this eval names none')
    proxy = RemoteEnvControlSystem(robot.adapter(camera_dict), serve, batch_size, refill=refill)
    embodiment = robot.embodiment(proxy, camera_dict)

    def tasks() -> list[Task]:
        trials = []
        for listed in proxy.tasks(spec(task=task, **{robolab_keys.SELECT_INSTRUCTION_TYPE: instruction_type})):
            params = {**listed.params, robolab_keys.CAMERAS: cameras}
            if horizon_sec is not None:
                params = {**params, robolab_keys.EPISODE_LENGTH_OVERRIDE: horizon_sec}
            # RoboLab truncates an episode at its length, so the deadline sits above it and the env's verdict ends a
            # trial.
            length = params[robolab_keys.EPISODE_LENGTH] if horizon_sec is None else horizon_sec
            deadline = timeout if timeout is not None else length + 10.0
            trial = Task(instruction=listed.instruction, timeout_sec=deadline)
            trials += [(trial, params) for _ in range(trial_count)]
        return number_trials(trials)

    privileged = {
        SUBTASK_SIGNAL: proxy.privileged[robolab_keys.SUBTASK],
        GT_STATE_SIGNAL: proxy.privileged[robolab_keys.GT_STATE],
    }
    return Eval(embodiment, tasks, privileged=privileged, done=proxy.done)


# Every task the benchmark holds, in one run.
benchmark = _robolab_eval.override(task=None)

# One category each — the three axes RoboLab reports scores on.
visual = _robolab_eval.override(task='visual')
relational = _robolab_eval.override(task='relational')
procedural = _robolab_eval.override(task='procedural')

# Single-task smoke targets: the simplest pick-and-place, and the task the committed e2e fixture replays.
banana_in_bowl = _robolab_eval.override(task='BananaInBowlTask')
rubiks_cube_and_banana = _robolab_eval.override(task='RubiksCubeAndBananaTask')

# The two-arm YAM in the RoboLab task scenes: every task, and the simplest pick-and-place.
yam_benchmark = _robolab_eval.override(task=None, robot=yam)
yam_banana_in_bowl = yam_benchmark.override(task='BananaInBowlTask')
