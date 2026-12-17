import logging
import random
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, NamedTuple

import configuronic as cfn
from eval_vocabulary.episode import MOLMO_TASK_METRICS_SIGNAL

from positronic import keys
from positronic.cfg.eval import env_server_address, number_trials, require_finite_positive, spec
from positronic.eval import Eval, Task
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server.proxy import EnvTask, RemoteEnvControlSystem, remote_embodiment
from positronic.simulator.molmo_spaces import keys as molmo_keys
from positronic.simulator.molmo_spaces import mapping
from positronic.simulator.molmo_spaces.adapter import SHOULDER_CAMERAS, MolmoAdapter, ShoulderSide, trial_cameras
from positronic.simulator.molmo_spaces.launcher import serve_molmo_spaces
from positronic.simulator.molmo_spaces.success_profile import SuccessProfile

# Margin for the harness to observe the simulator's terminal signal.
_TIMEOUT_MARGIN_SEC = 1.0


def _parse_episode_path(path: str) -> tuple[mapping.BenchmarkPath, int]:
    bench, _, index = path.rpartition('/')
    if not bench or not index.isdigit():
        raise ValueError(f'an episode path is <benchmark path>/<episode index>, not {path!r}')
    return mapping.BenchmarkPath.parse(bench), int(index)


_EPISODE_CAMERA_KEYS = (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)
_SHOULDER_ALIASES = frozenset(camera for cameras in SHOULDER_CAMERAS.values() for camera in cameras)


def _env_server(env_server: str | None, hook_files: list[mapping.HookFile]) -> AbstractContextManager[tuple[str, int]]:
    """The env server of the eval: the server at ``env_server``, or one that the eval launches for its hook files."""
    if env_server is not None:
        return nullcontext(env_server_address(env_server))
    roots = {hook_file.env_hook.parent for hook_file in hook_files}
    if len(roots) > 1:
        raise ValueError(
            f'the hook files of the eval are in {len(roots)} directories, and a launched server takes one hook root; '
            'dial a server with --eval.env_server'
        )
    return serve_molmo_spaces(hook_root=next(iter(roots), None))


def _check_episode_cameras(exterior_sides: list[ShoulderSide], episode_cameras: dict[str, str]) -> None:
    for key, camera in episode_cameras.items():
        if key not in _EPISODE_CAMERA_KEYS:
            raise ValueError(f'--eval.episode_cameras maps {key}, not one of {", ".join(_EPISODE_CAMERA_KEYS)}')
        if camera in _SHOULDER_ALIASES:
            raise ValueError(
                f'--eval.episode_cameras maps {key} to the shoulder camera {camera}; with_right_shoulder sets those'
            )
        if len(exterior_sides) > 1 and key in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2):
            raise ValueError(
                f'--eval.episode_cameras replaces {key}, whose camera the seed draws; set with_right_shoulder=False'
            )


class _EpisodeSet(NamedTuple):
    """Episodes that run under the same settings."""

    pins: list[tuple[mapping.BenchmarkPath, int]] | None  # None selects the episodes by the benchmark dimensions.
    hook_file: mapping.HookFile | None
    settings: dict[str, Any]  # The trial params of the settings, which each trial of the set records.


def _episode_set(
    pins: list[tuple[mapping.BenchmarkPath, int]] | None,
    exterior_order: list[ShoulderSide],
    env_hook: str | None,
    episode_cameras: dict[str, str] | None,
    with_right_shoulder: bool,
    with_object_image_points: bool,
    success_profile: str,
) -> _EpisodeSet:
    """The set of ``pins`` under the settings; ``exterior_order`` is the shoulder order of an eval with both."""
    hook_file = None if env_hook is None else mapping.HookFile.read(Path(env_hook).expanduser().resolve())
    episode_cameras = episode_cameras or {}
    exterior_sides = exterior_order if with_right_shoulder else [ShoulderSide.LEFT]
    _check_episode_cameras(exterior_sides, episode_cameras)
    sides = (
        {} if keys.EXTERIOR_IMAGE in episode_cameras else {molmo_keys.EXTERIOR_SIDES: [s.value for s in exterior_sides]}
    )
    settings = {
        **sides,
        molmo_keys.EPISODE_CAMERAS: episode_cameras,
        molmo_keys.WITH_RIGHT_SHOULDER: with_right_shoulder,
        molmo_keys.WITH_OBJECT_IMAGE_POINTS: with_object_image_points,
        molmo_keys.SUCCESS_PROFILE: SuccessProfile(success_profile).value,
        molmo_keys.ENV_HOOK: None if hook_file is None else hook_file.record,
    }
    return _EpisodeSet(pins, hook_file, settings)


def _pins(episode_paths: list[str], argument: str) -> list[tuple[mapping.BenchmarkPath, int]]:
    if not episode_paths:
        raise ValueError(f'--eval.{argument} must name at least one episode')
    return [_parse_episode_path(path) for path in episode_paths]


# The arguments of ``benchmarks`` that an entry of ``episode_sets`` can give for the episodes of its set.
_SET_ARGUMENTS = frozenset({
    'episode_paths',
    'env_hook',
    'episode_cameras',
    'with_right_shoulder',
    'with_object_image_points',
    'success_profile',
})


def _episode_sets(
    entries: list[dict[str, Any]], defaults: dict[str, Any], exterior_order: list[ShoulderSide]
) -> list[_EpisodeSet]:
    """The set of each entry of ``--eval.episode_sets``, whose settings replace those of ``defaults``."""
    if not entries:
        raise ValueError('--eval.episode_sets must hold at least one set')
    sets = []
    for i, entry in enumerate(entries):
        if unknown := entry.keys() - _SET_ARGUMENTS:
            raise ValueError(f'an episode set takes {sorted(_SET_ARGUMENTS)}, not {sorted(unknown)}')
        settings = {**defaults, **entry}
        pins = _pins(settings.pop('episode_paths', []), f'episode_sets[{i}].episode_paths')
        sets.append(_episode_set(pins, exterior_order, **settings))
    return sets


def _camera_keys(sets: list[_EpisodeSet]) -> dict[str, tuple[str, ...]]:
    """The cameras of the first set, whose image keys every set must serve."""
    cameras = [trial_cameras(episode_set.settings) for episode_set in sets]
    if any(other.keys() != cameras[0].keys() for other in cameras):
        raise ValueError(f'the episode sets serve other image keys: {sorted({tuple(c) for c in cameras})}')
    return cameras[0]


def _pinned_listing(
    proxy: RemoteEnvControlSystem, pins: list[tuple[mapping.BenchmarkPath, int]], selection: dict[str, Any]
) -> list[EnvTask]:
    """The env's task of each pin, in pin order: one listing per benchmark."""
    by_bench: dict[mapping.BenchmarkPath, list[int]] = {}
    for bench, index in pins:
        by_bench.setdefault(bench, []).append(index)
    found = {}
    for bench, indices in by_bench.items():
        bench_selection = spec(
            **bench._asdict(), **{mapping.SELECT_EPISODES: list(dict.fromkeys(indices))}, **selection
        )
        for entry in proxy.tasks(bench_selection):
            listed_bench = mapping.BenchmarkPath(*(entry.params[key] for key in molmo_keys.BENCHMARK_DIMENSIONS))
            found[listed_bench, entry.params[molmo_keys.EPISODE_INDEX]] = entry
    return [found[pin] for pin in pins]


@cfn.config(
    suite=None,
    scene_dataset=None,
    task_config=None,
    benchmark=None,
    episodes=None,
    episode_paths=None,
    episode_sets=None,
    trial_count=1,
    timeout=None,
    seed=None,
    horizon_sec=None,
    with_right_shoulder=True,
    with_object_image_points=True,
    episode_cameras=None,
    env_hook=None,
    env_server=None,
    success_profile=SuccessProfile.MOLMO_NATIVE,
)
def benchmarks(
    suite: str | list[str] | None,
    scene_dataset: str | list[str] | None,
    task_config: str | list[str] | None,
    benchmark: str | list[str] | None,
    episodes: int | list[int] | None,
    episode_paths: list[str] | None,
    episode_sets: list[dict[str, Any]] | None,
    trial_count: int,
    timeout: float | None,
    seed: int | None,
    horizon_sec: float | None,
    with_right_shoulder: bool,
    with_object_image_points: bool,
    episode_cameras: dict[str, str] | None,
    env_hook: str | None,
    env_server: str | None,
    success_profile: str,
) -> Eval:
    """A DROID evaluation over selected MolmoSpaces benchmark episodes.

    Each benchmark dimension accepts a name, a list or None (all found); ``episodes`` accepts indices.
    ``episode_paths`` pins episodes across benchmarks instead, each as ``<benchmark path>/<index>``, and runs
    them in list order; it takes no benchmark dimension and no ``episodes``.
    ``episode_sets`` runs sets of pinned episodes in list order, each set under settings of its own, on one env server.
    Each set is a dict with ``episode_paths`` and any of ``env_hook``, ``episode_cameras``, ``with_right_shoulder``,
    ``with_object_image_points`` and ``success_profile``, which replace the arguments of the eval for its episodes. All
    sets must serve the same image keys. ``episode_sets`` takes no ``episode_paths``, no benchmark dimension and no
    ``episodes``.
    ``seed=None`` follows the benchmark's seed convention. The default timeout is the benchmark horizon
    plus a margin; an explicit timeout replaces it. ``horizon_sec`` replaces the horizon of every selected
    benchmark, and the default timeout follows it. It is for demonstrations by a person, not for a scored eval.

    The policy sees the wrist camera and two shoulder cameras, left and right, in ``image.exterior`` and
    ``image.exterior_2``. The run draws their order once from ``seed``, or at random when ``seed`` is None,
    and every trial records it under ``molmo.exterior_sides``. The right shoulder camera hides the grasp site
    in some episodes; an open selection leaves those out, and a pinned one is refused.

    ``with_right_shoulder=False`` serves the left shoulder camera alone, in ``image.exterior``, and runs every episode.
    Every trial records it under ``molmo.with_right_shoulder``.

    ``with_object_image_points=False`` drops the object image points sensor of MolmoSpaces, which renders a segmentation
    mask for each camera at each step. No observation reads it, but it draws from the global NumPy generator, so a
    scored eval keeps it. Every trial records it under ``molmo.with_object_image_points``.

    ``episode_cameras`` maps the wrist or an exterior image key to an episode camera that the env serves under it,
    in place of the default camera, for example ``{'image.exterior_2': 'exo_camera_2'}``. An exterior key needs
    ``with_right_shoulder=False``, and a shoulder camera is refused. Every trial records the map under
    ``molmo.episode_cameras``. A map that replaces ``image.exterior`` records no ``molmo.exterior_sides``.

    ``env_hook`` is a file that defines ``HOOK``, an ``env_hook.EnvHook`` that the server applies to each episode of
    the eval: for example a task class, a camera model or a grip scale of its own. ``EnvHook`` states what a hook can
    change. Each reset token names the file and the SHA-256 digest that the eval reads from it, and the server refuses
    a file with another digest. The eval and the server read the file at the same path, so a dialed server on another
    box needs the same file at that path. A server loads only the hook files under the hook root of its operator: the
    eval launches its server with the directory of ``env_hook``, and a dialed server needs a ``--hook-root`` that holds
    the file. An eval whose hook files are in more than one directory needs a dialed server. Every trial records the
    name and digest of the hook file that the server runs under ``molmo.env_hook``, or None without a hook. A run with
    a hook or an episode camera is not comparable with stock scores.

    ``env_server`` is the ``host:port`` of a MolmoSpaces env server that already runs. Without it, the eval launches
    a server of its own. Start a server to dial with
    ``python -m positronic.simulator.molmo_spaces.launcher --port <port> [--hook-root <dir>]``: it serves eval runs one
    after another, with one episode at a time, until Ctrl-C stops it.

    ``success_profile`` is a ``SuccessProfile`` or its value: how the server judges success and when it ends a trial.
    ``molmo_native`` is MolmoSpaces' own verdict, and the trial ends at the first step where it is true.
    ``molmo_native_tail_v1`` takes the same verdict and records 1 s more after it, so its scores equal those of
    ``molmo_native``. ``strict_v1`` needs its predicate to hold for 1 s, and records 1 s more after the verdict.
    ``strict_v2`` is ``strict_v1``, but a joint pushed past its closed position reads as closed. Every trial records the
    profile under ``molmo.success_profile``. A strict score is not comparable with a native one, or with a score of the
    other strict profile.
    """
    if trial_count < 1:
        raise ValueError(f'--eval.trial_count must be at least 1, got {trial_count}')
    require_finite_positive('timeout', timeout)
    require_finite_positive('horizon_sec', horizon_sec)
    if episode_paths is not None and episode_sets is not None:
        raise ValueError('--eval.episode_sets names its episodes, so --eval.episode_paths must be unset')
    pinning = 'episode_sets' if episode_sets is not None else 'episode_paths' if episode_paths is not None else None
    if pinning is not None:
        names = (*mapping.BenchmarkPath._fields, mapping.SELECT_EPISODES)
        values = (suite, scene_dataset, task_config, benchmark, episodes)
        bound = [name for name, value in zip(names, values, strict=True) if value is not None]
        if bound:
            raise ValueError(f'--eval.{pinning} names its benchmarks, so --eval.{bound[0]} must be unset')
    defaults = {
        'env_hook': env_hook,
        'episode_cameras': episode_cameras,
        'with_right_shoulder': with_right_shoulder,
        'with_object_image_points': with_object_image_points,
        'success_profile': success_profile,
    }
    exterior_order = random.Random(seed).sample(list(ShoulderSide), 2)
    if episode_sets is not None:
        sets = _episode_sets(episode_sets, defaults, exterior_order)
    else:
        pins = None if episode_paths is None else _pins(episode_paths, 'episode_paths')
        sets = [_episode_set(pins, exterior_order, **defaults)]
    cameras = _camera_keys(sets)
    hook_files = [episode_set.hook_file for episode_set in sets if episode_set.hook_file is not None]
    serve = _env_server(env_server, hook_files)
    adapter = MolmoAdapter(hook_files)
    proxy = RemoteEnvControlSystem(adapter, serve)
    embodiment = remote_embodiment(
        proxy, cameras, descriptor='remote.molmo_spaces.droid', static_meta=adapter.robot_model
    )
    privileged = {
        mapping.OBS_SIM_STATE: proxy.privileged[mapping.OBS_SIM_STATE],
        MOLMO_TASK_METRICS_SIGNAL: proxy.privileged[mapping.OBS_TASK_METRICS],
    }

    def listed(episode_set: _EpisodeSet) -> list[EnvTask]:
        selection = {
            mapping.SELECT_HORIZON_SEC: horizon_sec,
            mapping.WITH_RIGHT_SHOULDER: episode_set.settings[molmo_keys.WITH_RIGHT_SHOULDER],
            **(episode_set.hook_file.request() if episode_set.hook_file is not None else {}),
        }
        if episode_set.pins is not None:
            return _pinned_listing(proxy, episode_set.pins, selection)
        dimensions = spec(suite=suite, scene_dataset=scene_dataset, task_config=task_config, benchmark=benchmark)
        return proxy.tasks(spec(**dimensions, **{mapping.SELECT_EPISODES: episodes}, **selection))

    def tasks() -> list[Task]:
        if timeout is not None:
            logging.warning('--eval.timeout %ss replaces the benchmark horizon backstop', timeout)
        trials = []
        for episode_set in sets:
            for entry in listed(episode_set):
                params = entry.params
                deadline = timeout if timeout is not None else params[molmo_keys.TASK_HORIZON] + _TIMEOUT_MARGIN_SEC
                task = Task(instruction=entry.instruction, timeout_sec=deadline)
                scene = {**params, **episode_set.settings}
                trials += [
                    (task, {**scene, **({eval_keys.SEED: seed + t} if seed is not None else {})})
                    for t in range(trial_count)
                ]
        return number_trials(trials)

    return Eval(embodiment, tasks, privileged=privileged, done=proxy.done)


bench_v1 = benchmarks.override(suite='molmospaces-bench-v1')
bench_v2 = benchmarks.override(suite='molmospaces-bench-v2')

pick_v1 = bench_v1.override(task_config='FrankaPickDroidMiniBench')
first_episode = pick_v1.override(episodes=0)

# Demonstrations by a person on the pick mini benchmark: two minutes for each episode, not the benchmark horizon. It
# runs the episodes that the eval selects with no `episodes`, so it leaves out each episode that hides the start
# grasp site from the right shoulder camera. It drops the object image points sensor, so each step runs faster.
pick_mini_collect = bench_v2.override(
    scene_dataset='procthor-10k',
    task_config='FrankaPickDroidMiniBench',
    benchmark='FrankaPickDroidMiniBench_json_benchmark_20251231',
    horizon_sec=120.0,
    with_object_image_points=False,
)
