"""Compare RoboDojo's own eval with ``positronic eval run`` on one task, the same layouts and the same policy.

The policy is RoboDojo's ``demo_policy``: at each action, it sets every joint of both arms to zero and closes both
grippers. The native side runs RoboDojo's eval script with XPolicyLab's policy server of ``demo_policy``, and
``parity_native.py`` records each of its episodes. The Positronic side runs ``positronic eval run`` with
``DemoPolicy``, which sends the same command, on the layouts that the native eval ran.

For each layout, the check compares the stability of the layout, the verdict, the score, the count of actions and
the pose of each object at the end of the episode. It also compares the success rate and the score of the task over
the layouts that RoboDojo scores: the first ``--episodes`` layouts that RoboDojo does not find unstable.

It needs a host with an NVIDIA GPU and its driver, and the system ``ffmpeg``, to which the native eval streams its
videos. The first run builds RoboDojo's environment and fetches its assets (about 40 GB), and builds a venv of
XPolicyLab for the policy server. The native eval writes its results under ``eval_result`` in the RoboDojo checkout::

    uv run --locked python -m positronic.simulator.robodojo.tests.parity --task align_blocks --episodes 5 \
        --work parity-work
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
import pos3
from eval_vocabulary.episode import ROBODOJO_LAYOUT, ROBODOJO_LAYOUT_ATTEMPTS, ROBODOJO_PROCESS_SCORE_MAX

from pimm.time import EMITTED_WORLD
from positronic import keys
from positronic.dataset.local_dataset import LocalDataset
from positronic.drivers.roboarm import command as roboarm_command
from positronic.eval import keys as eval_keys
from positronic.policy.base import At, Capabilities, Policy, PolicyGenerator, Runtime, Step
from positronic.policy.keys import OBS
from positronic.simulator.env_server.launcher import PYTHONPATH_ENV, ensure_venv, serve_subprocess, uv_pip_install
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo import launcher
from positronic.simulator.robodojo.tests import parity_record

# The joints of each X5 arm, as ``demo_policy`` sets them.
_ARM_JOINTS = 6


class DemoPolicy(Policy):
    """RoboDojo's ``demo_policy``: every joint of each arm goes to zero, and each gripper closes, at each action."""

    def __init__(self, period_sec: float = 0.04):
        self._period_ns = round(period_sec * 1e9)

    def run(self, runtime: Runtime, capabilities: Capabilities) -> PolicyGenerator:
        commands: dict[str, Any] = {}
        for arm in robodojo_keys.ARMS:
            commands[keys.arm_channel(keys.ROBOT_COMMAND, arm)] = roboarm_command.JointPosition(np.zeros(_ARM_JOINTS))
            commands[keys.arm_channel(keys.TARGET_GRIP, arm)] = 1.0
        obs = yield
        while True:
            obs = yield Step(commands, At(obs[OBS.TIME_NS] + self._period_ns))


demo_policy = cfn.Config(DemoPolicy)


@dataclass(frozen=True)
class EpisodeResult:
    """One episode of a layout, as one side ran it. A layout unstable at the reset has no actions and no poses.

    ``unstable`` is true when RoboDojo found the layout unstable at least once, also when a later attempt passed.
    """

    layout: int
    unstable: bool
    success: bool = False
    actions: int | None = None
    # RoboDojo's score of the episode: 1 for a success, and the process score / 100 for a failure.
    score: float | None = None
    object_pose: Mapping[str, np.ndarray] = field(default_factory=dict)


def scored(episodes: list[EpisodeResult], count: int) -> list[EpisodeResult]:
    """The episodes that RoboDojo scores: the first ``count`` layouts that it does not find unstable."""
    return sorted((e for e in episodes if not e.unstable), key=lambda e: e.layout)[:count]


# The name of RoboDojo's reference policy in XPolicyLab, and the action type it sends.
_NATIVE_POLICY = 'demo_policy'
_NATIVE_ACTION_TYPE = 'joint'
# XPolicyLab's submodule of the RoboDojo checkout.
_XPOLICYLAB = 'XPolicyLab'


def _policy_python(xpolicylab: Path) -> Path:
    """The interpreter of XPolicyLab's policy server. RoboDojo pins an older ``websockets`` than the server needs."""
    venv = xpolicylab / '.venv'
    python = ensure_venv(venv, '3.11')
    uv_pip_install(venv, ['-r', str(xpolicylab / 'pyproject.toml')])
    return python


def _policy_server(xpolicylab: Path, task: str, layout_set: int) -> AbstractContextManager[tuple[str, int]]:
    """XPolicyLab's policy server of ``demo_policy``, as XPolicyLab's own eval script starts it."""
    python = _policy_python(xpolicylab)
    deploy = xpolicylab / 'policy' / _NATIVE_POLICY / 'deploy.yml'

    def spawn(host: str, port: int) -> subprocess.Popen:
        overrides = {
            'port': port,
            'host': host,
            'bench_name': 'RoboDojo',
            'task_name': task,
            'ckpt_name': 'none',
            'env_cfg_type': robodojo_keys.EVAL_CONFIG,
            'seed': layout_set,
            'policy_name': _NATIVE_POLICY,
            'action_type': _NATIVE_ACTION_TYPE,
        }
        command = [str(python), str(xpolicylab / 'setup_policy_server.py'), '--config_path', str(deploy)]
        command += ['--overrides', *(f'{name}={value}' for name, value in overrides.items())]
        python_path = os.pathsep.join((str(xpolicylab.parent), str(xpolicylab)))
        return subprocess.Popen(command, cwd=str(xpolicylab.parent), env={**os.environ, PYTHONPATH_ENV: python_path})

    return serve_subprocess(spawn, 'localhost')


def read_native(record: Path, result: Path) -> list[EpisodeResult]:
    """The episodes of the native eval: its record, and the score of each episode in the eval's own result file."""
    scores = {int(d['layout_id']): float(d['score']) for d in json.loads(result.read_text())['details'].values()}
    episodes = []
    for line in record.read_text().splitlines():
        episode = json.loads(line)
        layout = episode[parity_record.LAYOUT]
        if episode[parity_record.UNSTABLE]:
            episodes.append(EpisodeResult(layout, unstable=True, actions=episode.get(parity_record.ACTIONS)))
            continue
        episodes.append(
            EpisodeResult(
                layout,
                unstable=False,
                success=episode[parity_record.SUCCESS],
                actions=episode[parity_record.ACTIONS],
                score=scores[layout],
                object_pose={k: np.asarray(v) for k, v in episode[parity_record.OBJECT_POSE].items()},
            )
        )
    return episodes


def run_native(task: str, layout_set: int, episodes: int, work: Path) -> list[EpisodeResult]:
    """Run RoboDojo's own eval of ``episodes`` episodes of ``task`` on ``layout_set`` with ``demo_policy``."""
    python = launcher.ensure_robodojo()
    src = launcher.ROBODOJO_SRC
    subprocess.run(['git', '-C', str(src), 'submodule', 'update', '--init', '--force', _XPOLICYLAB], check=True)
    # The eval names its result directory after the policy, the config, the layout set and this text.
    additional_info = 'positronic_parity'
    run_id = f'{task}_{layout_set}_{time.strftime("%Y%m%d_%H%M%S")}'
    record = work.absolute() / 'native.jsonl'
    # The Kit extensions that RoboDojo's eval script enables.
    kit_args = '--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera'
    # RoboDojo's eval script reads its count of episodes, and its run id, from these.
    eval_num_env, run_id_env = 'EVAL_NUM', 'ROBODOJO_RUN_ID'
    env = launcher.robodojo_process_env([Path(__file__).parent, Path(__file__).parents[1]])
    # XPolicyLab follows the RoboDojo checkout, as in RoboDojo's eval script: each has a ``utils`` package.
    python_path = os.pathsep.join((env[PYTHONPATH_ENV], str(src / _XPOLICYLAB)))
    env.update({
        PYTHONPATH_ENV: python_path,
        eval_num_env: str(episodes),
        run_id_env: run_id,
        parity_record.RECORD_ENV: str(record),
    })
    with _policy_server(src / _XPOLICYLAB, task, layout_set) as (host, port):
        command = [str(python), '-u', str(Path(__file__).parent / 'parity_native.py')]
        command += ['--task_name', task, '--env_cfg_type', robodojo_keys.EVAL_CONFIG, '--num_envs', '1']
        command += ['--enable_cameras', '--kit_args', kit_args, '--device_id', '0', '--policy_name', _NATIVE_POLICY]
        command += ['--port', str(port), '--protocol', 'ws', '--policy_server_url', f'ws://{host}:{port}']
        command += ['--additional_info', additional_info, '--seed', str(layout_set), '--host', host, '--headless']
        subprocess.run(command, cwd=str(src), env=env, check=True)
    results = src / 'eval_result' / 'RoboDojo' / task / _NATIVE_POLICY
    (result,) = results.glob(f'*/{layout_set}_{additional_info}/{run_id}/_result.json')
    return read_native(record, result)


def _last(signal: Any) -> Any:
    value, _ = signal[len(signal) - 1]
    return value


def _actions(signal: Any, control_dt: float) -> int:
    """The count of actions in an episode of ``signal``, which the env emits at the reset and at each step: the time
    from its first emission to its last, in actions."""
    (_, start), (_, end) = signal[0], signal[len(signal) - 1]
    return round((end[EMITTED_WORLD] - start[EMITTED_WORLD]) / 1e9 / control_dt)


def read_positronic(dataset: Path) -> list[EpisodeResult]:
    """The episodes that a RoboDojo eval recorded under ``dataset``."""
    # The signal of each object's pose: the privileged signal and the object's name.
    pose_prefix = f'{robodojo_keys.OBJECT_POSE}.'
    episodes, unstable = [], set()
    for episode in LocalDataset(dataset):
        static, signals = episode.static, episode.signals
        layout = int(static[ROBODOJO_LAYOUT])
        # RoboDojo's own eval gives an unstable layout no second attempt, so each episode of the layout says the same.
        first_unstable = static[ROBODOJO_LAYOUT_ATTEMPTS] > 1
        if first_unstable or static.get(eval_keys.FAULT) == robodojo_keys.FAULT_UNSTABLE_LAYOUT:
            unstable.add(layout)
            continue
        success = bool(static.get(eval_keys.SUCCESS, False))
        process_score = float(_last(signals[robodojo_keys.PROCESS_SCORE]))
        episodes.append(
            EpisodeResult(
                layout,
                unstable=False,
                success=success,
                actions=_actions(signals[robodojo_keys.PROCESS_SCORE], float(static[robodojo_keys.CONTROL_DT])),
                score=1.0 if success else process_score / ROBODOJO_PROCESS_SCORE_MAX,
                object_pose={
                    f'.{name.removeprefix(pose_prefix)}': np.asarray(_last(signal))
                    for name, signal in signals.items()
                    if name.startswith(pose_prefix)
                },
            )
        )
    episodes += [EpisodeResult(layout, unstable=True) for layout in unstable]
    return sorted(episodes, key=lambda e: e.layout)


def run_positronic(task: str, layout_set: int, layouts: int, output_dir: Path) -> list[EpisodeResult]:
    """Run ``positronic eval run`` on the first ``layouts`` layouts of ``task`` in ``layout_set`` with
    ``DemoPolicy``."""
    command = [str(Path(sys.executable).parent / 'positronic'), 'eval', 'run', '--eval=.sim.robodojo.benchmark']
    command += [f'--eval.task={task}', f'--eval.layout_set={layout_set}', f'--eval.trial_count={layouts}']
    # RoboDojo's own eval seeds each episode with the number of its layout.
    command += ['--eval.seed=0']
    # ``python -m`` runs this module as ``__main__``; the spec keeps its import name.
    command += [f'--policy=@{__spec__.name}.demo_policy', f'--output_dir={output_dir}']
    subprocess.run(command, check=True)
    with pos3.mirror():
        return read_positronic(output_dir)


def _pose_error(native: Mapping[str, np.ndarray], ours: Mapping[str, np.ndarray]) -> tuple[float, float]:
    """The largest distance in metres, and the largest angle in radians, between the poses of one object."""
    position = max((float(np.linalg.norm(native[k][:3] - ours[k][:3])) for k in native), default=0.0)
    # The angle between two unit quaternions [qw, qx, qy, qz].
    dots = [abs(float(np.dot(native[k][3:7], ours[k][3:7]))) for k in native]
    angle = max((2.0 * math.acos(min(dot, 1.0)) for dot in dots), default=0.0)
    return position, angle


def compare(
    native: list[EpisodeResult], ours: list[EpisodeResult], count: int, position_tol: float, angle_tol: float
) -> Iterator[str]:
    """Each difference between the two sides, as a line of text."""
    by_layout = {e.layout: e for e in ours}
    # A sweep leaves out a layout that is unstable each time.
    if missing := sorted({e.layout for e in native if not e.unstable} - by_layout.keys()):
        yield f'positronic ran no episode of the layouts {missing}'
    for n in native:
        if (p := by_layout.get(n.layout)) is None:
            continue
        if n.unstable != p.unstable:
            yield f'layout {n.layout}: unstable is {n.unstable} natively and {p.unstable} in positronic'
            continue
        if n.unstable:
            continue
        if n.success != p.success:
            yield f'layout {n.layout}: success is {n.success} natively and {p.success} in positronic'
        if n.actions != p.actions:
            yield f'layout {n.layout}: actions is {n.actions} natively and {p.actions} in positronic'
        if n.score is None or p.score is None or not math.isclose(n.score, p.score, abs_tol=1e-6):
            yield f'layout {n.layout}: the score is {n.score} natively and {p.score} in positronic'
        if n.object_pose.keys() != p.object_pose.keys():
            yield f'layout {n.layout}: objects {sorted(n.object_pose)} natively, {sorted(p.object_pose)} in positronic'
            continue
        position, angle = _pose_error(n.object_pose, p.object_pose)
        if position > position_tol or angle > angle_tol:
            yield f'layout {n.layout}: an object ends {position:.4f} m and {angle:.4f} rad from its native pose'
    native_scored, ours_scored = scored(native, count), scored(ours, count)
    if [e.layout for e in native_scored] != [e.layout for e in ours_scored]:
        yield f'scored layouts: {[e.layout for e in native_scored]} natively, {[e.layout for e in ours_scored]} in ours'


def _summary(episodes: list[EpisodeResult], count: int) -> str:
    chosen = scored(episodes, count)
    if not chosen:
        return 'no scored episode'
    success_rate = sum(e.success for e in chosen) / len(chosen)
    score = 100.0 * sum(e.score or 0.0 for e in chosen) / len(chosen)
    unstable = sum(e.unstable for e in episodes)
    return f'{len(chosen)} scored, {unstable} unstable, success rate {success_rate:.3f}, score {score:.2f}'


def _table(native: list[EpisodeResult], ours: list[EpisodeResult]) -> Iterator[str]:
    by_layout = {e.layout: e for e in ours}
    yield 'layout | native: unstable success actions score | positronic: unstable success actions score | pose error'
    for n in native:
        p = by_layout.get(n.layout)
        error = ''
        if p is not None and n.object_pose and n.object_pose.keys() == p.object_pose.keys():
            position, angle = _pose_error(n.object_pose, p.object_pose)
            error = f'{position:.5f} m {angle:.5f} rad'
        row = f'{n.unstable} {n.success} {n.actions} {n.score}'
        theirs = 'none' if p is None else f'{p.unstable} {p.success} {p.actions} {p.score}'
        yield f'{n.layout} | {row} | {theirs} | {error}'


def main() -> None:
    parser = argparse.ArgumentParser(description='Compare RoboDojo own eval with positronic eval run on one task.')
    parser.add_argument('--task', required=True)
    parser.add_argument('--layout-set', type=int, default=0)
    parser.add_argument('--episodes', type=int, default=5, help='the episodes that RoboDojo scores')
    parser.add_argument('--work', type=Path, required=True, help='a new directory for the record and the dataset')
    parser.add_argument('--position-tol', type=float, default=0.01, help='metres')
    parser.add_argument('--angle-tol', type=float, default=0.05, help='radians')
    args = parser.parse_args()
    args.work.mkdir(parents=True)
    native = run_native(args.task, args.layout_set, args.episodes, args.work)
    layouts = max(e.layout for e in native) + 1
    ours = run_positronic(args.task, args.layout_set, layouts, args.work / 'dataset')
    print('\n'.join(_table(native, ours)))
    print(f'native: {_summary(native, args.episodes)}')
    print(f'positronic: {_summary(ours, args.episodes)}')
    differences = list(compare(native, ours, args.episodes, args.position_tol, args.angle_tol))
    if differences:
        print('PARITY FAILED')
        print('\n'.join(differences))
        sys.exit(1)
    print(f'PARITY PASSED: {args.task}, layout set {args.layout_set}, layouts 0 to {layouts - 1}')


if __name__ == '__main__':
    main()
