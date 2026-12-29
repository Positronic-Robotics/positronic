"""Drive both arms of the ABC env server over the socket: each reaches its Cartesian target, and a reset returns both.

Needs a working GL context::

    uv run --locked python -m positronic.simulator.amazon_abc.e2e --task put_plastic_bottles_in_bin
"""

import argparse
import sys

import numpy as np
from positronic_model_server import termination

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm import command as roboarm_command
from positronic.eval import keys as eval_keys
from positronic.simulator.amazon_abc import keys as abc_keys
from positronic.simulator.amazon_abc import mapping
from positronic.simulator.amazon_abc.adapter import CAMERAS, AbcAdapter
from positronic.simulator.amazon_abc.launcher import serve_abc
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.client import EnvConnection

_RISE = np.array([0.0, 0.0, 0.02])  # metres, straight up: clear of the table and inside both arms' reach
_SETTLE_STEPS = 24  # the joints are position-servoed, so a target is approached rather than jumped to
_ARRIVED_TOL = 0.008  # metres
_HELD_TOL = 0.008  # metres the arm nobody commanded may drift while its partner moves
_START_POSE_TOL = 0.001  # metres; a reset places the joints, it does not servo them


def _message(payload):
    return pimm.Message(payload)


def _observe(adapter: AbcAdapter, frame: dict) -> dict:
    return adapter.observations(frame[protocol.FRAME_OBS])


def _eef(obs: dict, arm: str) -> geom.Transform3D:
    return obs[keys.arm_channel(keys.ROBOT_STATE, arm)].ee_pose


def _drive(conn: EnvConnection, adapter: AbcAdapter, commands: dict) -> dict:
    action = adapter.action(commands)
    result: dict = {}
    for _ in range(_SETTLE_STEPS):
        result = conn.step(action)
        action = adapter.action(dict.fromkeys(commands))  # no new message: the adapter re-sends what it holds
    return _observe(adapter, result)


def _raise_one_arm(conn: EnvConnection, adapter: AbcAdapter, start: dict, arm: str) -> dict:
    partner = next(other for other in mapping.ARMS if other != arm)
    target = geom.Transform3D(_eef(start, arm).translation + _RISE, _eef(start, arm).rotation)
    obs = _drive(
        conn,
        adapter,
        {
            keys.arm_channel(keys.ROBOT_COMMAND, arm): _message(roboarm_command.CartesianPosition(target)),
            keys.arm_channel(keys.ROBOT_COMMAND, partner): None,
            keys.arm_channel(keys.TARGET_GRIP, arm): _message(1.0),
            keys.arm_channel(keys.TARGET_GRIP, partner): _message(0.0),
        },
    )
    reached = np.linalg.norm(_eef(obs, arm).translation - target.translation)
    drift = np.linalg.norm(_eef(obs, partner).translation - _eef(start, partner).translation)
    closed = obs[keys.arm_channel(keys.GRIP, arm)]
    opened = obs[keys.arm_channel(keys.GRIP, partner)]
    print(f'{arm}: reached {reached * 1000:.1f} mm, {partner} drifted {drift * 1000:.1f} mm')
    assert reached < _ARRIVED_TOL, f'{arm} stopped {reached * 1000:.1f} mm short of its target'
    assert drift < _HELD_TOL, f'{partner} moved {drift * 1000:.1f} mm while only {arm} was commanded'
    assert closed > 0.9, f'{arm} was asked to close and reports {closed:.3f}'
    assert opened < 0.1, f'{partner} was asked to open and reports {opened:.3f}'
    return obs


def _reset_to_start_pose(conn: EnvConnection, adapter: AbcAdapter, trial: dict, first_start: dict) -> None:
    obs = _observe(adapter, conn.reset(adapter.reset_token(trial), adapter.reset_draw(trial)))
    for arm in mapping.ARMS:
        offset = np.linalg.norm(_eef(obs, arm).translation - _eef(first_start, arm).translation)
        print(f'{arm}: {offset * 1000:.1f} mm from its first start pose after a second reset')
        assert offset < _START_POSE_TOL, f'{arm} starts the next episode {offset * 1000:.1f} mm from its start pose'


@termination.sigterm_calls(sys.exit)
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='put_plastic_bottles_in_bin')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--camera-height', type=int, default=260)
    parser.add_argument('--camera-width', type=int, default=416)
    parser.add_argument('--camera-view', type=mapping.CameraView, default=mapping.CameraView.ZED_X)
    args = parser.parse_args()

    adapter = AbcAdapter(CAMERAS)
    with serve_abc([args.task]) as (host, port):
        conn = EnvConnection(host, port)
        records = conn.tasks({mapping.SELECT_TASKS: args.task})
        params = adapter.task_params(records)
        assert [p[eval_keys.TASK] for p in params] == [args.task], params

        trial = {
            **params[0],
            eval_keys.SEED: args.seed,
            abc_keys.CAMERA_HEIGHT: args.camera_height,
            abc_keys.CAMERA_WIDTH: args.camera_width,
            abc_keys.CAMERA_VIEW: args.camera_view.value,
            abc_keys.EPISODE_STEPS: mapping.ABC_EVAL_STEPS,
        }
        frame = conn.reset(adapter.reset_token(trial), adapter.reset_draw(trial))
        assert frame[protocol.FRAME_META][mapping.META_TASK], 'the env reported no instruction'
        assert frame[protocol.FRAME_CONTROL_DT] > 0.0
        mounts = frame[protocol.FRAME_ROBOT_META][eval_keys.MOUNTS]
        assert set(mounts) == {keys.arm_signal(keys.JOINTS, arm) for arm in mapping.ARMS}
        assert all(len(mount) == 7 for mount in mounts.values()), mounts
        first_start = start = _observe(adapter, frame)
        for logical in CAMERAS:
            assert start[logical].array.shape == (args.camera_height, args.camera_width, 3), logical
        privileged = adapter.privileged(frame[protocol.FRAME_OBS])
        assert privileged[mapping.OBS_SIM_STATE].size > 0
        task_eval = privileged[mapping.OBS_TASK_EVAL]
        assert {'.reward', '.success'} <= set(task_eval), f'the task evaluator reported only {sorted(task_eval)}'
        print(f'reset: {frame[protocol.FRAME_META][mapping.META_TASK]!r} at {frame[protocol.FRAME_CONTROL_DT]}s')
        print(f'mounts: {mounts}')
        print(f'task metrics: {sorted(task_eval)}')

        for arm in mapping.ARMS:
            start = _raise_one_arm(conn, adapter, start, arm)
        _reset_to_start_pose(conn, adapter, trial, first_start)

        conn.close()
    print('ABC env server e2e passed')


if __name__ == '__main__':
    main()
