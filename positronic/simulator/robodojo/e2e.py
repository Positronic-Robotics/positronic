"""End-to-end check of the RoboDojo env server at the socket: the task list, a reset, an episode to the step limit, and
the arms and grippers that follow joint and grip commands.

It needs a host with an NVIDIA GPU, the driver and the CUDA 12 toolkit. The first run builds RoboDojo's environment
and fetches its assets (about 40 GB)::

    uv run --locked python -m positronic.simulator.robodojo.e2e --task stack_bowls --layout-set 0 --layout 0
"""

import argparse
import time
from typing import Any

import numpy as np

from positronic import keys
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter
from positronic.simulator.robodojo.launcher import serve_robodojo

# The tasks of the pinned RoboDojo: 42 base tasks and 12 ``_random`` variants.
_TASKS = 54
_FRAME_SHAPE = (480, 640, 3)
_ARM_JOINTS = 6
# The offset of the first joint of each arm in the joint pass, and how close the joint must come to its target.
_JOINT_OFFSET = 0.1  # rad
_JOINT_TOL = 0.02  # rad
# The actions that a joint or grip target gets to settle. RoboDojo reaches a target within one action.
_SETTLE_STEPS = 10
# How much more closed the gripper of each arm must measure after a close command than after an open command.
_GRIP_TRAVEL = 0.5


def _token(task: str, layout_set: int, layout: int) -> dict[str, Any]:
    return {
        robodojo_keys.TOKEN_TASK: task,
        robodojo_keys.TOKEN_LAYOUT_SET: layout_set,
        robodojo_keys.TOKEN_LAYOUT: layout,
    }


def _action(commands: dict[str, dict[str, Any]], grip: float) -> dict[str, Any]:
    """The wire action of both arms: each arm's command, and one grip target for both."""
    action: dict[str, Any] = {}
    for arm in robodojo_keys.ARMS:
        action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm)] = commands[arm]
        action[protocol.arm_channel(protocol.TARGET_GRIP, arm)] = grip
    return action


def _hold() -> dict[str, dict[str, Any]]:
    return {arm: {protocol.COMMAND_TYPE: protocol.HOLD} for arm in robodojo_keys.ARMS}


def _joints(obs: dict[str, Any], arm: str) -> np.ndarray:
    return np.asarray(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)])


def _grip(obs: dict[str, Any], arm: str) -> float:
    return float(obs[protocol.arm_channel(protocol.OBS_GRIP, arm)])


def _check_task_list(conn: EnvConnection, task: str) -> int:
    """Assert the server lists the benchmark and the task as the adapter reads them. Return the task's step limit."""
    records = conn.tasks({})
    assert len(records) == _TASKS, f'RoboDojo lists {len(records)} tasks, and the pin has {_TASKS}'
    (params,) = RobodojoAdapter(CAMERAS).task_params(conn.tasks({robodojo_keys.SELECT_TASK: task}))
    assert params[eval_keys.TASK] == task, f'{task} asked for, {params} answered'
    assert params[robodojo_keys.STEP_LIMIT] > 0, f'{task} has no step limit, so an episode has no end'
    return params[robodojo_keys.STEP_LIMIT]


def _check_reset(conn: EnvConnection, token: dict[str, Any]) -> dict[str, Any]:
    """Reset to ``token`` and assert the frame: three camera frames, six joints and a grip per arm, and the goal."""
    frame = conn.reset(token)
    obs = frame[protocol.FRAME_OBS]
    for camera in CAMERAS.values():
        shape = np.asarray(obs[camera]).shape
        assert shape == _FRAME_SHAPE, f'{camera} renders {shape}, not {_FRAME_SHAPE}'
    for arm in robodojo_keys.ARMS:
        assert _joints(obs, arm).shape == (_ARM_JOINTS,), f'the {arm} arm reports {_joints(obs, arm).shape} joints'
        assert 0.0 <= _grip(obs, arm) <= 1.0, f'the {arm} grip is {_grip(obs, arm)}, outside [0, 1]'
    goal = frame.get(protocol.FRAME_GOAL)
    assert isinstance(goal, str) and goal, f'the reset gives the goal {goal!r}'
    decoded = RobodojoAdapter(CAMERAS).observations(obs)
    for arm in robodojo_keys.ARMS:
        assert keys.arm_channel(keys.ROBOT_STATE, arm) in decoded, f'the adapter decodes no state of the {arm} arm'
    print(f'  reset: goal {goal!r}, control_dt {frame[protocol.FRAME_CONTROL_DT]} s')
    return obs


def _check_episode_end(conn: EnvConnection, token: dict[str, Any], step_limit: int) -> None:
    """Hold both arms with open grippers: the episode ends at the step limit, with no success and no fault."""
    _check_reset(conn, token)
    start = time.monotonic()
    steps, result = 0, {protocol.FRAME_DONE: False}
    while not result[protocol.FRAME_DONE] and steps < step_limit:
        result = conn.step(_action(_hold(), 0.0))
        steps += 1
    elapsed = time.monotonic() - start
    assert result[protocol.FRAME_DONE], f'no end after {step_limit} steps, the step limit'
    assert steps == step_limit, f'the episode ended at step {steps}, not at the step limit {step_limit}'
    assert not result[protocol.FRAME_SUCCESS], 'an episode that holds still succeeds'
    assert protocol.FRAME_FAULT not in result, f'the episode ends with the fault {result[protocol.FRAME_FAULT]!r}'
    print(f'  hold: done at step {steps}, {steps / elapsed:.1f} steps/s')


def _settle(conn: EnvConnection, commands: dict[str, dict[str, Any]], grip: float) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for _ in range(_SETTLE_STEPS):
        result = conn.step(_action(commands, grip))
        assert not result[protocol.FRAME_DONE], f'the episode ended in the command pass: {result}'
    return result[protocol.FRAME_OBS]


def _check_commands(conn: EnvConnection, token: dict[str, Any]) -> None:
    """Move the first joint of each arm, and close and open both grippers: the measured state follows each command."""
    start = _check_reset(conn, token)
    targets = {}
    for arm in robodojo_keys.ARMS:
        targets[arm] = _joints(start, arm).copy()
        targets[arm][0] += _JOINT_OFFSET
    joints = {
        arm: {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q} for arm, q in targets.items()
    }
    moved = _settle(conn, joints, 0.0)
    for arm in robodojo_keys.ARMS:
        error = float(np.abs(_joints(moved, arm) - targets[arm]).max())
        print(f'  {arm} arm: {error:.4f} rad from its joint target')
        assert error < _JOINT_TOL, f'the {arm} arm stops {error:.4f} rad from its joint target'
    closed = _settle(conn, joints, 1.0)
    opened = _settle(conn, joints, 0.0)
    for arm in robodojo_keys.ARMS:
        travel = _grip(closed, arm) - _grip(opened, arm)
        print(f'  {arm} grip: {_grip(closed, arm):.2f} closed, {_grip(opened, arm):.2f} open')
        assert travel > _GRIP_TRAVEL, f'the {arm} gripper closes by {travel:.2f} of its range, not by {_GRIP_TRAVEL}'


def run(task: str, layout_set: int, layout: int) -> None:
    token = _token(task, layout_set, layout)
    with serve_robodojo() as (host, port):
        conn = EnvConnection(host, port)
        try:
            step_limit = _check_task_list(conn, task)
            _check_episode_end(conn, token, step_limit)
            _check_commands(conn, token)
        finally:
            conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description='Check the RoboDojo env server end to end over the socket.')
    parser.add_argument('--task', default='stack_bowls')
    parser.add_argument('--layout-set', type=int, default=0)
    parser.add_argument('--layout', type=int, default=0)
    args = parser.parse_args()
    run(args.task, args.layout_set, args.layout)
    print('E2E PASSED')


if __name__ == '__main__':
    main()
