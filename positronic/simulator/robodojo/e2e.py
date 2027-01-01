"""End-to-end check of the RoboDojo env server at the socket: the task list, a reset with its privileged fields, an
episode to the step limit, the arms and grippers that follow joint and grip commands, and the grippers that follow
pose commands through the adapter.

It needs a host with an NVIDIA GPU and its driver. The first run builds RoboDojo's environment and fetches its assets
(about 40 GB)::

    uv run --locked python -m positronic.simulator.robodojo.e2e --task stack_bowls --layout-set 0 --layout 0
"""

import argparse
import time
from typing import Any

import numpy as np
from eval_vocabulary.episode import ROBODOJO_MAX_LAYOUT_ATTEMPTS, ROBODOJO_PROCESS_SCORE_MAX

import pimm
from positronic import geom, keys
from positronic.drivers.roboarm import command as roboarm_command
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.client import EnvConnection
from positronic.simulator.robodojo import keys as robodojo_keys
from positronic.simulator.robodojo.adapter import CAMERAS, RobodojoAdapter
from positronic.simulator.robodojo.launcher import serve_robodojo


def _action(commands: dict[str, dict[str, Any]], grip: float) -> dict[str, Any]:
    """The wire action of both arms: each arm's command, and one grip target for both."""
    action: dict[str, Any] = {}
    for arm in robodojo_keys.ARMS:
        action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm)] = commands[arm]
        action[protocol.arm_channel(protocol.TARGET_GRIP, arm)] = grip
    return action


def _joints(obs: dict[str, Any], arm: str) -> np.ndarray:
    return protocol.ArmObs.decode(obs, arm).joint_pos


def _grip(obs: dict[str, Any], arm: str) -> float:
    return protocol.ArmObs.decode(obs, arm).grip


def _check_task_list(conn: EnvConnection, task: str) -> int:
    """Assert the server lists the benchmark and the task as the adapter reads them. Return the task's step limit."""
    # The tasks of the pinned RoboDojo: 42 base tasks and 12 ``_random`` variants.
    pinned_tasks = 54
    records = conn.tasks({})
    assert len(records) == pinned_tasks, f'RoboDojo lists {len(records)} tasks, and the pin has {pinned_tasks}'
    (params,) = RobodojoAdapter(CAMERAS).task_params(conn.tasks({robodojo_keys.SELECT_TASK: task}))
    assert params[eval_keys.TASK] == task, f'{task} asked for, {params} answered'
    assert params[robodojo_keys.STEP_LIMIT] > 0, f'{task} has no step limit, so an episode has no end'
    return params[robodojo_keys.STEP_LIMIT]


def _check_privileged(obs: dict[str, Any]) -> None:
    """Assert the privileged fields of a reset frame: a pose per object, the check counters, and the process score."""
    poses = obs[robodojo_keys.OBJECT_POSE]
    assert poses, 'the reset gives no object pose'
    for name, pose in poses.items():
        assert np.asarray(pose).shape == (7,) and np.isfinite(pose).all(), f'the object {name} has the pose {pose}'
    counters = {
        f'.{name}'
        for name in (robodojo_keys.CHECKS_LEFT, robodojo_keys.CHECKS_TRIGGER_LEFT, robodojo_keys.CHECKS_FINAL_LEFT)
    }
    checks = obs[robodojo_keys.CHECKS]
    assert counters <= checks.keys(), f'the reset gives the check counters {sorted(checks)}'
    score = float(obs[robodojo_keys.PROCESS_SCORE])
    assert 0.0 <= score <= ROBODOJO_PROCESS_SCORE_MAX, f'the process score is {score}, outside [0, 100]'
    print(f'  privileged: {len(poses)} object poses, checks {dict(checks)}, process score {score}')


def _commanded_grip(obs: dict[str, Any], arm: str) -> float:
    return float(obs[robodojo_keys.COMMANDED_GRIP][f'.{arm}'])


def _check_reset(conn: EnvConnection, token: dict[str, Any], draw: dict[str, Any]) -> dict[str, Any]:
    """Reset to ``draw`` in the scene ``token`` and assert the frame: three camera frames, six joints and a grip per
    arm, open grippers, the goal, a mount per arm, and the privileged fields."""
    frame_shape, arm_joints = (480, 640, 3), 6
    frame = conn.reset(token, draw)
    obs = frame[protocol.FRAME_OBS]
    for camera in CAMERAS.values():
        shape = np.asarray(obs[camera]).shape
        assert shape == frame_shape, f'{camera} renders {shape}, not {frame_shape}'
    for arm in robodojo_keys.ARMS:
        assert _joints(obs, arm).shape == (arm_joints,), f'the {arm} arm reports {_joints(obs, arm).shape} joints'
        assert 0.0 <= _grip(obs, arm) <= 1.0, f'the {arm} grip is {_grip(obs, arm)}, outside [0, 1]'
    goal = frame.get(protocol.FRAME_GOAL)
    assert isinstance(goal, str) and goal, f'the reset gives the goal {goal!r}'
    decoded = RobodojoAdapter(CAMERAS).observations(obs)
    for arm in robodojo_keys.ARMS:
        assert keys.arm_channel(keys.ROBOT_STATE, arm) in decoded, f'the adapter decodes no state of the {arm} arm'
    mounts = frame[protocol.FRAME_ROBOT_META][eval_keys.MOUNTS]
    signals = {keys.arm_channel(keys.ROBOT_STATE, arm) + keys.JOINTS_SUFFIX for arm in robodojo_keys.ARMS}
    assert mounts.keys() == signals, f'the reset gives the mounts {sorted(mounts)}'
    for signal, mount in mounts.items():
        assert np.asarray(mount).shape == (7,) and np.isfinite(mount).all(), f'{signal} has the mount {mount}'
    _check_privileged(obs)
    for arm in robodojo_keys.ARMS:
        assert np.isclose(_commanded_grip(obs, arm), 1.0), f'the {arm} gripper starts with a command to close'
    print(f'  reset: goal {goal!r}, control_dt {frame[protocol.FRAME_CONTROL_DT]} s, mounts {mounts}')
    return obs


def _hold() -> dict[str, dict[str, Any]]:
    return {arm: {protocol.COMMAND_TYPE: protocol.HOLD} for arm in robodojo_keys.ARMS}


def _check_episode_end(conn: EnvConnection, token: dict[str, Any], draw: dict[str, Any], step_limit: int) -> None:
    """Hold both arms with open grippers: the episode ends at the step limit, with no success and no fault."""
    _check_reset(conn, token, draw)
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
    # The actions that a joint or grip target gets to settle. RoboDojo reaches a target within one action.
    settle_steps = 10
    result: dict[str, Any] = {}
    for _ in range(settle_steps):
        result = conn.step(_action(commands, grip))
        assert not result[protocol.FRAME_DONE], f'the episode ended in the command pass: {result}'
    return result[protocol.FRAME_OBS]


def _check_commands(conn: EnvConnection, token: dict[str, Any], draw: dict[str, Any]) -> None:
    """Move the first joint of each arm, and close and open both grippers: the measured state follows each command."""
    # The offset of the first joint of each arm in the joint pass, and how close the joint must come to its target.
    joint_offset = 0.1  # rad
    joint_tol = 0.02  # rad
    # How much more closed the gripper of each arm must measure after a close command than after an open command.
    grip_travel = 0.5
    start = _check_reset(conn, token, draw)
    targets = {}
    for arm in robodojo_keys.ARMS:
        targets[arm] = _joints(start, arm).copy()
        targets[arm][0] += joint_offset
    joints = {
        arm: {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q} for arm, q in targets.items()
    }
    moved = _settle(conn, joints, 0.0)
    for arm in robodojo_keys.ARMS:
        error = float(np.abs(_joints(moved, arm) - targets[arm]).max())
        print(f'  {arm} arm: {error:.4f} rad from its joint target')
        assert error < joint_tol, f'the {arm} arm stops {error:.4f} rad from its joint target'
    closed = _settle(conn, joints, 1.0)
    opened = _settle(conn, joints, 0.0)
    for arm in robodojo_keys.ARMS:
        travel = _grip(closed, arm) - _grip(opened, arm)
        print(f'  {arm} grip: {_grip(closed, arm):.2f} closed, {_grip(opened, arm):.2f} open')
        assert travel > grip_travel, f'the {arm} gripper closes by {travel:.2f} of its range, not by {grip_travel}'
        # RoboDojo reports its gripper command with 1 for open, so a grip of 1 is a command of 0.
        commands = (_commanded_grip(closed, arm), _commanded_grip(opened, arm))
        assert np.allclose(commands, (0.0, 1.0)), f'the {arm} gripper commands are {commands}, not (0, 1)'


def _check_pose_commands(conn: EnvConnection, token: dict[str, Any], draw: dict[str, Any]) -> None:
    """Move the gripper of each arm up through the adapter: the pose that the adapter measures at the gripper follows
    each pose command."""
    # How far each gripper moves up, and how close it must come to its target.
    lift = 0.03  # m
    position_tol = 0.005  # m
    rotation_tol = 0.05  # rad
    adapter = RobodojoAdapter(CAMERAS)
    start = adapter.observations(_check_reset(conn, token, draw))
    targets, messages = {}, {}
    for arm in robodojo_keys.ARMS:
        ee_pose = start[keys.arm_channel(keys.ROBOT_STATE, arm)].ee_pose
        targets[arm] = geom.Transform3D(ee_pose.translation + [0.0, 0.0, lift], ee_pose.rotation)
        messages[keys.arm_channel(keys.ROBOT_COMMAND, arm)] = pimm.Message(
            roboarm_command.CartesianPosition(targets[arm])
        )
    wire = adapter.action(messages)
    commands = {arm: wire[keys.arm_channel(keys.ROBOT_COMMAND, arm)] for arm in robodojo_keys.ARMS}
    moved = adapter.observations(_settle(conn, commands, 0.0))
    for arm in robodojo_keys.ARMS:
        reached = moved[keys.arm_channel(keys.ROBOT_STATE, arm)].ee_pose
        position = float(np.linalg.norm(reached.translation - targets[arm].translation))
        rotation = float(np.linalg.norm((reached.rotation.inv * targets[arm].rotation).as_rotvec))
        print(f'  {arm} gripper: {position:.4f} m and {rotation:.4f} rad from its pose target')
        assert position < position_tol, f'the {arm} gripper stops {position:.4f} m from its pose target'
        assert rotation < rotation_tol, f'the {arm} gripper stops {rotation:.4f} rad from its pose target'


def run(task: str, layout_set: int, layout: int) -> None:
    token = {robodojo_keys.TOKEN_TASK: task, robodojo_keys.TOKEN_LAYOUT_SET: layout_set}
    # RoboDojo's own seed of an episode is the number of its layout.
    draw = {
        robodojo_keys.DRAW_LAYOUT: layout,
        robodojo_keys.DRAW_SEED: layout,
        robodojo_keys.DRAW_ATTEMPT: 1,
        robodojo_keys.DRAW_MAX_ATTEMPTS: ROBODOJO_MAX_LAYOUT_ATTEMPTS,
    }
    with serve_robodojo() as (host, port):
        conn = EnvConnection(host, port)
        try:
            step_limit = _check_task_list(conn, task)
            _check_episode_end(conn, token, draw, step_limit)
            _check_commands(conn, token, draw)
            _check_pose_commands(conn, token, draw)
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
