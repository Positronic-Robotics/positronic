"""On-box checks of the ARX X5 arms of ``RobodojoEnv``: the measured frame, the bundled model, the arm mounts and the
pose commands.

It builds the real env in RoboDojo's own interpreter and drives it with no socket. positronic's suite cannot import
Isaac Lab. It prints one line per check, and ``ALL CHECKS PASSED`` only when every check passes.

Run it on a GPU host after ``launcher.ensure_robodojo`` builds RoboDojo's environment. AppLauncher flags apply::

    cd ~/.cache/positronic/robodojo/src
    PYTHONPATH=<positronic>/positronic/simulator/env_server:. OMNI_KIT_ACCEPT_EULA=YES \\
        .venv/bin/python <positronic>/positronic/simulator/robodojo/x5_validate.py --headless
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

# ``serve`` starts the Isaac app, so it comes before every other import that needs the app.
import serve  # isort: skip
import keys
import numpy as np
import protocol
from robodojo_env import RobodojoEnv
from scipy.spatial.transform import Rotation

_TOKEN = {keys.TOKEN_TASK: 'stack_bowls', keys.TOKEN_LAYOUT_SET: 0, keys.TOKEN_LAYOUT: 0}


def _reset(env: RobodojoEnv) -> dict[str, Any]:
    (slot,) = env.reset(_TOKEN)[protocol.SLOTS]
    return slot[protocol.FRAME_OBS]


# The actions that a target gets to settle. RoboDojo reaches a target within one action.
_SETTLE_STEPS = 10


def _action(commands: dict[str, dict[str, Any]], grip: float = 0.0) -> dict[str, Any]:
    action: dict[str, Any] = {}
    for arm, command in commands.items():
        action[protocol.arm_channel(protocol.ROBOT_COMMAND, arm)] = command
        action[protocol.arm_channel(protocol.TARGET_GRIP, arm)] = grip
    return action


def _hold() -> dict[str, dict[str, Any]]:
    return {arm: {protocol.COMMAND_TYPE: protocol.HOLD} for arm in keys.ARMS}


def _step(env: RobodojoEnv, action: dict[str, Any], steps: int = 1) -> dict[str, Any]:
    slot: dict[str, Any] = {}
    for _ in range(steps):
        (slot,) = env.step({0: action})[protocol.SLOTS]
        assert not slot[protocol.FRAME_DONE], f'the episode ended in a check: {slot}'
    return slot[protocol.FRAME_OBS]


def _pose(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """A 4x4 pose."""
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, position
    return pose


def _flange(obs: dict[str, Any], arm: str) -> np.ndarray:
    """Link 6 of ``arm`` as the env reports it."""
    position = obs[protocol.arm_channel(protocol.OBS_EEF_POS, arm)]
    quat = obs[protocol.arm_channel(protocol.OBS_EEF_QUAT, arm)]
    return _pose(np.asarray(position, dtype=np.float64), Rotation.from_quat(quat, scalar_first=True).as_matrix())


def _bodies(env: RobodojoEnv, arm: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Each body of ``arm`` in the env frame, and each of its joints, as the env has them."""
    manager = env._native.robot_manager
    robot = next(robot for name, robot in env._arms() if name == arm)
    articulation = manager.robot_key[manager.robot_list.index(robot)]
    data, origin = articulation.data, manager.scene.env_origins[0].cpu().numpy()
    bodies = {}
    for index, name in enumerate(articulation.body_names):
        vector = np.asarray(data.body_link_pose_w[0, index].cpu(), dtype=np.float64)
        bodies[name] = _pose(vector[:3] - origin, Rotation.from_quat(vector[3:7], scalar_first=True).as_matrix())
    joints = dict(zip(articulation.joint_names, np.asarray(data.joint_pos[0].cpu(), dtype=np.float64), strict=True))
    return bodies, joints


def _pose_error(pose: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """The distance from ``pose`` to ``target``, in metres and in radians."""
    rotation = Rotation.from_matrix(target[:3, :3].T @ pose[:3, :3]).magnitude()
    return float(np.linalg.norm(pose[:3, 3] - target[:3, 3])), float(rotation)


def _check_flange_pose(env: RobodojoEnv) -> None:
    """Each arm reports the pose of its body ``link6``, in the env frame."""
    _reset(env)
    obs = _step(env, _action(_hold()), _SETTLE_STEPS)
    for arm in keys.ARMS:
        bodies, _ = _bodies(env, arm)
        position, rotation = _pose_error(_flange(obs, arm), bodies['link6'])
        assert position < 1e-5 and rotation < 1e-4, f'the {arm} arm reports link 6 {position} m, {rotation} rad off'
    print('  flange pose: OK (each arm reports its link6 body in the env frame)')


def _joints(obs: dict[str, Any], arm: str) -> np.ndarray:
    return np.asarray(obs[protocol.arm_channel(protocol.OBS_JOINT_POS, arm)], dtype=np.float64)


_MODEL = Path(__file__).resolve().parents[2] / 'assets' / 'arx_x5' / 'X5A.urdf'


def _child(element: ET.Element, tag: str) -> ET.Element:
    child = element.find(tag)
    assert child is not None, f'{_MODEL} has a {element.tag} with no {tag}'
    return child


def _attribute(element: ET.Element, name: str) -> str:
    value = element.get(name)
    assert value is not None, f'{_MODEL} has a {element.tag} with no {name}'
    return value


def _vector(element: ET.Element, name: str) -> np.ndarray:
    return np.array(_attribute(element, name).split(), dtype=np.float64)


def _root_link(model: ET.Element) -> str:
    return _attribute(_child(model, 'link'), 'name')


def _model_poses(bodies: dict[str, np.ndarray], joints: dict[str, float]) -> dict[str, np.ndarray]:
    """Each link of the bundled X5 URDF at ``joints``, with its root link where the env has that body."""
    model = ET.parse(_MODEL).getroot()
    root = _root_link(model)
    poses = {root: bodies[root]}
    pending = list(model.iter('joint'))
    while pending:
        joint = next(j for j in pending if _attribute(_child(j, 'parent'), 'link') in poses)
        pending.remove(joint)
        origin = _child(joint, 'origin')
        offset = _pose(_vector(origin, 'xyz'), Rotation.from_euler('xyz', _vector(origin, 'rpy')).as_matrix())
        kind = _attribute(joint, 'type')
        if kind != 'fixed':
            motion = _vector(_child(joint, 'axis'), 'xyz') * joints[_attribute(joint, 'name')]
            slide = kind == 'prismatic'
            offset = offset @ (
                _pose(motion, np.eye(3)) if slide else _pose(np.zeros(3), Rotation.from_rotvec(motion).as_matrix())
            )
        poses[_attribute(_child(joint, 'child'), 'link')] = poses[_attribute(_child(joint, 'parent'), 'link')] @ offset
    return poses


def _check_model(env: RobodojoEnv) -> None:
    """The bundled X5 URDF puts each body of each arm where the env does, at the start pose and after a joint move."""
    # How far each body of the bundled model may be from the same body in the env.
    position_tol = 1e-3  # m
    rotation_tol = 1e-2  # rad
    obs = _reset(env)
    worst = (0.0, 0.0)
    for offset in (0.0, 0.3):
        targets = {arm: _joints(obs, arm) + offset * np.array([1.0, 1.0, -1.0, 1.0, -1.0, 1.0]) for arm in keys.ARMS}
        commands = {
            arm: {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q}
            for arm, q in targets.items()
        }
        _step(env, _action(commands, grip=0.5), _SETTLE_STEPS)
        for arm in keys.ARMS:
            bodies, joints = _bodies(env, arm)
            model = _model_poses(bodies, joints)
            for link in sorted(model.keys() & bodies.keys()):
                position, rotation = _pose_error(model[link], bodies[link])
                assert position < position_tol and rotation < rotation_tol, (
                    f'the {arm} {link} of the bundled model is {position} m, {rotation} rad from the env'
                )
                worst = (max(worst[0], position), max(worst[1], rotation))
    print(f'  model: OK (each body of the bundled URDF within {worst[0]:.1e} m and {worst[1]:.1e} rad of the env)')


def _check_mounts(env: RobodojoEnv) -> None:
    """The mount of each arm in the robot meta of a reset is the root link of the bundled X5 URDF in the env. With
    ``_check_model``, this places each body of the model from the recording, but for the turn of the root."""
    position_tol = 1e-5  # m
    mounts = env.reset(_TOKEN)[protocol.FRAME_ROBOT_META][protocol.MOUNTS]
    signals = {protocol.arm_channel(protocol.ROBOT_STATE, arm) + protocol.JOINTS_SUFFIX: arm for arm in keys.ARMS}
    assert mounts.keys() == signals.keys(), f'the reset gives the mounts {sorted(mounts)}'
    root = _root_link(ET.parse(_MODEL).getroot())
    for signal, arm in signals.items():
        base = _bodies(env, arm)[0][root]
        error = float(np.linalg.norm(np.asarray(mounts[signal]) - base[:3, 3]))
        assert error < position_tol, f'the {arm} mount {mounts[signal]} is {error} m from its {root} {base[:3, 3]}'
        turn = Rotation.from_matrix(base[:3, :3])
        print(
            f'  {arm} mount: OK ({np.round(mounts[signal], 4).tolist()} m, {error:.1e} m from its {root}; '
            f'{root} turn {np.round(turn.as_euler("xyz", degrees=True), 2).tolist()} deg xyz, '
            f'{np.degrees(turn.magnitude()):.2f} deg in all)'
        )


class _NativeActions:
    """Keeps each action that the env gives RoboDojo since the last ``clear``."""

    def __init__(self, env: RobodojoEnv):
        self.actions: list[dict[str, Any]] = []
        native_action = env._native_action

        def kept(action: dict[str, Any]) -> dict[str, np.ndarray]:
            native = native_action(action)
            self.actions.append(native)
            return native

        env._native_action = kept

    def clear(self) -> None:
        self.actions.clear()


def _moved(flange: np.ndarray, lift: float, turn: float) -> np.ndarray:
    """``flange`` moved ``lift`` up the env z, and turned ``turn`` about its own x."""
    return _pose(flange[:3, 3] + [0.0, 0.0, lift], flange[:3, :3] @ Rotation.from_euler('x', turn).as_matrix())


def _wire_pose(pose: np.ndarray) -> np.ndarray:
    return np.concatenate([pose[:3, 3], pose[:3, :3].reshape(-1)])


# How close link 6 must come to a pose target.
_POSITION_TOL = 5e-3  # m
_ROTATION_TOL = 0.05  # rad


def _check_pose_command(env: RobodojoEnv, kept: _NativeActions) -> None:
    """A pose command on each arm is RoboDojo's pose action, and link 6 of each arm reaches its target."""
    obs = _reset(env)
    kept.clear()
    targets = {arm: _moved(_flange(obs, arm), 0.03, 0.2) for arm in keys.ARMS}
    commands = {
        arm: {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: _wire_pose(target)}
        for arm, target in targets.items()
    }
    obs = _step(env, _action(commands, grip=1.0), _SETTLE_STEPS)
    pose_keys = {keys.POSE_TARGET.format(arm=arm) for arm in keys.ARMS}
    assert all(pose_keys <= action.keys() for action in kept.actions), f'RoboDojo got {sorted(kept.actions[0])}'
    errors = {arm: _pose_error(_flange(obs, arm), targets[arm]) for arm in keys.ARMS}
    for arm, (position, rotation) in errors.items():
        assert position < _POSITION_TOL and rotation < _ROTATION_TOL, f'the {arm} arm stops {errors[arm]} off'
        grip = float(obs[protocol.arm_channel(protocol.OBS_GRIP, arm)])
        assert grip > 0.5, f'the {arm} gripper reads {grip} after a pose action that closes it'
    print(f'  pose: OK (RoboDojo pose action; link 6 within {errors} m, rad of its target; grippers closed)')


def _check_pose_delta(env: RobodojoEnv, kept: _NativeActions) -> None:
    """A pose delta on each arm is RoboDojo's pose action at the measured link 6 moved by the delta."""
    _reset(env)
    obs = _step(env, _action(_hold()), _SETTLE_STEPS)
    kept.clear()
    delta = _pose(np.array([0.0, 0.0, 0.02]), np.eye(3))
    command = {protocol.COMMAND_TYPE: protocol.CARTESIAN_DELTA, protocol.COMMAND_DELTA: _wire_pose(delta)}
    starts = {arm: _flange(obs, arm) for arm in keys.ARMS}
    obs = _step(env, _action(dict.fromkeys(keys.ARMS, command)))
    (action,) = kept.actions
    for arm, start in starts.items():
        sent = np.asarray(action[keys.POSE_TARGET.format(arm=arm)])
        np.testing.assert_allclose(sent[:3], start[:3, 3] + [0.0, 0.0, 0.02], atol=1e-6)
        moved = _flange(obs, arm)[2, 3] - start[2, 3]
        assert moved > 0.01, f'the {arm} arm moved {moved} m up after a 0.02 m pose delta'
    print('  pose delta: OK (RoboDojo pose action at the measured link 6 moved by the delta)')


def _check_pose_beside_joints(env: RobodojoEnv, kept: _NativeActions) -> None:
    """A pose on one arm and joints on the other is RoboDojo's joint action, and each arm reaches its target."""
    left, right = keys.ARMS
    obs = _reset(env)
    kept.clear()
    joint_target = _joints(obs, left) + np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
    pose_target = _moved(_flange(obs, right), 0.03, 0.0)
    commands = {
        left: {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: joint_target},
        right: {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: _wire_pose(pose_target)},
    }
    obs = _step(env, _action(commands), _SETTLE_STEPS)
    pose_keys = {keys.POSE_TARGET.format(arm=arm) for arm in keys.ARMS}
    assert not pose_keys & kept.actions[0].keys(), f'RoboDojo got {sorted(kept.actions[0])}'
    joint_error = float(np.abs(_joints(obs, left) - joint_target).max())
    position, rotation = _pose_error(_flange(obs, right), pose_target)
    assert joint_error < 0.02, f'the {left} arm stops {joint_error} rad from its joint target'
    assert position < _POSITION_TOL and rotation < _ROTATION_TOL, f'the {right} arm stops {position}, {rotation} off'
    print(f'  pose beside joints: OK (joint action; {joint_error:.4f} rad, {position:.4f} m, {rotation:.4f} rad off)')


def _check_unreachable_pose_holds(env: RobodojoEnv) -> None:
    """An arm with a pose that has no IK solution stays still, in the pose action and in the joint action, and the
    episode goes on."""
    left, right = keys.ARMS
    far = _pose(np.array([3.0, 0.0, 3.0]), np.eye(3))
    unreachable = {protocol.COMMAND_TYPE: protocol.CARTESIAN, protocol.COMMAND_POSE: _wire_pose(far)}
    for right_command in (protocol.CARTESIAN, protocol.HOLD):
        obs = _reset(env)
        start = _joints(obs, left)
        other = {protocol.COMMAND_TYPE: right_command, protocol.COMMAND_POSE: _wire_pose(_flange(obs, right))}
        obs = _step(env, _action({left: unreachable, right: other}), _SETTLE_STEPS)
        drift = float(np.abs(_joints(obs, left) - start).max())
        assert drift < 0.02, f'the {left} arm moved {drift} rad on a pose with no IK solution, beside {right_command}'
    print('  unreachable pose: OK (the arm holds in the pose action and in the joint action)')


def main() -> None:
    env = serve.robodojo_env()
    kept = _NativeActions(env)
    _check_flange_pose(env)
    _check_model(env)
    _check_mounts(env)
    _check_pose_command(env, kept)
    _check_pose_delta(env, kept)
    _check_pose_beside_joints(env, kept)
    _check_unreachable_pose_holds(env)
    env.close()
    print('ALL CHECKS PASSED')
    serve.simulation_app.close()


if __name__ == '__main__':
    main()
