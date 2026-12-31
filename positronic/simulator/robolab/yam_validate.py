"""On-box checks of ``YamEnv`` or ``YamAbcEnv`` in RoboLab's own venv, beside the checks of every robot in ``validate``.

Run on a RoboLab-capable box as ``validate`` states, with this script. ``--robot yam_env:YamAbcEnv`` checks the YAM at
ABC's station; the default is ``yam_env:YamEnv``.
"""

import keys
import numpy as np
import protocol  # pyright: ignore[reportMissingImports]
import torch  # pyright: ignore[reportMissingImports]
import validate
import yam_spec
from env import args
from isaaclab.utils.math import quat_apply  # pyright: ignore[reportMissingImports]
from yam_env import YamAbcEnv, YamEnv

from robolab.core.sensors.contact_sensor_utils import (  # pyright: ignore[reportMissingImports]
    get_batch_contact_sensor,
)
from robolab.core.utils.isaaclab_compat import (  # pyright: ignore[reportMissingImports]
    as_torch,
    quat_isaaclab_to_wxyz,
    write_root_pose,
    write_root_velocity,
)

# The env class of each ``--robot`` name, and its robot in ``keys``.
_ENVS = {'yam_env:YamEnv': (YamEnv, keys.YAM), 'yam_env:YamAbcEnv': (YamAbcEnv, keys.YAM_ABC)}
if (args.robot or 'yam_env:YamEnv') not in _ENVS:
    raise SystemExit(f'--robot is one of {sorted(_ENVS)}, not {args.robot!r}')
_ENV_CLASS, _ROBOT = _ENVS[args.robot or 'yam_env:YamEnv']
_CAMERAS = validate.cameras(keys.DEFAULT_CAMERA_SETS[_ROBOT])
_TOKEN = validate.token(_CAMERAS)

_YAM_ARM_SPECS = {
    protocol.OBS_JOINT_POS: (len(yam_spec.ARM_JOINTS),),
    protocol.OBS_JOINT_VEL: (len(yam_spec.ARM_JOINTS),),
    protocol.OBS_EEF_POS: (3,),
    protocol.OBS_EEF_QUAT: (4,),
}


def _yam_action(left: dict, right: dict, grips: tuple[float, float] = (0.0, 0.0)) -> dict:
    action = {}
    for side, command, grip in zip(yam_spec.SIDES, (left, right), grips, strict=True):
        action[protocol.arm_channel(protocol.ROBOT_COMMAND, side)] = command
        action[protocol.arm_channel(protocol.TARGET_GRIP, side)] = grip
    return action


_ARM_HOLD = {protocol.COMMAND_TYPE: protocol.HOLD}
_YAM_HOLD = _yam_action(_ARM_HOLD, _ARM_HOLD)


def _check_yam_obs_contract(env: YamEnv) -> None:
    out = validate.reset(env, _TOKEN)
    control_dt = out[protocol.FRAME_CONTROL_DT]
    expected_dt = env.STATION.physics_dt * env.STATION.decimation
    assert abs(control_dt - expected_dt) < 1e-6, f'control_dt {control_dt} != {expected_dt}'
    step = validate.step(env, _YAM_HOLD)
    for obs in (out[protocol.FRAME_OBS], step[protocol.FRAME_OBS]):
        for side in yam_spec.SIDES:
            for field, shape in _YAM_ARM_SPECS.items():
                arr = obs[protocol.arm_channel(field, side)]
                assert isinstance(arr, np.ndarray) and arr.shape == shape and arr.dtype == np.float32, (
                    f'{field}.{side}: {type(arr).__name__} {getattr(arr, "shape", None)} {getattr(arr, "dtype", None)}'
                )
            quat = obs[protocol.arm_channel(protocol.OBS_EEF_QUAT, side)]
            assert abs(float(np.linalg.norm(quat)) - 1.0) < 1e-3, f'eef_quat.{side} norm {quat}'
            grip = obs[protocol.arm_channel(protocol.OBS_GRIP, side)]
            assert isinstance(grip, float) and 0.0 <= grip <= 1.0, f'grip.{side} {grip!r}'
        cameras = keys.camera_set(_ROBOT, _CAMERAS)
        rendered = {k for k, v in obs.items() if isinstance(v, np.ndarray) and v.ndim == 3}
        assert rendered == set(cameras), f'rendered cameras {sorted(rendered)}'
        for camera in cameras:
            image = obs[camera]
            width, height = env.STATION.camera_size
            assert image.shape == (height, width, 3) and image.dtype == np.uint8, (
                f'{camera}: {image.shape} {image.dtype}'
            )
    validate.check_gt_state(env, out[protocol.FRAME_OBS], reset=True)
    print(f'  obs contract: OK (per arm joints, velocities, eef pose and grip; {len(cameras)} cameras)')


_YAM_JOINT_OFFSET = np.array([0.15, 0.10, -0.10, 0.05, 0.10, 0.15], dtype=np.float32)


def _check_yam_joint_pos_passthrough(env: YamEnv) -> None:
    validate.reset(env, _TOKEN)
    terms = list(env._env.action_manager.active_terms)
    assert terms == [name for name, _ in yam_spec.ACTION_TERMS], f'the action terms are {terms}'
    measured = env._measured_q()[0].cpu().numpy().reshape(len(yam_spec.SIDES), -1)
    left, right = measured[0] + _YAM_JOINT_OFFSET, measured[1] - _YAM_JOINT_OFFSET
    left_command, right_command = (
        {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q} for q in (left, right)
    )
    action = _yam_action(left_command, right_command)
    out = validate.step(env, action)
    applied = env._env.action_manager.action[0].cpu().numpy()
    expected = np.concatenate([left, [0.0], right, [0.0]]).astype(np.float32)
    assert np.array_equal(applied, expected), f'the 14 values are {applied.tolist()}, not {expected.tolist()}'
    for _ in range(59):
        out = validate.step(env, action)
    errors = [
        float(np.max(np.abs(out[protocol.FRAME_OBS][protocol.arm_channel(protocol.OBS_JOINT_POS, side)] - target)))
        for side, target in zip(yam_spec.SIDES, (left, right), strict=True)
    ]
    assert max(errors) < 0.05, f'joint_pos convergence errors {errors} rad'
    print(f'  joint_pos: OK (terms {terms}; bit-identical 14 values; converged to {max(errors):.4f} rad)')


def _check_yam_refused_delta_holds(env: YamEnv) -> None:
    validate.reset(env, _TOKEN)
    measured = env._measured_q()[0].cpu().numpy().reshape(len(yam_spec.SIDES), -1)
    delta = {protocol.COMMAND_TYPE: protocol.JOINT_DELTA, protocol.COMMAND_JOINT_DELTA: np.zeros(7, dtype=np.float32)}
    validate.step(env, _yam_action(delta, _ARM_HOLD))
    applied = env._env.action_manager.action[0, : len(yam_spec.ARM_JOINTS)].cpu().numpy()
    assert np.array_equal(applied, measured[0]), f'a 7-value delta was applied as {applied.tolist()}'
    print('  refused command: OK (a 7-value joint delta held the measured joints)')


def _finger_joints(env: YamEnv, side: str) -> tuple[float, float]:
    names, q = env._robot.data.joint_names, as_torch(env._robot.data.joint_pos)[0]
    finger = float(q[names.index(f'{side}_{yam_spec.FINGER_JOINT}')])
    return finger, float(q[names.index(f'{side}_{yam_spec.FINGER_MIMIC_JOINT}')])


_FINGER_TOL = 2e-3  # m


def _check_yam_grip(env: YamEnv) -> None:
    """Each grip reading follows its command, and joint8 follows joint7 as the grip moves."""
    out = validate.reset(env, _TOKEN)
    readings, worst_mimic = {}, 0.0
    for grip, low, high in ((1.0, 0.9, 1.0), (0.5, 0.4, 0.6), (0.0, 0.0, 0.1)):
        for _ in range(validate.HOLD_STEPS):
            out = validate.step(env, _yam_action(_ARM_HOLD, _ARM_HOLD, (grip, grip)))
            for side in yam_spec.SIDES:
                q7, q8 = _finger_joints(env, side)
                worst_mimic = max(worst_mimic, abs(q8 - q7))
        for side in yam_spec.SIDES:
            reading = out[protocol.FRAME_OBS][protocol.arm_channel(protocol.OBS_GRIP, side)]
            readings[(grip, side)] = round(reading, 3)
            assert low <= reading <= high, f'grip {grip} reads {reading} on the {side} arm'
    assert worst_mimic < _FINGER_TOL, f'joint8 is {worst_mimic} m from joint7'
    print(f'  grip: OK (readings {readings}; joint8 within {worst_mimic:.1e} m of joint7)')


def _check_yam_eef_pose(env: YamEnv) -> None:
    """The eef pose of each arm is the pose of its ``<side>_gripper`` link in the env, plus the station's
    ``root_in_world``."""
    out = validate.reset(env, _TOKEN)
    for _ in range(validate.SETTLE_STEPS):
        out = validate.step(env, _YAM_HOLD)
    data, origin = env._robot.data, env._env.scene.env_origins[0]
    root = (as_torch(data.root_pos_w)[0] - origin).cpu().numpy()
    assert np.allclose(root, 0.0, atol=1e-4), f'the robot root is at {root.tolist()} in the env, not at its origin'
    for side in yam_spec.SIDES:
        body = data.body_names.index(f'{side}_{yam_spec.GRIPPER_SITE}')
        pos = (as_torch(data.body_pos_w)[0, body] - origin).cpu().numpy() + np.asarray(env.STATION.root_in_world)
        quat = quat_isaaclab_to_wxyz(as_torch(data.body_quat_w)[0, body]).cpu().numpy()
        obs = out[protocol.FRAME_OBS]
        reported_pos = obs[protocol.arm_channel(protocol.OBS_EEF_POS, side)]
        reported_quat = obs[protocol.arm_channel(protocol.OBS_EEF_QUAT, side)]
        assert np.allclose(reported_pos, pos, atol=validate.FRAME_POS_TOL), f'{side} eef_pos {reported_pos} vs {pos}'
        assert abs(abs(float(np.dot(reported_quat, quat))) - 1.0) < 1e-5, f'{side} eef_quat {reported_quat} vs {quat}'
    print('  eef pose: OK (each <side>_gripper link plus the station root_in_world)')


# The object that the contact check puts between the fingers of a hand.
_CONTACT_OBJECT = 'banana'


def _grasp_point(env: YamEnv, side: str) -> torch.Tensor:
    """The world point between the pads of ``side``'s hand, at the middle of the pads."""
    data = env._robot.data
    body = data.body_names.index(f'{side}_{yam_spec.WRIST_LINK}')
    pos, quat = as_torch(data.body_pos_w)[0, body], as_torch(data.body_quat_w)[0:1, body]
    in_wrist = torch.tensor([yam_spec.PAD_MIDDLE_IN_WRIST], dtype=torch.float32, device=pos.device)
    return pos + quat_apply(quat, in_wrist)[0]


def _put_at_rest(env: YamEnv, name: str, point: torch.Tensor) -> None:
    """Moves the centre of the bounding box of object ``name`` in clone 0 to the world point ``point``, at rest."""
    rl_env = env._env
    obj = rl_env.scene[name]
    pos, _quat = env._world.get_pose(name, is_relative=True, env_id=0)
    centre = torch.as_tensor(env._world.get_centroid(name, env_id=0), dtype=torch.float32, device=rl_env.device)
    pose = as_torch(obj.data.root_state_w)[0:1, :7].clone()
    pose[0, :3] = point - (centre - pos.to(rl_env.device))
    clone_0 = torch.tensor([0], device=rl_env.device)
    write_root_pose(obj, pose, env_ids=clone_0)
    write_root_velocity(obj, torch.zeros(1, 6, device=rl_env.device), env_ids=clone_0)


def _fingers_in_contact(env: YamEnv, name: str) -> set[str]:
    """The finger labels whose contact sensors sense object ``name`` in clone 0."""
    return {
        label
        for side in yam_spec.SIDES
        for label in yam_spec.CONTACT_GRIPPER[side]
        if name in env._world.get_objects_in_contact_with(label, env._objects, env_id=0)
    }


def _check_yam_finger_contact(env: YamEnv) -> None:
    """Each hand closes on the banana; ``gt_state`` reads the contact, and only fingers of that hand sense it.

    Before each step the banana goes back between the pads of the hand at rest, so gravity does not take it away
    before the fingers close.
    """
    every_finger = set(yam_spec.CONTACT_GRIPPER[yam_spec.CONTACT_GRIPPERS])
    missing = sorted(f for f in every_finger if get_batch_contact_sensor(env._env.scene, f) is None)
    assert not missing, f'the scene has no batch contact sensor for the fingers {missing}'
    contact_key = f'.{keys.GT_STATE_OBJECTS}.{_CONTACT_OBJECT}.{keys.GT_STATE_GRIPPER_CONTACT}'
    sensed = {}
    for side, grips in zip(yam_spec.SIDES, ((1.0, 0.0), (0.0, 1.0)), strict=True):
        validate.reset(env, _TOKEN)
        for _ in range(validate.HOLD_STEPS):
            validate.step(env, _YAM_HOLD)
        other = every_finger - set(yam_spec.CONTACT_GRIPPER[side])
        contact_steps, fingers_seen = 0, set()
        for _ in range(validate.HOLD_STEPS):
            _put_at_rest(env, _CONTACT_OBJECT, _grasp_point(env, side))
            out = validate.step(env, _yam_action(_ARM_HOLD, _ARM_HOLD, grips))
            assert not out[protocol.FRAME_DONE], f'the episode ended while the {side} hand closed on the banana'
            obs = out[protocol.FRAME_OBS]
            validate.check_gt_state(env, obs, reset=False)
            fingers = _fingers_in_contact(env, _CONTACT_OBJECT)
            assert not fingers & other, f'the {side} hand holds the banana, but the fingers {fingers & other} sense it'
            assert obs[keys.GT_STATE][contact_key] == bool(fingers), (
                f'gt_state reads contact {obs[keys.GT_STATE][contact_key]}, but the fingers {fingers} sense the banana'
            )
            contact_steps += bool(fingers)
            fingers_seen |= fingers
        assert contact_steps > 0, f'the {side} hand closed on the banana, but no step read a contact'
        sensed[side] = (contact_steps, sorted(fingers_seen))
    print(f'  gripper contact: OK (per hand, the steps with a contact and the fingers that sensed it: {sensed})')


def _joint_pos(q: np.ndarray) -> dict:
    return {protocol.COMMAND_TYPE: protocol.JOINT_POS, protocol.COMMAND_JOINT_POS: q}


def _check_yam_batch(num_envs: int) -> None:
    """Every clone answers its own frame and takes the command addressed to it.

    Each clone but the last moves both arms to targets of its own and sets grips of its own, and the last gets no
    command, so it holds its joints and its grips. Builds its own env, because the clone count is fixed at
    ``create_env``.
    """
    env = _ENV_CLASS(num_envs)
    out = env.reset(_TOKEN, {})
    assert len(out[protocol.SLOTS]) == num_envs, f'{num_envs} clones asked for, {len(out[protocol.SLOTS])} answered'
    arms = len(yam_spec.SIDES)
    held = num_envs - 1
    start = env._measured_q().cpu().numpy().reshape(num_envs, arms, -1)
    signs = np.array([[1.0], [-1.0]], dtype=np.float32)
    targets = {slot: start[slot] + (1 + slot / num_envs) * signs * _YAM_JOINT_OFFSET for slot in range(held)}
    grips = {slot: (1.0, 0.0) if slot % 2 == 0 else (0.0, 1.0) for slot in range(held)}

    actions = {
        slot: _yam_action(_joint_pos(targets[slot][0]), _joint_pos(targets[slot][1]), grips[slot])
        for slot in range(held)
    }
    before = start
    for _ in range(validate.HOLD_STEPS):
        before = env._measured_q().cpu().numpy().reshape(num_envs, arms, -1)
        out = env.step(actions)
    applied = env._env.action_manager.action.cpu().numpy()
    for slot in range(held):
        (left, right), (left_grip, right_grip) = targets[slot], grips[slot]
        expected = np.concatenate([left, [left_grip], right, [right_grip]]).astype(np.float32)
        assert np.array_equal(applied[slot], expected), (
            f'clone {slot} took {applied[slot].tolist()}, not its own command'
        )
    held_expected = np.concatenate([before[held][0], [0.0], before[held][1], [0.0]]).astype(np.float32)
    hold_err = float(np.max(np.abs(applied[held] - held_expected)))
    assert hold_err < 1e-6, f'clone {held} had no command and was commanded {hold_err:.6f} off its joints and grips'
    measured = env._measured_q().cpu().numpy().reshape(num_envs, -1)
    assert len(out[protocol.SLOTS]) == num_envs, f'the step answered {len(out[protocol.SLOTS])} of {num_envs} clones'
    for slot, frame in enumerate(out[protocol.SLOTS]):
        assert frame.keys() == {
            protocol.FRAME_OBS,
            protocol.FRAME_DONE,
            protocol.FRAME_SUCCESS,
            protocol.FRAME_REWARD,
            protocol.FRAME_TERMINATED,
            protocol.FRAME_TRUNCATED,
        }, sorted(frame)
        obs = frame[protocol.FRAME_OBS]
        observed = np.concatenate([obs[protocol.arm_channel(protocol.OBS_JOINT_POS, side)] for side in yam_spec.SIDES])
        nearest = int(np.argmin(np.abs(measured - observed).max(axis=1)))
        assert nearest == slot, f'slot {slot} answered the joints of clone {nearest}'
        commanded = grips.get(slot, (0.0, 0.0))
        for side, grip in zip(yam_spec.SIDES, commanded, strict=True):
            reading = obs[protocol.arm_channel(protocol.OBS_GRIP, side)]
            assert abs(reading - grip) < 0.1, f'slot {slot} reads grip {reading} on the {side} arm, not its own {grip}'
        validate.check_gt_state(env, obs, reset=False)
        validate.check_gt_state_is_the_clones_own(env, obs, slot)
    for slot in range(held):
        err = float(np.max(np.abs(measured[slot] - targets[slot].reshape(-1))))
        assert err < 0.05, f'clone {slot} is {err:.4f} rad from its own targets'
    drift = float(np.max(np.abs(measured[held] - start[held].reshape(-1))))
    assert drift < 0.02, f'clone {held} had no command and moved {drift:.4f} rad'
    env.close()
    print(f'  batch: OK ({num_envs} clones read their own joints, grips and gt_state; clone {held} held)')


def main() -> None:
    env = _ENV_CLASS()
    _check_yam_obs_contract(env)
    _check_yam_joint_pos_passthrough(env)
    _check_yam_refused_delta_holds(env)
    _check_yam_grip(env)
    _check_yam_eef_pose(env)
    _check_yam_finger_contact(env)
    env.close()
    if args.max_envs > 1:
        _check_yam_batch(args.max_envs)
    validate.passed()


if __name__ == '__main__':
    validate.run(main)
