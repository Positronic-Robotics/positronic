import inspect
import subprocess
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import configuronic as cfn
import numpy as np
import pytest

from positronic import geom, keys, wire
from positronic.cfg import embodiment
from positronic.cfg.eval.real import trossen as trossen_eval
from positronic.cfg.eval.real import yam as yam_eval
from positronic.cfg.eval.real.bimanual import bimanual_trials
from positronic.cfg.hardware import camera, gripper, roboarm
from positronic.dataset.episode import _is_valid_static_value
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.serializers import Serializers
from positronic.drivers.camera import CAMERAS, RIGHT_SIZE, zed_uvc
from positronic.drivers.camera.linux_video import LinuxVideo
from positronic.drivers.roboarm import BoxSide, GuardReport, MotorTemperatures, RobotStatus, Setpoint
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.arm_state import SixJointState
from positronic.drivers.roboarm.arm_to_arm import SharedSpace
from positronic.drivers.roboarm.command import (
    CartesianDelta,
    CartesianPosition,
    JointDelta,
    JointPosition,
    PositionControl,
    in_base_frame,
)
from positronic.drivers.roboarm.models import TROSSEN_REST_JOINTS, bundled_trossen_model
from positronic.drivers.roboarm.trossen import driver as trossen_driver
from positronic.drivers.roboarm.trossen import heat as trossen_heat
from positronic.drivers.roboarm.trossen import pace as trossen_pace
from positronic.drivers.roboarm.yam import driver as yam_driver
from positronic.drivers.roboarm.yam import heat as yam_heat
from positronic.drivers.tests import vendor_stubs
from positronic.eval import Embodiment, mount_vector, rig_config_meta
from positronic.eval import keys as eval_keys
from positronic.policy.harness import Harness


def test_each_fake_droid_is_built_by_the_droid_factory_over_the_same_cameras():
    """The factory declares the observation names and serializers, so one that shares it cannot drift."""
    assert embodiment.droid_fake.target is embodiment.droid.target
    assert embodiment.droid_3cam_fake.target is embodiment.droid_3cam.target
    assert list(camera.droid_fake) == list(camera.droid)
    assert list(camera.droid_3cam_fake) == list(camera.droid_3cam)


def test_the_fake_droid_builds_without_the_vendor_packages():
    # The session puts a stub in place of each vendor package, so only a process that blocks them shows that the fake
    # needs none
    probe = (
        f'import sys; sys.modules.update(dict.fromkeys({vendor_stubs.PACKAGES!r})); '
        'from positronic.cfg import embodiment; embodiment.droid_fake.instantiate()'
    )
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    built = embodiment.droid_fake.instantiate()

    assert set(built.observations) == {keys.ROBOT_STATE, keys.GRIP, *camera.droid}
    assert set(built.ready_handlers) == {eval_keys.ARM, eval_keys.GRIPPER, *camera.droid}
    assert set(built.arm_meta_sources) == {keys.JOINTS}
    assert set(built.camera_meta_sources) == set(camera.droid)


def test_the_droid_names_its_robot_in_the_statics():
    """The Franka arm with the Robotiq gripper is a DROID rig, so each recording of it says so."""
    assert embodiment.droid_fake.instantiate().static_meta[roboarm_keys.ROBOT] == 'droid'


def test_the_fake_droid_declares_what_the_real_droid_declares(monkeypatch):
    for serial_env in (camera.FRANKA_WRIST_ZED_SERIAL_ENV, camera.FRANKA_LEFT_ZED_SERIAL_ENV):
        monkeypatch.setenv(serial_env, '1')
    real = embodiment.droid.override(robot_arm=roboarm.franka_droid.override(manage_desk=False)).instantiate()
    fake = embodiment.droid_fake.instantiate()

    assert {name: obs.serializer for name, obs in fake.observations.items()} == {
        name: obs.serializer for name, obs in real.observations.items()
    }
    assert set(fake.ready_handlers) == set(real.ready_handlers)
    assert set(fake.arm_meta_sources) == set(real.arm_meta_sources)
    assert set(fake.camera_meta_sources) == set(real.camera_meta_sources) == set(camera.droid)
    assert set(fake.static_meta[CAMERAS]) == set(real.static_meta[CAMERAS])


def test_the_droid_records_the_meta_of_each_camera_under_its_image_signal():
    cameras = {
        name: SimpleNamespace(frame=MagicMock(), ready=MagicMock(), meta={'serial': serial})
        for name, serial in ((keys.WRIST_IMAGE, 11), (keys.EXTERIOR_IMAGE, 22))
    }

    built = embodiment.droid.target(MagicMock(), MagicMock(), cameras)

    assert isinstance(built, Embodiment)
    assert built.static_meta[CAMERAS] == {keys.WRIST_IMAGE: {'serial': 11}, keys.EXTERIOR_IMAGE: {'serial': 22}}


def test_yam_offers_the_fields_of_a_full_state_and_the_configured_camera_views():
    cameras = {
        name: SimpleNamespace(frame=MagicMock(), ready=MagicMock(), meta={RIGHT_SIZE: size})
        for name, size in ((keys.WRIST_IMAGE, None), (keys.EXTERIOR_IMAGE, [320, 180]))
    }
    rig = embodiment.yam.target(MagicMock(), cameras)
    assert isinstance(rig, Embodiment)
    state = SixJointState()
    guard = GuardReport(dict.fromkeys(BoxSide, 0), 0, dict.fromkeys(BoxSide, 0.0), np.zeros(6))
    temperatures = MotorTemperatures(np.zeros(7), np.zeros(7))
    state.encode(np.zeros(6), np.zeros(6), geom.Transform3D.identity, RobotStatus.AVAILABLE, guard, temperatures, 0.1)
    setpoint = Setpoint(np.zeros(6), 0.5, True)
    emitted = {suffix for suffix, value in Serializers.robot_state(state).items() if value is not None}
    assert set(rig.observations[keys.ROBOT_STATE].suffixes) == emitted
    assert set(rig.observations[keys.ROBOT_SETPOINT].suffixes) == Serializers.setpoint(setpoint).keys()
    assert rig.observations[keys.WRIST_IMAGE].suffixes == ('',)
    assert rig.observations[keys.EXTERIOR_IMAGE].suffixes == ('', keys.output_suffix(keys.RIGHT_VIEW))


def test_the_droid_observes_the_depth_of_each_named_camera_as_an_output_of_the_camera():
    cameras = {
        name: SimpleNamespace(frame=MagicMock(), depth=MagicMock(), ready=MagicMock(), meta={})
        for name in (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
    }

    built = embodiment.droid.target(MagicMock(), MagicMock(), cameras, depth=(keys.EXTERIOR_IMAGE,))

    assert isinstance(built, Embodiment)
    depth = built.observations[keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH)]
    assert depth.source is cameras[keys.EXTERIOR_IMAGE].depth
    assert keys.camera_output(keys.WRIST_IMAGE, keys.DEPTH) not in built.observations


def test_a_single_arm_yam_records_the_meta_of_each_camera_under_its_image_signal():
    cameras = {
        name: SimpleNamespace(frame=MagicMock(), ready=MagicMock(), meta={'device': device})
        for name, device in ((keys.WRIST_IMAGE, '/dev/video0'), (keys.EXTERIOR_IMAGE, '/dev/video2'))
    }

    built = embodiment.yam.target(MagicMock(), cameras)

    assert isinstance(built, Embodiment)
    assert built.static_meta[CAMERAS] == {
        keys.WRIST_IMAGE: {'device': '/dev/video0'},
        keys.EXTERIOR_IMAGE: {'device': '/dev/video2'},
    }


ZED_FIXTURES = Path(zed_uvc.__file__).parent / 'tests' / 'fixtures'
# The calibration files of a ZED Mini and of a ZED 2i in `ZED_FIXTURES`
ZED_MINI_SERIAL, ZED_2I_SERIAL = 10000001, 20000001


def test_an_episode_of_a_droid_with_the_uvc_driver_keeps_the_model_serial_calibration_and_camera_matrix_of_each_camera(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(camera.FRANKA_ZED_DRIVER_ENV, 'uvc')
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_SERIAL_ENV, str(ZED_MINI_SERIAL))
    monkeypatch.setenv(camera.FRANKA_LEFT_ZED_SERIAL_ENV, str(ZED_2I_SERIAL))
    monkeypatch.setenv(camera.FRANKA_WRIST_ZED_CAMERA_MATRIX_ENV, 'hd720,700.5,701.25,640.125,360.0625')
    monkeypatch.delenv(camera.FRANKA_LEFT_ZED_CAMERA_MATRIX_ENV, raising=False)
    monkeypatch.setattr(zed_uvc, 'calibration_file', lambda serial, directory: ZED_FIXTURES / f'SN{serial}.conf')
    built = embodiment.droid.override(robot_arm=roboarm.franka_fake, gripper=gripper.robotiq_fake).instantiate()
    assert built.camera_meta_sources == {}

    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        for name, value in built.static_meta.items():
            episode.set_static(name, value)
    [recorded] = LocalDataset(tmp_path)

    wrist, exterior = (recorded.static[CAMERAS][name] for name in (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE))
    assert (wrist['driver'], wrist['serial'], exterior['driver'], exterior['serial']) == (
        'uvc',
        ZED_MINI_SERIAL,
        'uvc',
        ZED_2I_SERIAL,
    )
    assert (wrist['model'], exterior['model']) == ('zed_m', None)
    assert (wrist['calibration']['left']['model'], exterior['calibration']['left']['model']) == ('fisheye', 'rational')
    assert wrist['rectification']['camera'] == {
        'resolution': 'hd720',
        'fx': 700.5,
        'fy': 701.25,
        'cx': 640.125,
        'cy': 360.0625,
    }
    assert wrist['camera_matrix'] == [[700.5, 0.0, 640.125], [0.0, 701.25, 360.0625], [0.0, 0.0, 1.0]]
    assert exterior['rectification']['camera'] == 'rectified'


def test_loading_the_configs_imports_no_yam_code():
    probe = (
        'import sys, positronic.cfg.embodiment, positronic.cfg.hardware.roboarm; '
        "print(sorted(m for m in sys.modules if m.startswith('positronic.drivers.roboarm.yam')))"
    )
    loaded = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True).stdout
    assert loaded.strip() == '[]'


D405_SERIALS = {
    keys.EXTERIOR_IMAGE: (camera.YAM_TOP_D405_SERIAL_ENV, '41'),
    keys.WRIST_LEFT_IMAGE: (camera.YAM_WRIST_LEFT_D405_SERIAL_ENV, '42'),
    keys.WRIST_RIGHT_IMAGE: (camera.YAM_WRIST_RIGHT_D405_SERIAL_ENV, '43'),
}


def test_a_yambox_with_d405_cameras_records_and_readies_a_d405_for_each_camera_of_the_yambox(monkeypatch):
    for serial_env, serial in D405_SERIALS.values():
        monkeypatch.setenv(serial_env, serial)
    monkeypatch.setattr(yam_driver, 'Robot', MagicMock())
    names = set(embodiment.yam_bimanual_yambox.kwargs['cameras'])

    built = embodiment.yam_bimanual_yambox_d405.instantiate()
    sources = {name: obs.source.owner for name, obs in built.observations.items() if name in names}
    assert names == set(D405_SERIALS)
    assert all(isinstance(source, LinuxVideo) for source in sources.values())
    for name in names:
        _, serial = D405_SERIALS[name]
        source = sources[name]
        assert source.device_path == camera.D405_COLOR_DEVICE.format(serial=serial)
        assert (source.width, source.height, source.fps, source.pixel_format) == (640, 480, 30, 'YUYV')
    assert {name: obs.serializer for name, obs in built.observations.items() if name in names} == dict.fromkeys(
        names, Serializers.camera_images
    )
    assert names <= set(built.ready_handlers)


def test_an_episode_of_a_yambox_with_d405_cameras_keeps_the_device_the_model_and_the_stream_of_each_camera(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    for serial_env, serial in D405_SERIALS.values():
        monkeypatch.setenv(serial_env, serial)
    monkeypatch.setattr(yam_driver, 'Robot', MagicMock())
    built = embodiment.yam_bimanual_yambox_d405.instantiate()

    with LocalDatasetWriter(tmp_path) as dataset, dataset.new_episode() as episode:
        episode.set_static(CAMERAS, built.static_meta[CAMERAS])
    [recorded] = LocalDataset(tmp_path)

    assert recorded.static[CAMERAS] == {
        name: {
            'device': camera.D405_COLOR_DEVICE.format(serial=serial),
            'model': 'realsense_d405',
            'width': 640,
            'height': 480,
            'fps': 30,
            'pixel_format': 'YUYV',
            'controls': [],
        }
        for name, (_, serial) in D405_SERIALS.items()
    }


def test_the_four_camera_yambox_eval_records_and_readies_the_fourth_camera_and_the_policy_does_not_observe_it(
    monkeypatch: pytest.MonkeyPatch,
):
    fourth = keys.EXTERIOR_IMAGE_2
    for serial_env, serial in (*D405_SERIALS.values(), (camera.YAM_FOURTH_D405_SERIAL_ENV, '44')):
        monkeypatch.setenv(serial_env, serial)
    monkeypatch.setattr(yam_driver, 'Robot', MagicMock())

    built = yam_eval.bimanual_yambox_d405_4cam.instantiate()

    assert set(built.privileged) == {fourth}
    source = built.privileged[fourth].owner
    assert isinstance(source, LinuxVideo)
    assert source.device_path == camera.D405_COLOR_DEVICE.format(serial='44')
    assert source in built.embodiment.control_systems
    assert built.embodiment.ready_handlers[fourth] is source.ready
    assert {name for name in built.embodiment.observations if keys.is_camera(name)} == set(D405_SERIALS)
    assert built.embodiment.static_meta[CAMERAS][fourth] == source.meta
    assert set(built.embodiment.static_meta[CAMERAS]) == {*D405_SERIALS, fourth}


def test_a_recorded_camera_of_the_yam_eval_with_the_name_of_an_observed_camera_is_refused(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(yam_driver, 'Robot', MagicMock())
    cameras = {keys.EXTERIOR_IMAGE: SimpleNamespace(frame=MagicMock(), ready=MagicMock(), meta={})}
    rig = embodiment.yam_bimanual.override(cameras=cameras)

    with pytest.raises(ValueError, match=keys.EXTERIOR_IMAGE):
        yam_eval.bimanual.override(embodiment=rig, recorded_cameras=cameras).instantiate()


def test_the_bimanual_yam_wires_each_port_of_each_arm_under_its_side_and_records_where_each_arm_stands(monkeypatch):
    arms = {}

    def robot(channel, *, base_pose, **_):
        # An ``isinstance`` check against a protocol sees a port that a mock makes on demand on Python 3.11 only.
        arms[channel] = MagicMock(base_pose=base_pose, sent_speed_share=MagicMock())
        return arms[channel]

    monkeypatch.setattr(yam_driver, 'Robot', robot)
    top = SimpleNamespace(frame=MagicMock(), ready=MagicMock(), meta=MagicMock())
    built = embodiment.yam_bimanual.override(cameras={keys.EXTERIOR_IMAGE: top}).instantiate()
    left, right = arms['can0'], arms['can1']

    assert built.descriptor == 'yam_bimanual' and not built.simulated
    assert {name: (obs.source, obs.serializer) for name, obs in built.observations.items()} == {
        'robot_state.left': (left.state, Serializers.robot_state),
        'robot_state.right': (right.state, Serializers.robot_state),
        'grip.left': (left.grip, None),
        'grip.right': (right.grip, None),
        'robot_setpoint.left': (left.setpoint, Serializers.setpoint),
        'robot_setpoint.right': (right.setpoint, Serializers.setpoint),
        'robot_setpoint.left.speed_share': (left.sent_speed_share, None),
        'robot_setpoint.right.speed_share': (right.sent_speed_share, None),
        keys.EXTERIOR_IMAGE: (top.frame, Serializers.camera_images),
    }
    assert {name: (cmd.dest, cmd.serializer) for name, cmd in built.commands.items()} == {
        'robot_command.left': (left.commands, Serializers.robot_command),
        'robot_command.right': (right.commands, Serializers.robot_command),
        'target_grip.left': (left.target_grip, None),
        'target_grip.right': (right.target_grip, None),
    }
    assert built.prepare_handlers == {
        'arm.left': left.sync_move,
        'arm.right': right.sync_move,
        'gripper.left': left.sync_grip,
        'gripper.right': right.sync_grip,
    }
    assert built.ready_handlers == {'arm.left': left.ready, 'arm.right': right.ready, keys.EXTERIOR_IMAGE: top.ready}
    assert built.static_meta == {
        'joint_signals': ['robot_state.left.q', 'robot_state.right.q'],
        'pose_signals': [
            'robot_state.left.ee_pose',
            'robot_state.right.ee_pose',
            'robot_command.left.pose',
            'robot_command.right.pose',
        ],
        'mounts': {
            'robot_state.left.q': [0.30, 0.305, 0.3015, 1.0, 0.0, 0.0, 0.0],
            'robot_state.right.q': [0.30, -0.305, 0.3015, 1.0, 0.0, 0.0, 0.0],
        },
        roboarm_keys.EE_FRAMES: dict.fromkeys(
            [
                'robot_state.left.ee_pose',
                'robot_state.right.ee_pose',
                'robot_command.left.pose',
                'robot_command.right.pose',
            ],
            {'site': 'gripper', 'offset': [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]},
        ),
        CAMERAS: {keys.EXTERIOR_IMAGE: top.meta},
    }
    assert built.meta_source is left.robot_meta
    assert built.arm_meta_sources == {'robot_state.left.q': left.arm_meta, 'robot_state.right.q': right.arm_meta}
    assert built.control_systems == (top, left, right)
    assert built.idle_park_inputs == (left.idle_park_on, right.idle_park_on)


def test_each_yam_arm_stops_at_the_heat_limits_of_its_config(monkeypatch: pytest.MonkeyPatch):
    limits: dict[str, yam_heat.HeatLimits] = {}

    def robot(channel: str, *, heat_limits: yam_heat.HeatLimits, **_: object) -> MagicMock:
        limits[channel] = heat_limits
        return MagicMock()

    monkeypatch.setattr(yam_driver, 'Robot', robot)
    hotter = {'heat_limits.rotor_stop_c': 80.0, 'heat_limits.resume_c': 55.0}
    embodiment.yam_bimanual.override(cameras={}, **hotter).instantiate()
    roboarm.yam.override(channel='can2', **hotter).instantiate()

    expected = yam_heat.HeatLimits(rotor_stop_c=80.0, mos_stop_c=110.0, resume_c=55.0)
    assert limits == {'can0': expected, 'can1': expected, 'can2': expected}
    assert roboarm.yam_heat_limits.instantiate() == yam_heat.DEFAULT_HEAT_LIMITS


def test_the_config_of_a_yam_rig_turns_the_self_collision_clip_of_each_arm_off(monkeypatch: pytest.MonkeyPatch):
    clips: dict[str, bool] = {}

    def robot(channel: str, *, clip_self_collision: bool, **_: object) -> MagicMock:
        clips[channel] = clip_self_collision
        return MagicMock()

    monkeypatch.setattr(yam_driver, 'Robot', robot)
    embodiment.yam_bimanual.override(cameras={}).instantiate()
    roboarm.yam.override(channel='can2').instantiate()
    assert clips == {'can0': True, 'can1': True, 'can2': True}

    embodiment.yam_bimanual.override(cameras={}, clip_self_collision=False).instantiate()
    roboarm.yam.override(channel='can2', clip_self_collision=False).instantiate()
    assert clips == {'can0': False, 'can1': False, 'can2': False}


def test_the_config_of_a_yam_rig_lets_each_arm_slide_along_the_sides_of_its_box(monkeypatch: pytest.MonkeyPatch):
    slides: dict[str, tuple[bool, float | None]] = {}

    def robot(channel: str, *, slide_along_sides: bool, slide_approach_per_s: float | None, **_: object) -> MagicMock:
        slides[channel] = (slide_along_sides, slide_approach_per_s)
        return MagicMock()

    monkeypatch.setattr(yam_driver, 'Robot', robot)
    embodiment.yam_bimanual.override(cameras={}).instantiate()
    roboarm.yam.override(channel='can2').instantiate()
    assert slides == dict.fromkeys(('can0', 'can1', 'can2'), (False, None))

    embodiment.yam_bimanual.override(cameras={}, slide_along_sides=True, slide_approach_per_s=3.0).instantiate()
    roboarm.yam.override(channel='can2', slide_along_sides=True, slide_approach_per_s=3.0).instantiate()
    assert slides == dict.fromkeys(('can0', 'can1', 'can2'), (True, 3.0))


def test_the_config_of_a_yam_rig_keeps_its_arms_apart_only_where_it_says_so():
    config = embodiment.yam_bimanual.override(cameras={})
    assert [arm.shared_space for arm in config.instantiate().control_systems] == [None, None]
    left, right = config.override(keep_arms_apart=True).instantiate().control_systems
    assert (left.shared_space, right.shared_space) == (SharedSpace(goes_back=False), SharedSpace(goes_back=True))


@pytest.mark.parametrize('keep_arms_apart', [False, True])
def test_the_wiring_gives_each_yam_arm_the_pose_of_the_other_arm_where_they_share_a_space(keep_arms_apart: bool):
    built = embodiment.yam_bimanual.override(cameras={}, keep_arms_apart=keep_arms_apart).instantiate()
    left, right = built.control_systems
    world = MagicMock()
    wire.wire_embodiment(world, Harness(built), built)
    links = [call.args for call in world.connect.call_args_list if call.args[1] in (left.other_pose, right.other_pose)]
    assert links == ([(left.pose, right.other_pose), (right.pose, left.other_pose)] if keep_arms_apart else [])


def test_the_config_of_a_yam_rig_lets_each_arm_slide_along_its_own_links(monkeypatch: pytest.MonkeyPatch):
    slides: dict[str, bool] = {}

    def robot(channel: str, *, slide_along_own_links: bool, **_: object) -> MagicMock:
        slides[channel] = slide_along_own_links
        return MagicMock()

    monkeypatch.setattr(yam_driver, 'Robot', robot)
    embodiment.yam_bimanual.override(cameras={}).instantiate()
    roboarm.yam.override(channel='can2').instantiate()
    assert slides == dict.fromkeys(('can0', 'can1', 'can2'), False)

    embodiment.yam_bimanual.override(cameras={}, slide_along_own_links=True).instantiate()
    roboarm.yam.override(channel='can2', slide_along_own_links=True).instantiate()
    assert slides == dict.fromkeys(('can0', 'can1', 'can2'), True)


def test_the_config_of_a_yam_rig_gives_each_arm_its_own_joint1_range(monkeypatch: pytest.MonkeyPatch):
    ranges: dict[str, tuple[float, float] | None] = {}

    def robot(channel: str, *, joint1_range: tuple[float, float] | None, **_: object) -> MagicMock:
        ranges[channel] = joint1_range
        return MagicMock()

    monkeypatch.setattr(yam_driver, 'Robot', robot)
    embodiment.yam_bimanual.override(cameras={}).instantiate()
    roboarm.yam.override(channel='can2').instantiate()
    assert ranges == dict.fromkeys(('can0', 'can1', 'can2'))

    each = {keys.LEFT_ARM: (-1.9, 3.1), keys.RIGHT_ARM: (-2.6, 1.9)}
    embodiment.yam_bimanual.override(cameras={}, joint1_range=each).instantiate()
    roboarm.yam.override(channel='can2', joint1_range=(-1.0, 1.0)).instantiate()
    assert ranges == {'can0': (-1.9, 3.1), 'can1': (-2.6, 1.9), 'can2': (-1.0, 1.0)}


def test_bimanual_parks_each_arm_when_idle_only_between_episodes():
    arms = {side: MagicMock(base_pose=geom.Transform3D.identity) for side in keys.BIMANUAL_ARMS}

    built = embodiment.bimanual('bimanual', arms, {})

    assert built.idle_park_inputs == tuple(arms[side].idle_park_on for side in keys.BIMANUAL_ARMS)


def test_bimanual_records_the_rotation_of_each_arm_base():
    facing = geom.Transform3D(np.array([0.6, 0.0, 0.3]), geom.Rotation.from_quat([0.0, 0.0, 0.0, 1.0]))
    arms = {keys.LEFT_ARM: MagicMock(base_pose=geom.Transform3D.identity), keys.RIGHT_ARM: MagicMock(base_pose=facing)}

    built = embodiment.bimanual('bimanual', arms, {})

    assert built.static_meta[eval_keys.MOUNTS] == {
        keys.arm_signal(keys.JOINTS, keys.LEFT_ARM): [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        keys.arm_signal(keys.JOINTS, keys.RIGHT_ARM): [0.6, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0],
    }


def test_bimanual_refuses_arms_that_are_not_the_two_sides():
    with pytest.raises(ValueError, match=r"bimanual wires the arms \['left', 'right'\], got \['left', 'middle'\]"):
        embodiment.bimanual('bimanual', {keys.LEFT_ARM: MagicMock(), 'middle': MagicMock()}, {})


TROSSEN_D405_SERIALS = {
    keys.EXTERIOR_IMAGE: (camera.TROSSEN_TOP_D405_SERIAL_ENV, '51'),
    keys.EXTERIOR_IMAGE_2: (camera.TROSSEN_BOTTOM_D405_SERIAL_ENV, '52'),
    keys.WRIST_LEFT_IMAGE: (camera.TROSSEN_WRIST_LEFT_D405_SERIAL_ENV, '53'),
    keys.WRIST_RIGHT_IMAGE: (camera.TROSSEN_WRIST_RIGHT_D405_SERIAL_ENV, '54'),
}


def test_the_trossen_mounts_an_arm_on_each_side_and_records_a_d405_for_each_camera(monkeypatch: pytest.MonkeyPatch):
    for serial_env, serial in TROSSEN_D405_SERIALS.values():
        monkeypatch.setenv(serial_env, serial)

    built = embodiment.trossen.instantiate()

    arms = [system for system in built.control_systems if isinstance(system, trossen_driver.Robot)]
    turn = np.sqrt(0.5)
    np.testing.assert_allclose(
        [mount_vector(arm.base_pose) for arm in arms],
        [[0.35, 0.44, 0.30, turn, 0.0, 0.0, -turn], [0.35, -0.44, 0.30, turn, 0.0, 0.0, turn]],
    )
    left, right = arms
    assert built.static_meta[eval_keys.MOUNTS] == {
        keys.arm_signal(keys.JOINTS, keys.LEFT_ARM): mount_vector(left.base_pose),
        keys.arm_signal(keys.JOINTS, keys.RIGHT_ARM): mount_vector(right.base_pose),
    }
    for name, (_, serial) in TROSSEN_D405_SERIALS.items():
        source = built.observations[name].source.owner
        assert isinstance(source, LinuxVideo)
        assert source.device_path == camera.D405_COLOR_DEVICE.format(serial=serial)
    arm_channels = {keys.arm_channel(eval_keys.ARM, side) for side in keys.BIMANUAL_ARMS}
    assert set(built.ready_handlers) == {*arm_channels, *TROSSEN_D405_SERIALS}
    rig = trossen_eval.bimanual.override(embodiment=built).instantiate()
    assert set(rig.tasks()[0].prepare_args) == set(built.prepare_handlers)


def test_each_trossen_arm_takes_the_settings_of_its_config(monkeypatch: pytest.MonkeyPatch):
    taken: dict[str, dict[str, object]] = {}

    def robot(ip: str, *_: object, **settings: object) -> MagicMock:
        names = ('heat_limits', 'pace', 'park_after_idle_s', 'gripper_force_cap_n', 'rest_tolerance_rad')
        taken[ip] = {name: settings[name] for name in names}
        return MagicMock()

    monkeypatch.setattr(trossen_driver, 'Robot', robot)
    rig = {
        'heat_limits.rotor_stop_c': 75.0,
        'pace.move_speed': 0.3,
        'park_after_idle_s': 30.0,
        'gripper_force_cap_n': 12.0,
        'rest_tolerance_rad': 0.07,
    }
    embodiment.trossen.override(cameras={}, **rig).instantiate()

    expected = {
        'heat_limits': trossen_heat.HeatLimits(rotor_stop_c=75.0, mos_stop_c=80.0, resume_c=60.0),
        'pace': trossen_pace.PaceLimits(move_speed=0.3),
        'park_after_idle_s': 30.0,
        'gripper_force_cap_n': 12.0,
        'rest_tolerance_rad': 0.07,
    }
    assert taken == {'192.168.1.4': expected, '192.168.1.5': expected}
    assert roboarm.trossen_heat_limits.instantiate() == trossen_heat.DEFAULT_HEAT_LIMITS
    assert roboarm.trossen_pace.instantiate() == trossen_pace.DEFAULT_PACE_LIMITS


def test_the_rig_config_of_a_trossen_arm_records_each_heat_level_speed_limit_and_idle_park_time_with_no_override():
    trossen = rig_config_meta(embodiment.trossen)[eval_keys.RIG_CONFIG]
    yam = rig_config_meta(embodiment.yam_bimanual)[eval_keys.RIG_CONFIG]

    assert {trossen['heat_limits'][level] for level in ('rotor_stop_c', 'mos_stop_c', 'resume_c')} == {80.0, 60.0}
    assert trossen['pace']['move_speed'] == trossen_pace.DEFAULT_PACE_LIMITS.move_speed
    assert trossen['park_after_idle_s'] == yam['park_after_idle_s'] == 60.0


def test_the_trossen_arms_park_when_idle_only_between_episodes(monkeypatch: pytest.MonkeyPatch):
    for serial_env, serial in TROSSEN_D405_SERIALS.values():
        monkeypatch.setenv(serial_env, serial)

    built = embodiment.trossen.instantiate()

    left, right = (system for system in built.control_systems if isinstance(system, trossen_driver.Robot))
    assert built.idle_park_inputs == (left.idle_park_on, right.idle_park_on)


YAM_ZED_MODELS = {
    keys.EXTERIOR_IMAGE: 'zed_x',
    keys.WRIST_LEFT_IMAGE: 'zed_xone_gs',
    keys.WRIST_RIGHT_IMAGE: 'zed_xone_gs',
}
FRANKA_ZED_SERIAL_ENVS = (
    camera.FRANKA_WRIST_ZED_SERIAL_ENV,
    camera.FRANKA_LEFT_ZED_SERIAL_ENV,
    camera.FRANKA_RIGHT_ZED_SERIAL_ENV,
)
FRANKA_FAKES = {'robot_arm': roboarm.franka_fake, 'gripper': gripper.robotiq_fake}


@pytest.mark.parametrize(
    ('rig', 'models'),
    [
        (embodiment.yam_bimanual, YAM_ZED_MODELS),
        (embodiment.yam_bimanual_yambox, YAM_ZED_MODELS),
        (embodiment.yam_bimanual_yambox_d405, dict.fromkeys(D405_SERIALS, 'realsense_d405')),
        (embodiment.trossen, dict.fromkeys(TROSSEN_D405_SERIALS, 'realsense_d405')),
        (embodiment.droid.override(**FRANKA_FAKES), {keys.WRIST_IMAGE: 'zed_m', keys.EXTERIOR_IMAGE: None}),
        (
            embodiment.droid_3cam.override(**FRANKA_FAKES),
            {keys.WRIST_IMAGE: 'zed_m', keys.EXTERIOR_IMAGE: None, keys.EXTERIOR_IMAGE_2: None},
        ),
    ],
    ids=['yam_bimanual', 'yam_bimanual_yambox', 'yam_bimanual_yambox_d405', 'trossen', 'droid', 'droid_3cam'],
)
def test_the_statics_of_each_rig_name_the_model_of_each_camera(
    monkeypatch: pytest.MonkeyPatch, rig: cfn.Config, models: dict[str, str | None]
):
    for serial_env, serial in (*D405_SERIALS.values(), *TROSSEN_D405_SERIALS.values()):
        monkeypatch.setenv(serial_env, serial)
    for serial_env in FRANKA_ZED_SERIAL_ENVS:
        monkeypatch.setenv(serial_env, '11')
    monkeypatch.delenv(camera.FRANKA_ZED_DRIVER_ENV, raising=False)
    monkeypatch.delenv(camera.FRANKA_ZED_DEPTH_MODE_ENV, raising=False)
    monkeypatch.setattr(yam_driver, 'Robot', MagicMock())

    cameras = rig.instantiate().static_meta[CAMERAS]

    assert {name: meta['model'] for name, meta in cameras.items()} == models


def test_a_point_ahead_of_each_trossen_arm_lies_between_the_arms():
    """The arms face each other across the table, so the point 0.2 m ahead of each arm base is 0.2 m in from it."""
    built = embodiment.trossen.override(cameras={}).instantiate()
    arms = [system for system in built.control_systems if isinstance(system, trossen_driver.Robot)]
    ahead = geom.Transform3D(translation=np.array([0.2, 0.0, 0.1]))

    for arm, world in zip(arms, ([0.35, 0.24, 0.40], [0.35, -0.24, 0.40]), strict=True):
        np.testing.assert_allclose((arm.base_pose * ahead).translation, world, atol=1e-12)
        target = CartesianPosition(geom.Transform3D(translation=np.array(world)))
        in_base = in_base_frame(target, arm.base_pose)
        assert isinstance(in_base, CartesianPosition)
        np.testing.assert_allclose(in_base.pose.translation, ahead.translation, atol=1e-12)


def test_each_trossen_trial_moves_both_arms_to_the_nominal_pose_with_the_grippers_open():
    tasks = bimanual_trials(roboarm.TROSSEN_NOMINAL_JOINTS, 'fold the towel', 60.0, 2)

    for task in tasks:
        for side in keys.BIMANUAL_ARMS:
            arm = task.prepare_args[keys.arm_channel(eval_keys.ARM, side)]
            np.testing.assert_array_equal(arm.positions, roboarm.TROSSEN_NOMINAL_JOINTS)
            assert task.prepare_args[keys.arm_channel(eval_keys.GRIPPER, side)] == 0.0


def test_the_trossen_arms_keep_apart_on_their_travels_from_rest_to_the_nominal_pose():
    """Each arm travels in a straight joint line, and the two travels can run out of step, so every point of one travel
    is checked against every point of the other."""
    sk = pytest.importorskip('shared_kinematics')
    model = sk.load_arm(
        bundled_trossen_model()[roboarm_keys.URDF],
        sk.arm_table('wxai'),
        sk.gripper_table('wxai_v0_follower'),
        [],
        gripper_self_pairs=True,
    )
    built = embodiment.trossen.override(cameras={}).instantiate()
    left, right = (
        sk.guard(sk.ArmModel(model.chain, model.bodies, model.self_collision, arm.base_pose.as_matrix), None)
        for arm in built.control_systems
        if isinstance(arm, trossen_driver.Robot)
    )
    rest, nominal = TROSSEN_REST_JOINTS, np.asarray(roboarm.TROSSEN_NOMINAL_JOINTS)
    travel = [rest + s * (nominal - rest) for s in np.linspace(0.0, 1.0, 11)]

    gap = min(
        other.clearance
        for q_left in travel
        for q_right in travel
        for other in left.distances(q_left, [right.capsules_at(q_right)]).others
    )
    assert gap >= 0.10


def test_serializers_command_serializes_each_command_channel_as_its_embodiment_does(monkeypatch):
    """A shadow of ``Dagger`` goes through ``Serializers.command``, and the rig's command goes through its channel."""
    monkeypatch.setattr(yam_driver, 'Robot', MagicMock())
    rigs = {
        embodiment.droid.target: embodiment.droid_fake.instantiate(),
        embodiment.yam.target: embodiment.yam.target(MagicMock(), cameras={}),
        embodiment.yam_bimanual.target: embodiment.yam_bimanual.target(
            'can0',
            'can1',
            mounts=dict.fromkeys(keys.BIMANUAL_ARMS, [0.0, 0.0, 0.0]),
            compensation=MagicMock(),
            gripper_force_cap_n=None,
            cameras={},
            park_after_idle_s=None,
            park_tuning=MagicMock(),
            move_tuning=MagicMock(),
            grasp_tuning=MagicMock(),
            box=dict.fromkeys(keys.BIMANUAL_ARMS),
            clip_self_collision=True,
            slide_along_sides=False,
            slide_approach_per_s=None,
            keep_arms_apart=False,
            slide_along_own_links=False,
            heat_limits=MagicMock(),
            joint1_range=dict.fromkeys(keys.BIMANUAL_ARMS),
            stream=MagicMock(),
            motion=MagicMock(),
            obstacles=MagicMock(),
            attachments=(),
        ),
        embodiment.trossen.target: embodiment.trossen.target(
            '192.168.1.5',
            '192.168.1.4',
            mounts=dict.fromkeys(keys.BIMANUAL_ARMS, [0.0, 0.0, 0.0]),
            guard=dict.fromkeys(keys.BIMANUAL_ARMS),
            park_after_idle_s=None,
            heat_limits=MagicMock(),
            pace=MagicMock(),
            gripper_force_cap_n=None,
            rest_tolerance_rad=0.05,
            cameras={},
        ),
        embodiment.bimanual: embodiment.bimanual('bimanual', {side: MagicMock() for side in keys.BIMANUAL_ARMS}, {}),
        embodiment.mujoco_franka: embodiment.mujoco_franka(MagicMock(), {}),
    }
    factories = {value.target for value in vars(embodiment).values() if isinstance(value, cfn.Config)}
    factories |= {f for f in vars(embodiment).values() if inspect.isfunction(f) and f.__module__ == embodiment.__name__}
    assert factories == rigs.keys()
    pose = geom.Transform3D(translation=np.array([0.1, 0.2, 0.3]))
    commands = (
        CartesianPosition(pose, mode=PositionControl(stiffness=(5.0, 6.0))),
        CartesianDelta(pose),
        JointPosition(np.array([0.1, 0.2])),
        JointDelta(np.array([0.3]), mode=PositionControl()),
    )
    for rig in rigs.values():
        for name, channel in rig.commands.items():
            if channel.serializer is None:
                for value in (0.5, np.array([1.0, 2.0])):
                    assert Serializers.command(value) is value, name
            else:
                for command in commands:
                    np.testing.assert_equal(Serializers.command(command), channel.serializer(command), err_msg=name)


def test_the_rig_config_of_each_rig_holds_its_settings_and_the_defaults_as_a_static_value():
    for config in (
        embodiment.droid_3cam,
        embodiment.yam_bimanual,
        embodiment.yam_bimanual_yambox,
        embodiment.yam_bimanual_yambox_d405,
    ):
        ((name, rendered),) = rig_config_meta(config).items()

        assert name == eval_keys.RIG_CONFIG
        assert _is_valid_static_value(rendered)
        assert rendered['@target'] == f'@{config.target.__module__}.{config.target.__name__}'
    franka = rig_config_meta(embodiment.droid_3cam)[eval_keys.RIG_CONFIG]['robot_arm']
    assert franka['ip'] == '172.168.0.2'
    assert franka['relative_dynamics_factor'] == 0.2
    assert 'brake_after_idle_s' in franka  # a default that the config does not set


# It repeats its own start so a secret scanner reads it as a fixture.
SECRET = 'Zx9QvT7Zx9Qv'


def _client(host: str, headers: dict, token: str, api_key: str, password: str, retries: int = 3):
    return host, headers, token, api_key, password, retries


def test_the_rig_config_redacts_each_value_that_a_secret_name_holds():
    client = cfn.Config(_client, host='10.0.0.7', headers={'Modal-Key': SECRET}, token=SECRET)
    config = cfn.Config(apply_rig, client=client.override(api_key=SECRET, password=SECRET), name='bench')

    rendered = rig_config_meta(config)[eval_keys.RIG_CONFIG]

    assert rendered['client'] == {
        '@target': f'@{__name__}._client',
        'host': '10.0.0.7',
        'headers': '<redacted>',
        'token': '<redacted>',
        'api_key': '<redacted>',
        'password': '<redacted>',
        'retries': 3,
    }
    assert SECRET not in repr(rendered)


class _Mode(Enum):
    FAST = 'fast'


def apply_rig(client, name: str, calibration=None, mode=_Mode.FAST, root=Path('/data'), codec=LinuxVideo):
    return client, name, calibration, mode, root, codec


def test_the_rig_config_writes_each_value_as_json_data():
    config = cfn.Config(apply_rig, client=None, name='bench', calibration=np.eye(2))

    rendered = rig_config_meta(config)[eval_keys.RIG_CONFIG]

    assert rendered['calibration'] == [[1.0, 0.0], [0.0, 1.0]]
    assert rendered['mode'] == 'fast'
    assert rendered['root'] == '/data'
    assert rendered['codec'] == f'@{LinuxVideo.__module__}.{LinuxVideo.__qualname__}'
    assert _is_valid_static_value(rendered)
