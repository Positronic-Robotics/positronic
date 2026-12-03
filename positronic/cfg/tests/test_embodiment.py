import subprocess
import sys

from positronic import keys
from positronic.cfg import embodiment
from positronic.cfg.hardware import camera, roboarm
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.tests import vendor_stubs
from positronic.eval import keys as eval_keys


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


def test_loading_the_configs_imports_no_yam_code():
    probe = (
        'import sys, positronic.cfg.embodiment, positronic.cfg.hardware.roboarm; '
        "print(sorted(m for m in sys.modules if m.startswith('positronic.drivers.roboarm.yam')))"
    )
    loaded = subprocess.run([sys.executable, '-c', probe], capture_output=True, text=True, check=True).stdout
    assert loaded.strip() == '[]'
