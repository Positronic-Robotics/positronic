from pathlib import Path

import configuronic as cfn

from positronic import keys
from positronic.drivers.roboarm.models import bundled_franka_model
from positronic.eval import Embodiment
from positronic.simulator.env_server.proxy import RemoteEnvControlSystem, remote_embodiment
from positronic.simulator.robolab import keys as robolab_keys
from positronic.simulator.robolab.adapter import RobolabDroidAdapter, RobolabRobot

# The one camera set of the robot.
WRIST_AND_EXTERIOR = 'wrist_and_exterior'
_CAMERAS = {robolab_keys.WRIST_CAMERA: keys.WRIST_IMAGE, robolab_keys.OVER_SHOULDER_LEFT_CAMERA: keys.EXTERIOR_IMAGE}


def _camera_dict(cameras: str) -> dict[str, str]:
    if cameras != WRIST_AND_EXTERIOR:
        raise ValueError(f'the one-arm robot has the camera set {WRIST_AND_EXTERIOR!r}, not {cameras!r}')
    return {logical: name for name, logical in _CAMERAS.items()}


def _embodiment(proxy: RemoteEnvControlSystem, camera_dict: dict[str, str]) -> Embodiment:
    return remote_embodiment(
        proxy, camera_dict, descriptor='remote.robolab.one_arm', static_meta=bundled_franka_model()
    )


arm = cfn.Config(
    RobolabRobot,
    env='one_arm_env:OneArmEnv',
    env_dir=Path(__file__).parent / 'server',
    default_cameras=WRIST_AND_EXTERIOR,
    camera_dict=_camera_dict,
    adapter=RobolabDroidAdapter,
    embodiment=_embodiment,
)
