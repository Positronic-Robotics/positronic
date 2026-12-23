from pathlib import Path

import numpy as np
import pytest

from positronic import keys
from positronic.offboard.tests.deployment_snapshot import check_snapshots, snapshot, textured_frame
from positronic.policy.codecs import ACTION
from positronic.vendors.molmoact2 import server


@pytest.mark.parametrize('pipeline', [server.droid, server.droid_3cam, server.yam_bimanual])
def test_every_pipeline_asks_the_client_for_jpeg_frames(pipeline):
    assert pipeline.instantiate().compress_images is True


def test_each_command_and_session_query_keeps_the_model_input_the_commands_and_the_metadata():
    sessions = {
        **{name: (name, {}) for name in server.COMMANDS},
        'other_exterior': (
            'droid',
            {'codec.obs.camera_keys': [keys.EXTERIOR_IMAGE_2, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE]},
        ),
        'first_view_again': (
            'droid',
            {'codec.obs.camera_keys': [keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE]},
        ),
        'grip_and_schedule': (
            'droid_3cam',
            {'codec.binarize_grip': ['grip'], 'codec.flip_grip': True, 'fps': 10.0, 'compress_images': False},
        ),
    }
    rng = np.random.default_rng(0)
    cameras = (
        keys.EXTERIOR_IMAGE,
        keys.EXTERIOR_IMAGE_2,
        keys.WRIST_IMAGE,
        keys.WRIST_LEFT_IMAGE,
        keys.WRIST_RIGHT_IMAGE,
    )
    obs = {
        keys.JOINTS: rng.uniform(-1, 1, 7),
        keys.GRIP: rng.uniform(),
        **{keys.arm_signal(keys.JOINTS, arm): rng.uniform(-1, 1, 6) for arm in keys.BIMANUAL_ARMS},
        **{keys.arm_channel(keys.GRIP, arm): rng.uniform() for arm in keys.BIMANUAL_ARMS},
        **{name: textured_frame(6, 9, seed) for seed, name in enumerate(cameras)},
        keys.TASK: 'pick up the bowl',
    }
    one_arm = [{ACTION: rng.uniform(0, 1, 8).astype(np.float32)} for _ in range(2)]
    two_arms = [
        {keys.arm_channel(ACTION, arm): rng.uniform(0, 1, 7).astype(np.float32) for arm in keys.BIMANUAL_ARMS}
        for _ in range(2)
    ]

    check_snapshots(
        Path(__file__).with_name('deployments.json'),
        {
            name: snapshot(
                server.COMMANDS[command].kwargs['pipeline'].override_data(**query).instantiate(),
                obs,
                two_arms if command == 'yam_bimanual' else one_arm,
            )
            for name, (command, query) in sessions.items()
        },
    )
