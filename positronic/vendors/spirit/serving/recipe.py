"""Spirit's DROID codecs and scheduling, described for the client."""

from positronic_model_server.spec import component, parallel, sequence

from . import keys

# rules-allow: hardcoded-keys — standalone wire form, pinned to DROID_IMPEDANCE by test_droid_control_mode.
DROID_CONTROL_MODE = {
    'type': 'impedance',
    'kq': [40.0, 30.0, 50.0, 25.0, 35.0, 25.0, 10.0],
    'kqd': [4.0, 6.0, 5.0, 5.0, 3.0, 2.0, 1.0],
    'kx': [400.0, 400.0, 400.0, 15.0, 15.0, 15.0],
    'kxd': [37.0, 37.0, 37.0, 2.0, 2.0, 2.0],
    'frame': [0.0, 0.0, -0.155, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
}
# DROID records its poses at the flange, 155 mm short of the grip point on the flange axis: `models.DROID_EE_FRAME`.
# rules-allow: hardcoded-keys — standalone wire form, pinned to DROID_EE_FRAME by test_droid_frame.
DROID_FRAME = [0.0, 0.0, -0.155, 1.0, 0.0, 0.0, 0.0]


def droid_cameras() -> dict[str, str]:
    return {
        keys.CAM_HIGH: keys.EXTERIOR_IMAGE,
        keys.CAM_LEFT_WRIST: keys.WRIST_IMAGE,
        keys.CAM_RIGHT_WRIST: keys.EXTERIOR_IMAGE_2,
    }


def inference(image_mappings: dict[str, str]) -> dict:
    """Send the views, the flange pose, the grip and the task; read flange pose targets and a grip target."""
    return sequence(
        component(
            'change_ee_frame',
            site=keys.GRIPPER_SITE,
            transform=DROID_FRAME,
            keys=[keys.EE_POSE, keys.TARGET_EE_POSE, keys.ROBOT_COMMAND],
        ),
        parallel(
            sequence(
                component(
                    'select_observation_fields',
                    mapping={**image_mappings, keys.EE_POSE: keys.EE_POSE, keys.GRIP: keys.GRIP, keys.TASK: keys.TASK},
                ),
                component(
                    'transform_images',
                    width=keys.VIEW_SIZE[0],
                    height=keys.VIEW_SIZE[1],
                    mode='stretch',
                    paths=[[name] for name in keys.CAMERAS],
                ),
            ),
            sequence(
                component('set_control_mode', mode=DROID_CONTROL_MODE),
                component(
                    'absolute_position_action',
                    tgt_ee_pose_key=keys.TARGET_EE_POSE,
                    tgt_grip_key=keys.TARGET_GRIP,
                    rotation_rep='quat',
                ),
            ),
        ),
        component('split_action_chunk'),
    )


def client_stack(
    *, fps: float, horizon_sec: float | None, image_mappings: dict[str, str], compress_images: bool, jpeg_quality: int
) -> dict:
    parts = [
        component('trajectory_player', replan_on_error=True),
        component(
            'inference_schedule',
            fps=fps,
            request_timing={'reference': 'before_end'},
            merge={'start': 'after_previous', 'horizon_sec': horizon_sec},
            latency_estimate=0.0,
        ),
        inference(image_mappings),
        component('metadata', values={keys.ACTION_FPS: fps}),
    ]
    if compress_images:
        parts.append(component('encode_images', quality=jpeg_quality))
    return sequence(*parts)
