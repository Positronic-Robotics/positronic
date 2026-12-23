import socket
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from positronic_model_server.serialization import deserialize, serialize
from positronic_wire import wire

from positronic import keys
from positronic.policy.codecs import ACTION
from positronic.vendors.foveavla import Stage, codecs
from positronic.vendors.foveavla import model as model_module
from positronic.vendors.foveavla.model import FoveaVLAModel, FoveaVLAServer

ACTIONS = np.arange(16 * 8, dtype=np.float32).reshape(16, 8) / 100
# Part of the metadata that FoveaVLA's server sends for FoveaVLA-Single (``training/config.py``), as msgpack carries it.
METADATA = {
    'model_name': 'FoveaVLA-Single',
    'action_space': 'joint_position',
    'requires_wrist_camera': False,
    'droid_exterior_views': ['physical_left'],
    'future_bbox_horizon': 8,
    'future_bbox_views': ['physical_left'],
    'foveal_context_scale': 1.5,
    'foveal_context_format': 'direct_v2.2.0',
    'requires_metric_depth': True,
    'requires_fast_foundation_stereo_pair': True,
    'fast_foundation_online_input_contract': 'rectified_rgb_pair_fx_baseline_and_direct_roi_crop_v1',
    'fast_foundation_repository_commit': 'a290ba04c1b3ad1ec41a33974a157b2917b624d4',
    'fast_foundation_checkpoint_sha256': '7aee85948373da62b0503c2542507129a3e7cab9d97d10e6790d89512a7db214',
    'fast_foundation_input_resolution': [640, 360],
}
Answer = tuple[str, str, Any]


def box(x1: float, y1: float, x2: float, y2: float, valid: bool = True) -> Answer:
    payload = {'future_interaction_box': np.array([x1, y1, x2, y2], np.float32), 'future_interaction_box_valid': valid}
    return 'future_bbox', 'result', payload


class FakeFoveaVLA(wire.ClientConnection):
    """One connection to FoveaVLA's server: it answers each staged request with its actions, then with a box."""

    def __init__(self, boxes: Iterable[Answer], metadata: dict):
        self.requests: list[dict] = []
        # The stage of each answer that the client read.
        self.read: list[Stage] = []
        self.closed = False
        self._boxes = iter(boxes)
        self._frames = [serialize(metadata)]

    def send(self, message: bytes, timeout: float | None = None) -> None:
        envelope = deserialize(message)
        assert envelope['__openpi_request_kind__'] == 'staged_inference'
        self.requests.append(envelope['observation'])
        for stage, field, payload in (('actions', 'result', {'actions': ACTIONS}), next(self._boxes)):
            answer = {'request_id': envelope['request_id'], 'stage': stage, field: payload}
            self._frames.append(serialize({'__openpi_response_kind__': 'staged_inference', **answer}))

    def recv(self, timeout: float | None = None) -> bytes:
        frame = self._frames.pop(0)
        if (stage := deserialize(frame).get('stage')) is not None:
            self.read.append(Stage(stage))
        return frame

    def close(self, timeout: float | None = None) -> str:
        self.closed = True
        return 'closed'


class FakeServer(FoveaVLAServer):
    """FoveaVLA's server, which answers each session's requests with ``boxes`` in turn."""

    def __init__(self, *boxes: Answer, metadata: dict = METADATA):
        super().__init__(Path('FoveaVLA'), Path('checkpoints/foveavla_single'), port=0, mem_fraction=0.7)
        self._boxes, self._metadata = boxes, metadata
        self.connections: list[FakeFoveaVLA] = []

    def dial(self) -> FakeFoveaVLA:
        self.connections.append(FakeFoveaVLA(self._boxes, self._metadata))
        return self.connections[-1]

    def stop(self) -> None:
        pass


def call(model: FoveaVLAModel, obs: dict, session_id: str = 'a') -> list[dict]:
    return model(codecs.droid.instantiate().encode(obs), session_id=session_id)


def crop_of(source: np.ndarray, square: tuple[int, int, int, int]) -> np.ndarray:
    """The square of ``source``, with black outside the frame, at 224x224 by area averaging."""
    left, top, right, bottom = square
    height, width = source.shape[:2]
    canvas = np.zeros((bottom - top, right - left, 3), np.uint8)
    canvas[max(-top, 0) : min(bottom, height) - top, max(-left, 0) : min(right, width) - left] = source[
        max(top, 0) : bottom, max(left, 0) : right
    ]
    return cv2.resize(canvas, (224, 224), interpolation=cv2.INTER_AREA)


def test_a_request_carries_the_fields_of_foveavla_droid_client(rig_obs: dict):
    fake = FakeServer(box(0.4, 0.4, 0.5, 0.5))
    call(FoveaVLAModel(fake, 1.0, {}), rig_obs)

    assert set(fake.connections[0].requests[0]) == {
        'observation/joint_position',
        'observation/gripper_position',
        'prompt',
        'observation/exterior_image_1_left',
        'observation/foveal_image',
        *(f'observation/fast_foundation_{name}' for name in ('left_rgb', 'right_rgb', 'source_size', 'fx')),
        *(f'observation/fast_foundation_{name}' for name in ('baseline_m', 'crop_bbox')),
    }


def test_the_first_request_of_a_session_has_the_full_view_as_its_foveal_crop_and_no_crop_box(rig_obs: dict):
    fake = FakeServer(box(0.4, 0.4, 0.5, 0.5))
    call(FoveaVLAModel(fake, 1.0, {}), rig_obs)

    request = fake.connections[0].requests[0]
    np.testing.assert_array_equal(request['observation/foveal_image'], request['observation/exterior_image_1_left'])
    assert request['observation/fast_foundation_crop_bbox'] is None


@pytest.mark.parametrize(
    'predicted, square',
    [
        (box(0.4, 0.4, 0.5, 0.5), (480, 228, 672, 420)),  # 1.5 times the box, around its center
        (box(0.95, 0.9, 1.0, 1.0), (1172, 612, 1280, 720)),  # shifted into the frame
        (box(0.0, 0.0, 0.7, 0.1), (0, -560, 1280, 720)),  # taller than the frame, with black above
    ],
)
def test_a_request_is_cropped_around_the_box_that_its_session_predicted_last(
    rig_obs: dict, predicted: Answer, square: tuple[int, int, int, int]
):
    fake = FakeServer(predicted, predicted)
    model = FoveaVLAModel(fake, 1.0, {})
    for _ in range(2):
        call(model, rig_obs)

    request = fake.connections[0].requests[1]
    assert request['observation/fast_foundation_crop_bbox'] == list(square)
    np.testing.assert_array_equal(request['observation/foveal_image'], crop_of(rig_obs[keys.EXTERIOR_IMAGE], square))


def test_each_session_crops_around_its_own_box(rig_obs: dict):
    fake = FakeServer(box(0.4, 0.4, 0.5, 0.5), box(0.4, 0.4, 0.5, 0.5))
    model = FoveaVLAModel(fake, 1.0, {})
    for session_id in ('a', 'b', 'a'):
        call(model, rig_obs, session_id)
    model.end_session('a')
    call(model, rig_obs, 'a')

    first, second, third = fake.connections
    assert [request['observation/fast_foundation_crop_bbox'] for request in first.requests] == [
        None,
        [480, 228, 672, 420],
    ]
    assert second.requests[0]['observation/fast_foundation_crop_bbox'] is None
    assert first.closed and third.requests[0]['observation/fast_foundation_crop_bbox'] is None


def test_an_invalid_or_failed_box_leaves_the_last_valid_box(rig_obs: dict):
    failed = ('error', 'error', 'Traceback: the box decode failed')
    unordered, unsure = box(0.6, 0.4, 0.5, 0.5), box(0.5, 0.4, 0.6, 0.5, valid=False)
    fake = FakeServer(box(0.4, 0.4, 0.5, 0.5), failed, unordered, unsure, box(0.5, 0.4, 0.6, 0.5))
    model = FoveaVLAModel(fake, 1.0, {})
    for _ in range(5):
        call(model, rig_obs)

    squares = [request['observation/fast_foundation_crop_bbox'] for request in fake.connections[0].requests]
    assert squares == [None] + [[480, 228, 672, 420]] * 4


def test_the_model_answers_each_step_of_the_chunk_and_states_the_served_model(rig_obs: dict):
    model = FoveaVLAModel(FakeServer(box(0.4, 0.4, 0.5, 0.5)), 1.0, {})

    steps = call(model, rig_obs)

    np.testing.assert_array_equal(np.stack([step[ACTION] for step in steps]), ACTIONS)
    assert model.meta()['model_name'] == 'FoveaVLA-Single'


def test_a_server_that_does_not_serve_foveavla_single_is_refused(rig_obs: dict):
    fake = FakeServer(box(0.4, 0.4, 0.5, 0.5), metadata={**METADATA, 'foveal_context_scale': 2.0})

    with pytest.raises(ValueError, match='foveal_context_scale'):
        call(FoveaVLAModel(fake, 1.0, {}), rig_obs)
    assert fake.connections[0].closed


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[list[str], Path]]:
    """The command and the working directory of each server that starts. No process runs, and each one is ready."""
    started: list[tuple[list[str], Path]] = []

    def popen(command: list[str], cwd: Path, env: dict[str, str]) -> SimpleNamespace:
        started.append((command, cwd))
        return SimpleNamespace(poll=lambda: None, returncode=None)

    monkeypatch.setattr(model_module.subprocess, 'Popen', popen)
    monkeypatch.setattr(model_module, 'wait_for_subprocess_ready', lambda *args, **kwargs: None)
    return started


def test_a_relative_foveavla_root_runs_the_server_from_that_checkout(
    started: list[tuple[list[str], Path]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.chdir(tmp_path)

    FoveaVLAServer(Path('FoveaVLA'), Path('checkpoints/foveavla_single'), port=0, mem_fraction=0.7).start()

    [(command, cwd)] = started
    # The child resolves a relative project in its working directory, and the parent resolves that in its own.
    project = tmp_path / cwd / command[command.index('--project') + 1]
    assert project == tmp_path / 'FoveaVLA'


def test_a_port_that_another_server_listens_on_is_refused_before_foveavla_starts(started: list[tuple[list[str], Path]]):
    with socket.create_server(('0.0.0.0', 0)) as occupant:
        port = occupant.getsockname()[1]
        with pytest.raises(OSError, match=f'{port}.*Address already in use'):
            FoveaVLAServer(Path('FoveaVLA'), Path('checkpoints/foveavla_single'), port, mem_fraction=0.7).start()
    assert not started
