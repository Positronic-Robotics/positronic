import itertools
import json
import logging
import os
import re
import socket
import threading
import time
import types
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from positronic_model_server import keys as server_keys
from positronic_model_server.protocol import (
    AUTH_HEADER,
    META,
    OBSERVATION,
    PROTOCOL_VERSION,
    RESULT,
    SESSION_ID,
    STATUS,
    ProtocolVersion,
    ServerStatus,
    bearer,
)
from positronic_model_server.serialization import deserialise, encode_jpeg, serialise
from positronic_model_server.server import ModelServer
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.websocket_wire import ServedUnixSocket
from positronic_wire import registry, wire
from positronic_wire.websocket import WebsocketUnixClientWire
from positronic_wire.wire import SESSION_PATH, HostPortAddress, UnixSocketAddress
from websockets.sync import client as ws_client
from websockets.sync.client import unix_connect

import pimm
import positronic.cfg.policy
import positronic.cfg.simulator
from pimm.shared_memory import NumpySMAdapter
from pimm.tests.testing import Passive
from pimm.world import SystemClock
from positronic import geom, keys, telemetry
from positronic.cfg.hardware.roboarm import DROID_IMPEDANCE
from positronic.dagger.hold import StepLimit, SwitchHold
from positronic.dataset.episode import Episode
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter
from positronic.dataset.serializers import Serializers
from positronic.dataset.transforms.image import Resample, ResizeMode, transform_frame
from positronic.drivers import webxr
from positronic.drivers.camera import CAMERA_MATRIX, EYE_SIZE, StereoSource
from positronic.drivers.pedal import PedalPosition
from positronic.drivers.roboarm import RobotStatus
from positronic.drivers.roboarm.command import ControlModeType
from positronic.drivers.roboarm.ik import ee_frames
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.drivers.webxr import LEFT, RIGHT, STATE_PATH, ControllerButtons, WebXR
from positronic.eval import Embodiment, InferenceCharge, Observation, Task
from positronic.eval import keys as eval_keys
from positronic.offboard.client import DEFAULT_OPEN_TIMEOUT, LIVE_FRAME_TIMEOUT_S, InferenceClient
from positronic.policy import keys as policy_keys
from positronic.policy.base import Policy, PolicyEnd, PolicyGenerator, PolicyRun, Runtime, Step
from positronic.policy.codecs import EncodeImages, EncodeInBackground, EncodeVideo, EndCommand, TransformImages
from positronic.policy.codecs.image import opencv_jpeg
from positronic.policy.codecs.metadata import ACTION
from positronic.policy.control import CONTROL_LAST_HELP_ANSWER, CONTROL_SOURCE, CONTROL_WAITING_HELP, NO_SOURCE
from positronic.policy.dagger import BASE, MANAGER, Dagger
from positronic.policy.episode_log import EpisodeLog
from positronic.policy.executor import Executor
from positronic.policy.harness import Harness, Rollout
from positronic.policy.help import AnswerPress, Help, HelpAnswer, HelpKind, HelpOutcome, HelpResult, WaitingHelp
from positronic.policy.keys import ANSWER, END
from positronic.policy.processors import EndOnField, HoldLatestCommands
from positronic.policy.remote import RemotePolicy, declared_stack
from positronic.policy.sequential import Sequential
from positronic.policy.spec import from_spec
from positronic.policy.tests.fakes import start_policy
from positronic.teleop import command, protocol
from positronic.teleop import service as service_module
from positronic.teleop.clutch import CONTROLLER_AXES, OperatorPosition, Tracker
from positronic.teleop.controls import Control, ControlSample
from positronic.teleop.leader import LINK_THREAD_NAME
from positronic.teleop.protocol import HOLD, VIEW_SIZE, TeleopInput, session_query
from positronic.teleop.service import (
    HEADSET_LAYOUT,
    OTHERS_WIDTH,
    WINDOW_CONTROL_NAMES,
    Badge,
    Button,
    CameraState,
    ControlMap,
    Event,
    HeadsetControls,
    NoLeaderTrial,
    Phase,
    ReadyAnswer,
    TeleopModel,
    TeleopService,
    TrialState,
)
from positronic.teleop.stereo import StereoFeed, connect_stereo_feed, connect_stereo_source
from positronic.teleop.tests.conftest import FOLLOWER_JOINTS, HOLD_SEC, TeleopConnection, _Leader, _SkippingTime
from positronic.teleop.window import Window, window_app
from positronic.tests import testing_inference
from positronic.tests.testing_coutils import ManualCommandReceiver, MutableShouldStop, RecordingEmitter
from positronic.tests.testing_inference import PageOperator, free_port
from positronic.utils import package_assets_path
from positronic.wire import wire_embodiment

HAND = geom.Transform3D(np.array([0.1, 0.2, 1.0]), geom.Rotation.identity)
LEFT_HAND = geom.Transform3D(np.array([-0.3, 0.2, 1.0]), geom.Rotation.identity)
ROBOT_POSE = geom.Transform3D(np.array([0.4, 0.0, 0.3]), geom.Rotation.from_quat([0.0, 1.0, 0.0, 0.0]))
OBS = {
    keys.EE_POSE: ROBOT_POSE.as_vector(geom.Rotation.Representation.QUAT),
    keys.GRIP: 0.0,
    keys.TASK: 'pick up the cube',
    keys.EXTERIOR_IMAGE: np.full((48, 64, 3), 128, dtype=np.uint8),
}
FRAME_REQUEST = {protocol.TASK: OBS[keys.TASK], protocol.EE_POSE: OBS[keys.EE_POSE], protocol.GRIP: [OBS[keys.GRIP]]}
# A frame request of the arm with a closed grip
CLOSED_REQUEST = {**FRAME_REQUEST, protocol.GRIP: [0.8]}
ARM_POSES = {
    keys.LEFT_ARM: geom.Transform3D(np.array([0.3, 0.3, 0.4]), geom.Rotation.from_quat([0.0, 1.0, 0.0, 0.0])),
    keys.RIGHT_ARM: geom.Transform3D(np.array([0.3, -0.3, 0.4]), geom.Rotation.from_quat([0.0, 1.0, 0.0, 0.0])),
}
ARM_GRIPS = {keys.LEFT_ARM: 0.0, keys.RIGHT_ARM: 0.5}
BIMANUAL_OBS = {
    keys.TASK: OBS[keys.TASK],
    **{
        f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}': pose.as_vector(
            geom.Rotation.Representation.QUAT
        )
        for arm, pose in ARM_POSES.items()
    },
    **{keys.arm_channel(keys.GRIP, arm): grip for arm, grip in ARM_GRIPS.items()},
}
ARM_COMMANDS = {arm: keys.arm_channel(keys.ROBOT_COMMAND, arm) for arm in keys.BIMANUAL_ARMS}
ARM_TARGET_GRIPS = {arm: keys.arm_channel(keys.TARGET_GRIP, arm) for arm in keys.BIMANUAL_ARMS}
# The time between two images of a 30 Hz camera. A trial of several seconds at this rate takes few steps.
CAMERA_PERIOD_SEC = 1 / 30
# The pairing key of each WebXR page that the scripted headset drives.
PAIRING_KEY = 'pairkey2'
PAIRED_FRAGMENT = f'#{webxr.PAIRING_FIELD}={PAIRING_KEY}'
APPROVE = Help(kind=HelpKind.APPROVE, reason='Is the cube in the gripper?')
TAKEOVER = Help(kind=HelpKind.TAKEOVER, reason='The cube slipped')


def _buttons(
    trigger: float = 0.0,
    stick: float = 0.0,
    a: float = 0.0,
    b: float = 0.0,
    presses: dict[Button, int] | None = None,
    losses: int = 0,
) -> ControllerButtons:
    """The buttons that the headset page sends for a controller, with ``losses`` of tracking. With no ``presses``, each
    button that is down has a press count of 1 and the others of 0. So a sample with a button down after a sample with
    it up is one press."""
    values = [0.0] * (max(Button) + 1)
    for button, value in ((Button.TRIGGER, trigger), (Button.STICK, stick), (Button.A, a), (Button.B, b)):
        values[button] = value
    counts = [int(value >= 0.5) for value in values] if presses is None else [0] * len(values)
    for button, count in (presses or {}).items():
        counts[button] = count
    return ControllerButtons(tuple(values), tuple(counts), losses)


def _controls(*down: Control, presses: dict[Control, int] | None = None, restarted: bool = False) -> ControlSample:
    """A sample of the controls with ``down`` down. With no ``presses``, each control that is down has a press count
    of 1 and the others of 0. So a sample with a control down after a sample with it up is one press."""
    counts = dict.fromkeys(HEADSET_LAYOUT[RIGHT], 0)
    if presses is None:
        counts.update(dict.fromkeys(down, 1))
    counts.update(presses or {})
    return ControlSample(frozenset(down), counts, restarted)


CLUTCH, CONFIRM, CANCEL = Control.CLUTCH, Control.CONFIRM, Control.CANCEL


def _map(hold_sec: float = HOLD_SEC) -> ControlMap:
    """A ``ControlMap`` that took one sample with no control down, as a device sends before the first press."""
    control_map = ControlMap(hold_sec)
    control_map.observe(_controls(), 0)
    return control_map


class TestHeadsetControls:
    def test_a_button_at_the_hold_threshold_or_above_is_its_control_down(self):
        right = HeadsetControls(HEADSET_LAYOUT[RIGHT], hold_threshold=0.9)
        assert right.sample(_buttons(a=0.95, b=0.8)).down == {CLUTCH}
        assert right.sample(_buttons(stick=1.0, presses={Button.STICK: 3})).presses == {
            CLUTCH: 0,
            CONFIRM: 0,
            CANCEL: 3,
        }

    def test_the_left_controller_gives_only_the_clutch_with_x(self):
        assert HeadsetControls(HEADSET_LAYOUT[LEFT]).sample(_buttons(a=1.0, b=1.0)).down == {CLUTCH}

    @pytest.mark.parametrize('threshold', [0.0, -0.1, float('nan'), 1.5])
    def test_a_hold_threshold_outside_zero_to_one_is_refused(self, threshold):
        with pytest.raises(ValueError, match='hold_threshold must be in'):
            HeadsetControls(HEADSET_LAYOUT[RIGHT], threshold)

    def test_a_sample_with_any_count_that_went_down_restarts_the_counts(self):
        """A page that loads again counts each button from 0, and can count a press of A before its first sample."""
        right = HeadsetControls(HEADSET_LAYOUT[RIGHT])
        assert right.sample(_buttons()).restarted
        assert not right.sample(_buttons(presses={Button.TRIGGER: 4})).restarted
        assert right.sample(_buttons(presses={Button.A: 1})).restarted
        assert not right.sample(_buttons(presses={Button.A: 2})).restarted

    def test_the_indices_match_the_buttons_that_the_phone_page_names(self):
        page = Path(package_assets_path('assets/webxr_phone/index.html')).read_text()
        [layout] = re.findall(
            r'const BUTTON = \{ trigger: (\d+), release: (\d+), stick: (\d+), a: (\d+), b: (\d+) \};', page
        )
        assert tuple(map(int, layout)) == (Button.TRIGGER, Button.RELEASE, Button.STICK, Button.A, Button.B)


class TestControlMap:
    def test_only_a_fresh_visible_press_of_the_dedicated_release_button_hands_back(self):
        controls = ControlMap(hold_sec=1)
        release = Control.RELEASE
        controls.observe(_controls(presses={release: 0}), 0)
        old = _controls(presses={release: 1})
        assert controls.events(old, 1, hand_back=True, unseen={release}) == []
        assert controls.events(old, 2, hand_back=True) == []
        new = _controls(presses={release: 2})
        assert controls.events(new, 3, hand_back=True) == [Event.HAND_BACK]
        assert controls.events(new, 4, hand_back=True) == []

    @pytest.mark.parametrize(
        ('duration_ms', 'expected'),
        [(120, [Event.HAND_BACK]), (300, [Event.HAND_BACK]), (301, []), (999, []), (1100, [])],
    )
    def test_only_releasing_a_short_confirm_hands_back(self, duration_ms: int, expected: list[Event]):
        controls = _map(hold_sec=1)
        assert controls.events(_controls(CONFIRM), 0, hand_back=True) == []
        up = _controls(presses={CONFIRM: 1})
        assert controls.events(up, duration_ms * 1_000_000, hand_back=True) == expected
        assert controls.events(up, 2_000_000_000, hand_back=True) == []

    def test_a_tap_shortens_with_the_configured_hold_and_requires_both_edges(self):
        controls = _map(hold_sec=0.2)
        assert controls.events(_controls(CONFIRM), 0, hand_back=True) == []
        up = _controls(presses={CONFIRM: 1})
        assert controls.events(up, 100_000_000, hand_back=True) == [Event.HAND_BACK]
        down = _controls(CONFIRM, presses={CONFIRM: 2})
        assert controls.events(down, 200_000_000, hand_back=True) == []
        assert controls.events(_controls(presses={CONFIRM: 2}), 301_000_000, hand_back=True) == []
        # Missing the press or the release invalidates the tap, even when the count records both presses.
        assert controls.events(_controls(presses={CONFIRM: 3}), 400_000_000, hand_back=True) == []
        for count in (4, 5):
            assert controls.events(_controls(CONFIRM, presses={CONFIRM: count}), 420_000_000, hand_back=True) == []
        assert controls.events(_controls(presses={CONFIRM: 5}), 460_000_000, hand_back=True) == []

    def test_a_restart_in_the_middle_of_a_tap_requires_a_new_press(self):
        controls = _map(hold_sec=1)
        assert controls.events(_controls(CONFIRM), 0, hand_back=True) == []
        assert controls.events(_controls(CONFIRM, restarted=True), 10, hand_back=True) == []
        assert controls.events(_controls(CONFIRM), 20, hand_back=True) == []
        assert controls.events(_controls(presses={CONFIRM: 1}), 30, hand_back=True) == []

    def test_a_scripted_tap_hands_back_without_a_press_that_could_answer_yes(self):
        for approval, expected in [(False, [Event.HAND_BACK]), (True, [])]:
            controls = _map(hold_sec=1)
            # Ready counts once. A handback never adds a press to that count.
            ready = {CONFIRM: 1}
            controls.observe(_controls(presses=ready), 0)
            pulse = _controls(CONFIRM, presses=ready)
            assert controls.events(pulse, 0, hand_back=True, answers=approval) == []
            assert controls.events(_controls(presses=ready), 150_000_000, hand_back=True) == expected

    def test_a_press_with_its_count_discarded_cannot_hand_back(self):
        # A stale WebXR sample keeps button levels but reports zero presses.
        controls = _map(hold_sec=1)
        assert controls.events(_controls(CONFIRM, presses={}), 0, hand_back=True) == []
        assert controls.events(_controls(), 100_000_000, hand_back=True) == []
        assert controls.events(_controls(CONFIRM), 200_000_000, hand_back=True) == []
        assert controls.events(_controls(presses={CONFIRM: 1}), 300_000_000, hand_back=True) == [Event.HAND_BACK]

    def test_two_short_holds_never_add_up_to_complete_even_if_a_release_was_missed(self):
        controls = _map(hold_sec=1)
        assert controls.events(_controls(CONFIRM), 0, hand_back=True) == []
        second = _controls(CONFIRM, presses={CONFIRM: 2})
        assert controls.events(second, 800_000_000, hand_back=True) == []
        assert controls.events(second, 1_000_000_000, hand_back=True) == []
        assert controls.events(second, 1_800_000_000, hand_back=True) == [Event.COMPLETE]

    @pytest.mark.parametrize(
        ('button', 'answer', 'end'), [(CONFIRM, Event.YES, Event.COMPLETE), (CANCEL, Event.NO, Event.GIVE_UP)]
    )
    def test_a_fresh_hold_after_an_answer_works_even_when_the_release_was_lost(
        self, button: Control, answer: Event, end: Event
    ):
        controls = _map(hold_sec=1)
        assert controls.events(_controls(button), 0, answers=True) == [answer]
        second = _controls(button, presses={button: 2})
        assert controls.events(second, 100_000_000, hand_back=True) == []
        assert controls.events(second, 1_000_000_000, hand_back=True) == []
        assert controls.events(second, 1_100_000_000, hand_back=True) == [end]
        assert controls.events(second, 2_200_000_000, hand_back=True) == []

    def test_holding_complete_never_hands_back_first(self):
        controls = _map(hold_sec=1)
        assert controls.events(_controls(CONFIRM), 0, hand_back=True) == []
        assert controls.events(_controls(CONFIRM), 1_000_000_000, hand_back=True) == [Event.COMPLETE]
        assert controls.events(_controls(presses={CONFIRM: 1}), 1_100_000_000, hand_back=True) == []

    @pytest.mark.parametrize('used', ['ready', 'yes', 'cancelled', 'restart', 'model', 'unknown', 'approval'])
    def test_a_confirm_without_a_fresh_tap_cannot_hand_back(self, used: str):
        controls = _map(hold_sec=1)
        down = _controls(CONFIRM)
        if used == 'ready':
            assert controls.ready_answer(down, 0) is ReadyAnswer.READY
        elif used == 'yes':
            assert controls.events(down, 0, answers=True, hand_back=True) == [Event.YES]
        elif used == 'model':
            assert controls.events(down, 0) == []
        elif used != 'unknown':
            assert controls.events(down, 0, hand_back=True) == []
            if used == 'cancelled':
                controls.cancel_holds()
            if used == 'approval':
                assert controls.events(down, 20, answers=True, hand_back=True) == []
        up = _controls(presses={CONFIRM: 1}, restarted=used == 'restart')
        assert controls.events(up, 100_000_000, hand_back=True) == []

    def test_confirm_and_cancel_answer_the_wait_for_ready(self):
        assert _map().ready_answer(_controls(CONFIRM), 0) is ReadyAnswer.READY
        assert _map().ready_answer(_controls(CANCEL), 0) is ReadyAnswer.CANCELLED
        assert _map().ready_answer(_controls(), 0) is None

    @pytest.mark.parametrize('hold_sec', [0.0, float('nan'), float('inf')])
    def test_a_hold_time_that_is_not_finite_and_positive_is_refused(self, hold_sec):
        with pytest.raises(ValueError, match='hold_sec must be finite and positive'):
            ControlMap(hold_sec)

    def test_the_clutch_turns_control_on_or_off_at_each_press(self):
        controls = _map()
        assert controls.events(_controls(CLUTCH), 0) == [Event.CLUTCH]
        assert controls.events(_controls(CLUTCH), 10) == []
        assert controls.events(_controls(), 20) == []
        assert controls.events(_controls(CLUTCH), 30) == [Event.CLUTCH]

    def test_a_hold_of_confirm_completes_once(self):
        controls = _map()
        assert controls.events(_controls(CONFIRM), 0) == []
        assert controls.events(_controls(CONFIRM), 300_000_000) == [Event.COMPLETE]
        assert controls.events(_controls(CONFIRM), 600_000_000) == []

    def test_the_confirm_press_of_ready_does_not_complete(self):
        controls = _map()
        controls.ready_answer(_controls(CONFIRM), 0)
        assert controls.events(_controls(CONFIRM), 1_000_000_000) == []

    def test_a_hold_of_cancel_gives_up_once(self):
        controls = _map()
        assert controls.events(_controls(CANCEL), 0) == []
        assert controls.events(_controls(CANCEL), 300_000_000) == [Event.GIVE_UP]
        assert controls.events(_controls(CANCEL), 600_000_000) == []

    def test_a_control_that_a_sample_leaves_out_is_up_and_does_not_hold(self):
        controls = _map()
        assert controls.events(_controls(CONFIRM), 0) == []
        assert controls.events(ControlSample(frozenset(), {CLUTCH: 0}), 300_000_000) == []

    def test_a_control_that_is_down_across_a_restart_of_its_device_holds_only_after_it_goes_up(self):
        controls = _map()
        assert controls.events(_controls(CONFIRM), 0) == []
        assert controls.events(_controls(CONFIRM, restarted=True), 300_000_000) == []
        assert controls.events(_controls(CONFIRM), 600_000_000) == []

    def test_a_press_that_went_down_and_up_between_two_samples_turns_control_on(self):
        assert _map().events(_controls(presses={CLUTCH: 1}), 0) == [Event.CLUTCH]

    def test_an_odd_number_of_presses_between_two_samples_is_one_clutch_and_an_even_number_two(self):
        controls = _map()
        assert controls.events(_controls(presses={CLUTCH: 2}), 0) == [Event.CLUTCH] * 2
        assert controls.events(_controls(presses={CLUTCH: 5}), 10) == [Event.CLUTCH]
        assert controls.events(_controls(presses={CLUTCH: 105}), 20) == [Event.CLUTCH] * 2

    def test_the_first_sample_sets_the_press_counts_and_presses_nothing(self):
        controls = ControlMap(HOLD_SEC)
        assert controls.ready_answer(_controls(presses={CONFIRM: 7}), 0) is None
        assert controls.ready_answer(_controls(presses={CONFIRM: 8}), 10) is ReadyAnswer.READY

    def test_a_press_count_that_goes_down_or_restarts_presses_nothing(self):
        """A page that loads again counts from 0."""
        controls = _map()
        assert controls.events(_controls(presses={CLUTCH: 1}), 0) == [Event.CLUTCH]
        assert controls.events(_controls(presses={CLUTCH: 0}), 10) == []
        assert controls.events(_controls(presses={CLUTCH: 1}), 20) == [Event.CLUTCH]
        assert controls.events(_controls(presses={CLUTCH: 2}, restarted=True), 30) == []
        assert controls.events(_controls(presses={CLUTCH: 3}), 40) == [Event.CLUTCH]

    def test_a_hold_does_not_count_the_time_the_controller_is_not_tracked(self):
        controls = _map()
        assert controls.events(_controls(CONFIRM), 0) == []
        controls.cancel_holds()
        assert controls.events(_controls(CONFIRM), 300_000_000) == []
        assert controls.events(_controls(), 310_000_000) == []
        assert controls.events(_controls(CONFIRM), 320_000_000) == []
        assert controls.events(_controls(CONFIRM), 620_000_000) == [Event.COMPLETE]

    def test_with_answers_a_press_of_confirm_is_yes_and_of_cancel_is_no_and_neither_press_holds(self):
        controls = _map()
        assert controls.events(_controls(CONFIRM), 0, answers=True) == [Event.YES]
        assert controls.events(_controls(CONFIRM), 300_000_000, answers=True) == []
        assert controls.events(_controls(), 310_000_000) == []
        assert controls.events(_controls(CANCEL), 320_000_000, answers=True) == [Event.NO]
        assert controls.events(_controls(CANCEL), 700_000_000) == []
        assert controls.events(_controls(CONFIRM), 710_000_000) == []

    def test_an_answer_press_that_went_down_and_up_between_two_samples_does_not_stop_the_next_hold(self):
        controls = _map()
        assert controls.events(_controls(presses={CONFIRM: 1}), 0, answers=True) == [Event.YES]
        assert controls.events(_controls(presses={CONFIRM: 1}), 10) == []
        assert controls.events(_controls(CONFIRM, presses={CONFIRM: 2}), 20) == []
        assert controls.events(_controls(CONFIRM, presses={CONFIRM: 2}), 320_000_000) == [Event.COMPLETE]

    def test_a_device_with_only_the_clutch_gives_only_clutch_events(self):
        controls = ControlMap(HOLD_SEC)
        clutch_only = {CLUTCH: 0}
        controls.observe(ControlSample(frozenset(), clutch_only), 0)
        assert controls.ready_answer(ControlSample(frozenset(), clutch_only), 10) is None
        assert controls.events(ControlSample(frozenset({CLUTCH}), {CLUTCH: 1}), 20) == [Event.CLUTCH]
        assert controls.events(ControlSample(frozenset({CLUTCH}), {CLUTCH: 1}), 1_000_000_000) == []


def _policy(socket_path: Path, **params) -> RemotePolicy:
    """An ordinary remote policy that dials the service, with ``params`` in the query of its address."""
    address = UnixSocketAddress(socket_path, SESSION_PATH, session_query(**params))
    return RemotePolicy('websocket_unix', address, infer_timeout=10.0)


def _client(socket_path: Path, query: str = '') -> InferenceClient:
    address = UnixSocketAddress(socket_path, SESSION_PATH, query)
    return InferenceClient(registry.client_wire('websocket_unix'), address, infer_timeout=5, connect_deadline=5)


def _with_current_view(service: TeleopService, buttons: ControllerButtons) -> ControllerButtons:
    if buttons.press_views is not None:
        return buttons
    return replace(buttons, press_views=(service.state().button_view,) * len(buttons.values))


def _take(service: TeleopService, buttons: ControllerButtons) -> None:
    """Pass one sample of the right controller at ``HAND`` with ``buttons`` to ``service``."""
    service.take_sample({webxr.RIGHT: HAND}, {webxr.RIGHT: _with_current_view(service, buttons)})


def _pressed_after(previous: ControllerButtons, buttons: ControllerButtons, view: int) -> ControllerButtons:
    """The values of ``buttons`` with the press counts that a page sends after ``previous``: each button that goes down
    counts one press more."""
    if len(buttons.values) != len(previous.values):
        return buttons
    counts = tuple(
        count + int(value >= 0.5 > before)
        for count, value, before in zip(previous.presses, buttons.values, previous.values, strict=True)
    )
    views = previous.press_views or (None,) * len(counts)
    return ControllerButtons(
        buttons.values,
        counts,
        press_views=tuple(
            view if new > old else shown for old, new, shown in zip(previous.presses, counts, views, strict=True)
        ),
    )


@contextmanager
def _in_thread(target: Callable[..., object], *args: object) -> Iterator[None]:
    """A block in which ``target`` runs in a thread of its own. The exit waits for ``target`` and raises its
    failure."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        done = pool.submit(target, *args)
        try:
            yield
        finally:
            done.result()


class _Headset:
    """A headset that sends one sample of both controllers every 10 ms, with the poses and the button values that a
    test sets. It counts the presses as the page does. ``pose`` and ``buttons`` are of the right controller."""

    def __init__(self, service: TeleopService):
        self._service = service
        self.pose: geom.Transform3D | None = HAND
        self._buttons = _buttons()
        self.left_pose: geom.Transform3D | None = LEFT_HAND
        self._left_buttons = _buttons()
        # Whether the samples carry the buttons of the right controller, and whether the headset sends samples
        self.right_buttons_sent = True
        self.sending = True
        self.sent = 0
        self._sample_sent = threading.Condition()
        # Keeps the samples of a tap together
        self._sample_turn = threading.Lock()
        self._stop = threading.Event()
        self._sending = ExitStack()

    @property
    def buttons(self) -> ControllerButtons:
        return self._buttons

    @buttons.setter
    def buttons(self, buttons: ControllerButtons) -> None:
        self._buttons = _pressed_after(self._buttons, buttons, self._service.state().button_view)

    @property
    def left_buttons(self) -> ControllerButtons:
        return self._left_buttons

    @left_buttons.setter
    def left_buttons(self, buttons: ControllerButtons) -> None:
        self._left_buttons = _pressed_after(self._left_buttons, buttons, self._service.state().button_view)

    def _send_sample(self) -> None:
        """Send one sample. Hold ``_sample_turn``."""
        poses = {webxr.LEFT: self.left_pose, webxr.RIGHT: self.pose}
        right = self.buttons if self.right_buttons_sent else None
        self._service.take_sample(poses, {webxr.LEFT: self.left_buttons, webxr.RIGHT: right})
        # Counts the sample and wakes the waiters together. It holds the lock for an addition.
        with self._sample_sent:
            self.sent += 1
            self._sample_sent.notify_all()

    def _send(self) -> None:
        while not self._stop.is_set():
            if self.sending:
                with self._sample_turn:
                    self._send_sample()
            self._stop.wait(0.01)

    def __enter__(self) -> '_Headset':
        self._sending.enter_context(_in_thread(self._send))
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._sending.close()

    def _samples(self, samples: int) -> None:
        """Wait for at least ``samples`` samples, so a loaded machine does not miss the buttons that they send."""
        # Reads the count and starts the wait together. The wait releases the lock.
        with self._sample_sent:
            until = self.sent + samples
            assert self._sample_sent.wait_for(lambda: self.sent >= until, timeout=5), 'the headset sent no sample'

    def press(self, trigger=0.0, stick=0.0, a=0.0, b=0.0) -> None:
        """Press the buttons of the right controller for a few samples, and release them."""
        self.buttons = _buttons(trigger, stick, a, b)
        self._samples(3)
        self.buttons = _buttons()
        self._samples(3)

    def tap_b(self, a: float = 0.0) -> None:
        """Press and release B in two samples with no wait between them, so that the tap stays below
        ``hand_back_tap_sec`` on a slow machine. A stays at ``a``."""
        with self._sample_turn:
            for b in (1.0, 0.0):
                self.buttons = _buttons(a=a, b=b)
                self._send_sample()

    def hold(self, trigger: float = 0.0, stick: float = 0.0, a: float = 0.0, b: float = 0.0) -> None:
        """Hold the buttons of the right controller at these values for a few samples, and keep them there."""
        self.buttons = _buttons(trigger, stick, a, b)
        self._samples(3)

    def lose_right_in_a_dropped_sample(self) -> None:
        """Count one more loss of the right controller, as after a sample without it that did not arrive."""
        buttons = self._buttons
        self._buttons = ControllerButtons(buttons.values, buttons.presses, buttons.losses + 1)
        self._samples(3)

    def press_a_twice_in_one_sample(self) -> None:
        """Count two more presses of A on the right controller in one sample, as a quick double press does."""
        counts = list(self._buttons.presses)
        counts[Button.A] += 2
        self._buttons = _with_current_view(self._service, ControllerButtons(self._buttons.values, tuple(counts)))
        self._samples(3)

    def press_left(self, trigger=0.0, stick=0.0, a=0.0, b=0.0) -> None:
        """Press the buttons of the left controller for a few samples, and release them. X is at the index of A."""
        self.left_buttons = _buttons(trigger, stick, a, b)
        self._samples(3)
        self.left_buttons = _buttons()
        self._samples(3)


def _until_phase(service: TeleopService, phase: Phase, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while service.phase is not phase:
        assert time.monotonic() < deadline, f'the service never reached {phase}'
        time.sleep(0.005)


def _until_cleared(service: TeleopService) -> None:
    """Wait until the session ends, and check that the service shows no trial."""
    _until_phase(service, Phase.IDLE)
    state = service.state()
    assert (state.task, state.control, state.cameras) == ('', False, ())


@contextmanager
def _press_in_ready_wait(service: TeleopService, headset: _Headset, **buttons: float) -> Iterator[None]:
    """A block in which ``headset`` presses and releases ``buttons`` of the right controller when the service waits
    for Ready. Use it inside the ``with`` of ``headset``: the press waits for the samples of ``headset``."""

    def press() -> None:
        # A loaded host can take seconds to open the session.
        _until_phase(service, Phase.READY_WAIT, seconds=60)
        headset.press(**buttons)

    with _in_thread(press):
        yield


def _drive(
    run: PolicyRun, seconds: float, obs: dict | Iterator[dict] = OBS, period_sec: float = 0.005
) -> tuple[list[Step], PolicyEnd | None]:
    """Send ``obs``, or each next one of ``obs``, to the run for ``seconds``, with a pause of ``period_sec`` after each.
    Return its steps, and its end if it ended."""
    steps = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            step = run.send(obs if isinstance(obs, dict) else next(obs))
        except StopIteration as end:
            return steps, end.value
        assert step is not None
        steps.append(step)
        time.sleep(period_sec)
    return steps, None


def _is_move(step: Step) -> bool:
    return keys.ROBOT_COMMAND in step.commands


def _drive_until(
    run, condition: Callable[[Step], bool], seconds: float = 5.0, obs: dict | Iterator[dict] = OBS
) -> Step:
    """Send ``obs``, or each next one of ``obs``, to the run until it makes a step for which ``condition`` holds, and
    return that step."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        step = run.send(obs if isinstance(obs, dict) else next(obs))
        assert step is not None
        if condition(step):
            return step
        time.sleep(0.005)
    raise AssertionError(f'the run made no such step within {seconds} s')


def _assert_no_commands(service: TeleopService, run: PolicyRun, obs: dict = OBS) -> None:
    """Send ``obs`` until the run took two answers of ``service`` to it, and check that no step has a command."""
    with patch.object(service, 'next_frame', wraps=service.next_frame) as frames:
        deadline = time.monotonic() + 5
        # The run asks for a third frame only after it took the answers to the first two.
        while frames.call_count < 3:
            assert time.monotonic() < deadline, 'the service answered no frame'
            step = run.send(obs)
            assert step is not None and not step.commands
            time.sleep(0.005)


def _target(step: Step) -> geom.Transform3D:
    return step.commands[keys.ROBOT_COMMAND].pose


def _readied_run(
    service: TeleopService,
    headset: '_Headset',
    runtime: Executor,
    socket_path: Path,
    *,
    leader_obs: dict | None = None,
    **params: Any,
):
    """A run of a remote policy that the teleoperator readied. Its session prepares until Ready."""
    # The press releases B after Ready. A test press before that release would be lost in it.
    with _press_in_ready_wait(service, headset, b=1.0):
        run = start_policy(runtime, _policy(socket_path, **params))
    if service.leaders:
        # The station can show the leader instructions only after the first observation.
        _drive_until(
            run, lambda _: not service.state().waiting_for_robot, obs=LEADER_OBS if leader_obs is None else leader_obs
        )
    return run


def test_the_meta_of_a_remote_policy_before_a_run_opens_no_session(service, socket_path):
    assert _policy(socket_path, operator_position='BACK').meta() == {policy_keys.TYPE: 'remote'}
    assert service.phase is Phase.IDLE


def test_a_teleoperator_readies_takes_control_and_completes_a_trial(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path)
        assert service.phase is Phase.RUNNING

        _assert_no_commands(service, run)
        assert not service.state().control
        headset.press(a=1.0)
        first = _drive_until(run, _is_move)
        np.testing.assert_allclose(_target(first).translation, ROBOT_POSE.translation, atol=1e-6)

        headset.buttons = _buttons(b=1.0)
        _, end = _drive(run, 2.0)
        assert end is PolicyEnd.COMPLETE
        run.close()
        _until_cleared(service)


class _Grasp(Policy):
    grip = 0.8

    def run(self, runtime):
        obs = yield
        while True:
            obs = yield Step({keys.TARGET_GRIP: self.grip}, obs[policy_keys.OBS.TIME_NS] + 10_000_000)


@pytest.mark.parametrize('mode', [DROID_IMPEDANCE, None], ids=['impedance', 'native_law'])
@pytest.mark.parametrize('takeover', [False, True], ids=['teleop', 'takeover'])
def test_each_move_of_the_teleoperator_carries_the_control_mode_of_the_service(
    socket_path: Path, runtime: Executor, mode: ControlModeType | None, takeover: bool
):
    served = TeleopService(ServedUnixSocket(socket_path), 60, 60, HOLD_SEC, control_mode=mode)
    with served, _Headset(served) as headset:
        operator = _policy(socket_path, takeover=takeover)
        with _press_in_ready_wait(served, headset, b=1.0):
            if takeover:
                limit = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
                operator = SwitchHold(Dagger(_Grasp(), operator), (keys.ROBOT_COMMAND, keys.TARGET_GRIP), {None: limit})
            run = start_policy(runtime, operator)
        _drive_until(run, lambda _: served.phase is Phase.RUNNING)
        headset.press(a=1.0)
        move = _drive_until(run, _is_move)
        assert move.commands[keys.ROBOT_COMMAND].mode == mode
        run.close()


@pytest.fixture
def recording() -> Iterator[EpisodeLog]:
    # No room for best-effort samples: the hold state must survive a full queue.
    log = EpisodeLog(lambda: pimm.Time(world=time.monotonic_ns()), max_bytes=0)
    with telemetry.records_to(log):
        yield log


@pytest.fixture
def is_held(recording: EpisodeLog) -> Callable[[Step], bool]:
    latest = {}

    def check(step: Step) -> bool:
        recording.drain(lambda name, value, stamp: latest.update({name: value}))
        if CONTROL_SOURCE not in step.outputs:
            return latest[HOLD]
        return step.outputs[CONTROL_SOURCE] == MANAGER and latest[f'{MANAGER}.{HOLD}']

    return check


def test_takeover_switches_from_model_to_operator_and_back_then_tracking_loss_fails_the_run(
    socket_path: Path, runtime: Executor, recording: EpisodeLog, is_held: Callable[[Step], bool]
):
    service = TeleopService(ServedUnixSocket(socket_path), 60, 60, HOLD_SEC, intervention_license='operator-terms')
    model = _Grasp()
    policy = Dagger(model, _policy(socket_path, takeover=True))
    limit = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
    with service, _Headset(service) as headset:
        with _press_in_ready_wait(service, headset, b=1.0):
            run = start_policy(runtime, SwitchHold(policy, (keys.ROBOT_COMMAND, keys.TARGET_GRIP), {None: limit}))
        metadata = recording.statics[f'{MANAGER}.{policy_keys.SERVER}']
        assert metadata[policy_keys.LICENSE] == 'operator-terms'
        assert metadata[server_keys.EFFECTIVE_PARAMS]['takeover'] is True
        first = _drive_until(run, lambda _: OBS[keys.TASK] in service.view_text().lines)
        assert first.outputs[CONTROL_SOURCE] == BASE and first.commands == {keys.TARGET_GRIP: model.grip}
        assert Badge('Model selected. Press A to take over.', service.CONTROL_OFF_COLOUR) in service.view_text().lines
        headset.press(a=1.0)
        taken = _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == MANAGER)
        np.testing.assert_allclose(_target(taken).translation, ROBOT_POSE.translation, atol=1e-6)
        assert taken.commands[keys.TARGET_GRIP] == pytest.approx(0.8)
        assert Badge('Operator selected. Press A to pause.', service.CONTROL_ON_COLOUR) in service.view_text().lines
        headset.pose = _raised(HAND)
        _drive_until(run, lambda step: bool(np.linalg.norm(_target(step).translation - ROBOT_POSE.translation) > 0.04))
        headset.press(a=1.0)
        paused = _drive_until(run, is_held)
        assert Badge('Paused. Press A to resume.', service.WAIT_COLOUR) in service.view_text().lines
        assert 'Tap B to return control to the model.' in service.view_text().lines
        np.testing.assert_allclose(_target(paused).translation, ROBOT_POSE.translation, atol=1e-6)
        headset.pose = HAND
        headset.press(a=1.0)
        resumed = _drive_until(run, lambda step: not is_held(step))
        assert resumed.outputs[CONTROL_SOURCE] == MANAGER
        np.testing.assert_allclose(_target(resumed).translation, ROBOT_POSE.translation, atol=1e-6)
        model.grip = 0.15
        headset.tap_b()
        returned = _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == BASE)
        assert returned.commands == {keys.TARGET_GRIP: model.grip}
        headset.press(a=1.0)
        again = _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == MANAGER)
        assert again.commands[keys.TARGET_GRIP] == pytest.approx(model.grip)
        headset.press(a=1.0)
        _drive_until(run, is_held)
        headset.tap_b()
        _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == BASE)
        headset.pose = None
        with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
            _drive(run, 5.0)
        _until_cleared(service)


class _AsksForHelp(Policy):
    """A base that asks each of ``requests`` on each step until it observes the result of that request."""

    def __init__(self, *requests: Help):
        self._requests = requests
        self.results: list[HelpResult] = []

    def run(self, runtime):
        obs = yield
        while True:
            seen = obs.get(CONTROL_LAST_HELP_ANSWER)
            if seen is not None and len(self.results) < HelpResult.model_validate_json(seen).n:
                self.results.append(HelpResult.model_validate_json(seen))
            asked = self._requests[len(self.results) :]
            obs = yield Step(asked[0].to_commands() if asked else {}, obs[policy_keys.OBS.TIME_NS] + 10_000_000)


def test_a_person_answers_and_helps_on_the_headset_in_the_steps_of_the_guide(socket_path, runtime):
    base = _AsksForHelp(APPROVE, TAKEOVER)
    with TeleopService(ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=0.3, hold_sec=HOLD_SEC) as served:
        with _Headset(served) as headset:
            with _press_in_ready_wait(served, headset, b=1.0):
                run = start_policy(runtime, Dagger(base, _policy(socket_path)))
            _drive_until(run, lambda _: APPROVE.reason in served.view_text().lines)
        # The headset is lost: no answer comes, and the rig holds.
        held, end = _drive(run, 1.0)
        assert end is None and not base.results and not served.state().tracked
        assert all(step.outputs[CONTROL_SOURCE] == NO_SOURCE and not step.commands for step in held)
        with _Headset(served) as headset:
            headset.press(b=1.0)
            _drive_until(run, lambda _: TAKEOVER.reason in served.view_text().lines)
            assert base.results[0].answer is HelpAnswer.YES and served.phase is Phase.RUNNING
            headset.press(a=1.0)
            _drive_until(run, _is_move)
            headset.press(a=1.0)
            _drive_until(run, lambda _: len(base.results) == 2)
        assert base.results[1] == HelpResult(request=TAKEOVER, outcome=HelpOutcome.HANDED_BACK, n=2)
        run.close()


def _go_silent(service: TeleopService) -> None:
    """Make the silence limit of ``service`` short, and send no sample until the service sees the silence."""
    service.silence_limit = 0.02
    _until_true(lambda: not service.state().tracked)


def test_control_that_went_off_in_a_silence_stays_off_until_a_and_the_view_and_the_log_name_the_cause(
    service, socket_path, connect, caplog
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    connection = _readied_connection(service, socket_path, connect)
    _take(service, _buttons(a=1.0))
    _take(service, _buttons())
    connection.frame(FRAME_REQUEST)
    assert service.state().control
    silence_limit = service.silence_limit
    _go_silent(service)
    connection.frame(FRAME_REQUEST)
    # The long limit again, because a loaded host can answer a frame more than the short limit after its sample.
    service.silence_limit = silence_limit
    _take(service, _buttons())
    connection.frame(FRAME_REQUEST)
    assert not service.state().control, 'samples that come again do not turn control on'
    assert Badge('Control off: connection lost (A: on)', TeleopService.CONTROL_OFF_COLOUR) in service.view_text().lines
    silences = [record for record in caplog.records if 'silence limit' in record.getMessage()]
    assert len(silences) == 1
    assert silences[0].levelno == logging.INFO
    assert 'Control off' in silences[0].getMessage()
    _take(service, _buttons(a=1.0))
    _take(service, _buttons())
    connection.frame(FRAME_REQUEST)
    assert service.state().control
    assert Badge('Control on (A: off)', TeleopService.CONTROL_ON_COLOUR) in service.view_text().lines
    connection.close()


class _LockProbe(logging.Handler):
    """Each line that the process logs, and whether another thread could read the service while the line was
    written."""

    def __init__(self, service: TeleopService):
        super().__init__(logging.INFO)
        self._service = service
        self.lines: list[tuple[str, bool]] = []

    def emit(self, record: logging.LogRecord) -> None:
        reader = threading.Thread(target=self._service.shown_image_count, daemon=True)
        reader.start()
        reader.join(timeout=2)
        self.lines.append((record.getMessage(), not reader.is_alive()))


@pytest.fixture
def lock_probe(service, caplog) -> Generator[_LockProbe]:
    caplog.set_level(logging.INFO)
    probe = _LockProbe(service)
    logging.getLogger().addHandler(probe)
    yield probe
    logging.getLogger().removeHandler(probe)


def test_the_service_logs_each_change_of_the_phase_and_of_control_with_its_cause_after_the_lock(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    lock_probe: _LockProbe,
    clock: _SkippingTime,
):
    connection = _readied_connection(service, socket_path, connect)
    _take(service, _buttons(a=1.0))
    _take(service, _buttons())
    connection.frame(FRAME_REQUEST)
    _take(service, _buttons(a=1.0))
    _take(service, _buttons())
    connection.frame(FRAME_REQUEST)
    _take(service, _buttons(b=1.0))
    clock.skip(HOLD_SEC)
    _take(service, _buttons(b=1.0))
    assert END in connection.frame(FRAME_REQUEST)
    connection.close()
    _until_phase(service, Phase.IDLE)
    messages = [message for message, _ in lock_probe.lines]
    changes = ['-> ready_wait', '-> running (B: Ready)', 'Control on (A)', 'Control off (A)']
    changes += ['-> ended (hold B: Complete)', '-> idle (the session ended)']
    unread = iter(messages)
    for change in changes:
        assert any(change in message for message in unread), f'no log line with {change!r} in order in {messages}'
    assert [message for message, free in lock_probe.lines if not free] == [], 'each line is written after the lock'


def _press_a(service: TeleopService, connection) -> None:
    _take(service, _buttons(a=1.0))
    _take(service, _buttons())
    connection.frame(FRAME_REQUEST)


def _ready_in_umi_mode(service: TeleopService, connection) -> None:
    connection.close()


def _control_on_with_a(service: TeleopService, connection) -> None:
    _press_a(service, connection)
    connection.close()


def _control_off_with_a(service: TeleopService, connection) -> None:
    _press_a(service, connection)
    _press_a(service, connection)
    connection.close()


def _control_off_in_a_silence(service: TeleopService, connection) -> None:
    _press_a(service, connection)
    _go_silent(service)
    connection.frame(FRAME_REQUEST)
    connection.close()


def _control_off_with_an_untracked_controller(service: TeleopService, connection) -> None:
    _press_a(service, connection)
    service.take_sample({webxr.RIGHT: None}, {webxr.RIGHT: _buttons()})
    connection.frame(FRAME_REQUEST)
    connection.close()


def _control_off_at_the_end_of_the_session(service: TeleopService, connection) -> None:
    _press_a(service, connection)
    connection.frame(FRAME_REQUEST)
    connection.close()
    _until_phase(service, Phase.IDLE)


def _control_off_at_the_end_of_a_dropped_trial(service: TeleopService, connection) -> None:
    connection.frame(FRAME_REQUEST)
    connection.close()
    time.sleep(TeleopService.RESUME_LIMIT_SEC + 0.05)
    service.view()


# Each site that turns control of an arm on or off, by its cause: the trackers that Ready makes, a press of A, a
# silence, a controller that the headset does not track, and the end of a trial
@pytest.mark.parametrize(
    ('umi', 'drive', 'line'),
    [
        (True, _ready_in_umi_mode, 'Control on (B: Ready, in UMI mode)'),
        (False, _control_on_with_a, 'Control on (A)'),
        (False, _control_off_with_a, 'Control off (A)'),
        (False, _control_off_in_a_silence, 'Control off: connection lost, no controller data within the silence limit'),
        (False, _control_off_with_an_untracked_controller, 'Control off: the headset does not track the controller'),
        (False, _control_off_at_the_end_of_the_session, 'Control off (the session ended)'),
        (True, _control_off_at_the_end_of_a_dropped_trial, 'Control off (no session resumed the dropped trial)'),
    ],
)
def test_each_change_of_control_logs_one_line_with_its_cause_after_the_lock(
    service, socket_path, connect, lock_probe, monkeypatch, umi, drive, line
):
    monkeypatch.setattr(TeleopService, 'RESUME_LIMIT_SEC', 0.2)
    query = session_query(operator_position=None) if umi else ''
    drive(service, _readied_connection(service, socket_path, connect, query))
    changes = [free for message, free in lock_probe.lines if message.startswith(line)]
    assert changes == [True], f'one log line {line!r}, written after the lock, in {lock_probe.lines}'


def test_the_view_logs_the_end_of_a_dropped_trial_after_the_lock(
    service, socket_path, connect, lock_probe, monkeypatch
):
    monkeypatch.setattr(TeleopService, 'RESUME_LIMIT_SEC', 0.2)
    connection = _readied_connection(service, socket_path, connect)
    connection.frame(FRAME_REQUEST)
    connection.close()
    time.sleep(TeleopService.RESUME_LIMIT_SEC + 0.05)
    service.view()
    ended = [(message, free) for message, free in lock_probe.lines if 'no session resumed the dropped trial' in message]
    assert ended == [('Teleop trial: running -> idle (no session resumed the dropped trial)', True)]


def test_a_silence_in_umi_mode_leaves_control_on_and_logs_no_change_of_control(
    service, socket_path, connect, lock_probe
):
    connection = _readied_connection(service, socket_path, connect, session_query(operator_position=None))
    _take(service, _buttons())
    connection.frame(FRAME_REQUEST)
    _go_silent(service)
    connection.frame(FRAME_REQUEST)
    assert service.state().control
    assert Badge('Control on (A: off)', TeleopService.CONTROL_ON_COLOUR) in service.view_text().lines
    assert [message for message, _ in lock_probe.lines if message.startswith('Control off')] == []
    connection.close()


def _hand_lines(caplog: pytest.LogCaptureFixture) -> list[dict[str, str]]:
    """The fields of each hand pose line that the service logged."""
    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith('Hand pose: ')]
    return [dict(field.split('=') for field in line.removeprefix('Hand pose: ').split()) for line in lines]


def _logged_pose(fields: dict[str, str], name: str) -> np.ndarray:
    """The pose ``name`` of a hand pose line, as a vector of the position and the quaternion."""
    return np.array([float(value) for key in ('xyz', 'quat') for value in fields[f'{name}_{key}'].split(',')])


def _vector(pose: geom.Transform3D) -> np.ndarray:
    return pose.as_vector(geom.Rotation.Representation.QUAT)


def test_the_hand_pose_and_its_target_go_to_the_log_at_each_clutch_press_and_once_a_span_while_control_is_on(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    caplog: pytest.LogCaptureFixture,
    clock: _SkippingTime,
    monkeypatch: pytest.MonkeyPatch,
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    # Under the silence limit, so the skip of a span leaves control on
    monkeypatch.setattr(TeleopService, 'HAND_LOG_SEC', service.silence_limit / 2)
    connection = _readied_connection(service, socket_path, connect)
    connection.frame(FRAME_REQUEST)
    assert _hand_lines(caplog) == [], 'no line while control is off'
    _press_a(service, connection)
    service.take_sample({webxr.RIGHT: _raised(HAND)}, {webxr.RIGHT: _buttons()})
    for _ in range(5):
        connection.frame(FRAME_REQUEST)
    [on] = _hand_lines(caplog)
    assert on['controller'] == webxr.RIGHT and on['control'] == 'on' and on['operator'] == 'FRONT'
    np.testing.assert_allclose(_logged_pose(on, 'hand'), _vector(HAND), atol=5e-4)
    np.testing.assert_allclose(_logged_pose(on, 'target'), _vector(ROBOT_POSE), atol=5e-4)

    clock.skip(TeleopService.HAND_LOG_SEC)
    moved = connection.frame(FRAME_REQUEST)[ACTION][:7]
    connection.frame(FRAME_REQUEST)
    _press_a(service, connection)
    _, held, off = _hand_lines(caplog)
    assert (held['control'], off['control']) == ('held', 'off'), 'one line in a span, and one at the release'
    np.testing.assert_allclose(_logged_pose(held, 'hand'), _vector(_raised(HAND)), atol=5e-4)
    np.testing.assert_allclose(_logged_pose(held, 'target'), moved, atol=5e-4)
    # The sample of the release has the hand back at its pose of the press
    np.testing.assert_allclose(_logged_pose(off, 'hand'), _vector(HAND), atol=5e-4)
    np.testing.assert_allclose(_logged_pose(off, 'target'), _vector(ROBOT_POSE), atol=5e-4)
    connection.close()


def test_in_a_bimanual_session_in_umi_mode_the_log_has_the_hand_pose_of_each_controller_once_a_span(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    monkeypatch.setattr(TeleopService, 'HAND_LOG_SEC', 60.0)
    request = {
        protocol.TASK: OBS[keys.TASK],
        **{keys.arm_channel(protocol.EE_POSE, arm): _vector(pose) for arm, pose in ARM_POSES.items()},
        **{keys.arm_channel(protocol.GRIP, arm): [grip] for arm, grip in ARM_GRIPS.items()},
    }
    connection = _readied_connection(
        service, socket_path, connect, session_query(operator_position=None, arms='BIMANUAL')
    )
    hands = {webxr.LEFT: LEFT_HAND, webxr.RIGHT: HAND}
    service.take_sample(hands, {webxr.LEFT: _buttons(), webxr.RIGHT: _buttons()})
    for _ in range(3):
        connection.frame(request)
    lines = _hand_lines(caplog)
    assert sorted(line['controller'] for line in lines) == [webxr.LEFT, webxr.RIGHT]
    for line in lines:
        assert (line['control'], line['operator']) == ('held', 'none')
        hand = _vector(hands[line['controller']])
        np.testing.assert_allclose(_logged_pose(line, 'hand'), hand, atol=5e-4)
        np.testing.assert_allclose(_logged_pose(line, 'target'), hand, atol=5e-4)
    connection.close()


def test_the_control_line_of_the_view_is_yellow_while_control_is_off_and_green_while_it_is_on(
    service, socket_path, runtime
):
    def colours() -> set[str]:
        view = service.view().image
        shown = {'on': TeleopService.CONTROL_ON_COLOUR, 'off': TeleopService.CONTROL_OFF_COLOUR}
        return {name for name, colour in shown.items() if (view == colour).all(axis=-1).any()}

    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path)
        _drive_until(run, lambda _: colours() == {'off'})
        headset.press(a=1.0)
        _drive_until(run, lambda _: service.state().control)
        assert colours() == {'on'}
        run.close()


def test_the_view_shows_that_the_trial_starts_until_its_first_frame(service, socket_path, connect):
    connection = _readied_connection(service, socket_path, connect)
    starting = service.view_text().lines
    assert starting == ('Trial starting: waiting for the robot',), 'no task and no control line before the first frame'
    waiting = service.view().button_view
    press = _buttons(presses={Button.A: 1})
    _take(service, replace(press, press_views=(waiting,) * len(press.values)))
    assert ACTION not in connection.frame(FRAME_REQUEST)
    assert waiting == 0 and service.view().button_view > 0
    running = service.view_text().lines
    assert OBS[keys.TASK] in running
    assert Badge('Control off (A: on)', TeleopService.CONTROL_OFF_COLOUR) in running
    assert 'Trial starting: waiting for the robot' not in running
    connection.close()


def test_a_dropped_trial_with_no_frame_ends_at_once_and_the_view_waits_for_a_trial(service, socket_path, connect):
    connection = _readied_connection(service, socket_path, connect)
    connection.close()
    _until_cleared(service)
    assert service.view_text().lines == ('Waiting for a trial',)


def test_the_view_names_the_left_stick_that_places_the_panel_in_front_of_the_head(service):
    assert any('Press left stick: recenter' in line for line in service.view_text().footer)


@pytest.mark.parametrize('together', [True, False])
def test_two_stale_clutch_presses_can_release_an_arm_but_never_reengage_it(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], together: bool
):
    connection = _readied_connection(service, socket_path, connect)
    _press_a(service, connection)
    assert service.state().control
    for count in [2] if together else [1, 2]:
        sample = _buttons(presses={Button.A: count})
        _take(service, replace(sample, press_views=(service.state().button_view - 1,) * len(sample.values)))
    connection.frame(FRAME_REQUEST)
    assert not service.state().control


def test_control_follows_the_hand_until_the_clutch_turns_off(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path)
        headset.press(a=1.0)
        _drive_until(run, lambda _: service.state().control)
        headset.pose = geom.Transform3D(HAND.translation + np.array([0.0, 0.0, 0.05]), HAND.rotation)
        moved = _drive_until(
            run,
            lambda step: (
                _is_move(step) and bool(np.linalg.norm(_target(step).translation - ROBOT_POSE.translation) > 0.04)
            ),
        )
        shift = _target(moved).translation - ROBOT_POSE.translation
        np.testing.assert_allclose(np.linalg.norm(shift), 0.05, atol=1e-6)
        headset.press(a=1.0)
        _drive_until(run, lambda step: not service.state().control and not step.commands)
        headset.pose = HAND
        _assert_no_commands(service, run)
        run.close()


def test_a_controller_with_too_few_buttons_turns_control_off_and_stops_sending_commands(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path)
        headset.press(a=1.0)
        _drive_until(run, lambda _: service.state().control)
        headset.buttons = _buttons(trigger=0.8)
        _drive_until(run, lambda step: _is_move(step) and step.commands[keys.TARGET_GRIP] == pytest.approx(0.8))
        headset.buttons = ControllerButtons((), ())
        headset.pose = _raised(HAND)
        _drive_until(run, lambda step: not service.state().control and not step.commands)
        headset._samples(3)
        _assert_no_commands(service, run)
        run.close()


def test_with_no_operator_position_the_hand_pose_is_the_robot_pose_and_control_is_on(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, operator_position=None)
        moved = _drive_until(run, _is_move)
        np.testing.assert_allclose(_target(moved).translation, HAND.translation, atol=1e-6)
        run.close()


def test_a_session_with_a_hand_cutoff_moves_the_target_behind_a_step_of_the_hand(service, socket_path, runtime):
    with _Headset(service) as headset:
        # A cutoff of 1 Hz lags the hand by 0.16 s, many frames of the run
        run = _readied_run(service, headset, runtime, socket_path, operator_position=None, hand_cutoff_hz=1.0)
        _drive_until(run, _is_move)
        headset.pose = _raised(HAND)

        def shift(step: Step) -> float:
            return float(_target(step).translation[2] - HAND.translation[2]) if _is_move(step) else 0.0

        first = shift(_drive_until(run, lambda step: shift(step) > 1e-4))
        last = shift(_drive_until(run, lambda step: shift(step) > 0.05 - 1e-4))
        assert first < 0.04
        assert last == pytest.approx(0.05, abs=1e-4)
        run.close()


def test_with_a_hand_cutoff_control_comes_on_where_the_hand_is_and_holds_while_the_hand_holds(
    service, socket_path, runtime
):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, hand_cutoff_hz=1.0)
        _assert_no_commands(service, run)
        # The hand moves with the clutch off, and control comes on before a 1 Hz filter could catch up
        headset.pose = _raised(HAND)
        headset.press(a=1.0)
        _drive_until(run, _is_move)
        steps, _ = _drive(run, 0.5)

        for step in [step for step in steps if _is_move(step)]:
            np.testing.assert_allclose(_target(step).translation, ROBOT_POSE.translation, atol=1e-6)
        run.close()


def test_with_a_hand_cutoff_a_double_press_puts_control_where_the_hand_is(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, hand_cutoff_hz=1.0)
        headset.press(a=1.0)
        _drive_until(run, _is_move)
        # The hand moves, and A goes down twice in one sample, before a 1 Hz filter could catch up
        headset.pose = _raised(HAND)
        headset.press_a_twice_in_one_sample()
        steps, _ = _drive(run, 0.5)

        moves = [step for step in steps if _is_move(step)]
        np.testing.assert_allclose(_target(moves[-1]).translation, ROBOT_POSE.translation, atol=1e-6)
        run.close()


def _raised(pose: geom.Transform3D) -> geom.Transform3D:
    return geom.Transform3D(pose.translation + np.array([0.0, 0.0, 0.05]), pose.rotation)


def _arm_target(step: Step, arm: str) -> geom.Transform3D:
    return step.commands[ARM_COMMANDS[arm]].pose


def _arm_moved(step: Step, arm: str, start: geom.Transform3D) -> bool:
    return ARM_COMMANDS[arm] in step.commands and bool(
        np.linalg.norm(_arm_target(step, arm).translation - start.translation) > 0.04
    )


class _TwoGrips(Policy):
    def __init__(self, left, right):
        self.commands = {ARM_TARGET_GRIPS[keys.LEFT_ARM]: left, ARM_TARGET_GRIPS[keys.RIGHT_ARM]: right}

    def run(self, runtime):
        obs = yield
        while True:
            obs = yield Step(self.commands, obs[policy_keys.OBS.TIME_NS] + 10_000_000)


@pytest.mark.parametrize('lost', [webxr.LEFT, webxr.RIGHT])
def test_bimanual_takeover_switches_both_arms_and_stops_on_either_loss(
    service: TeleopService, socket_path: Path, runtime: Executor, lost: str, is_held: Callable[[Step], bool]
):
    left, right = keys.LEFT_ARM, keys.RIGHT_ARM
    model = _TwoGrips(0.8, 0.25)
    manager = _policy(socket_path, takeover=True, arms='BIMANUAL', hand_cutoff_hz=5.0)
    limits = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
    channels = (*ARM_COMMANDS.values(), *ARM_TARGET_GRIPS.values())
    policy = SwitchHold(Dagger(model, manager), channels, dict.fromkeys(keys.BIMANUAL_ARMS, limits))
    with _Headset(service) as headset:
        with _press_in_ready_wait(service, headset, b=1.0):
            run = start_policy(runtime, policy)
        assert run.send(BIMANUAL_OBS).commands == model.commands
        headset.press_left(a=1.0)
        assert run.send(BIMANUAL_OBS).outputs[CONTROL_SOURCE] == BASE
        headset.press(a=1.0)
        taken = _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == MANAGER, obs=BIMANUAL_OBS)
        assert set(taken.commands) == set(channels)
        for arm, pose in ARM_POSES.items():
            np.testing.assert_allclose(_arm_target(taken, arm).translation, pose.translation, atol=1e-6)
            assert taken.commands[ARM_TARGET_GRIPS[arm]] == pytest.approx(model.commands[ARM_TARGET_GRIPS[arm]])
        headset.left_pose = _raised(LEFT_HAND)
        headset.left_buttons = _buttons(trigger=0.9)
        moved = _drive_until(run, lambda step: _arm_moved(step, left, ARM_POSES[left]), obs=BIMANUAL_OBS)
        assert moved.commands[ARM_TARGET_GRIPS[left]] == pytest.approx(0.9)
        assert moved.commands[ARM_TARGET_GRIPS[right]] == pytest.approx(0.25)
        np.testing.assert_allclose(_arm_target(moved, right).translation, ARM_POSES[right].translation, atol=1e-6)
        headset.press(a=1.0)
        paused = _drive_until(run, is_held, obs=BIMANUAL_OBS)
        assert set(paused.commands) == set(channels)
        for arm, pose in ARM_POSES.items():
            np.testing.assert_allclose(_arm_target(paused, arm).translation, pose.translation, atol=1e-6)
        assert paused.commands[ARM_TARGET_GRIPS[left]] == pytest.approx(0.9)
        assert paused.commands[ARM_TARGET_GRIPS[right]] == pytest.approx(0.25)
        headset.tap_b()
        returned = _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == BASE, obs=BIMANUAL_OBS)
        assert returned.commands == model.commands
        headset.press(a=1.0)
        assert run.send(BIMANUAL_OBS).outputs[CONTROL_SOURCE] == MANAGER
        if lost == webxr.LEFT:
            headset.left_pose = None
        else:
            headset.pose = None
        with pytest.raises(RuntimeError, match=f'Lost tracking of the {lost} controller'):
            _drive(run, 5.0, obs=BIMANUAL_OBS)
        assert not service.state().control


def test_in_a_bimanual_session_each_controller_drives_its_arm_from_where_its_control_came_on(
    service, socket_path, runtime
):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, arms='BIMANUAL')
        _assert_no_commands(service, run, BIMANUAL_OBS)

        headset.press_left(a=1.0)
        _drive_until(run, lambda _: service.state().control, obs=BIMANUAL_OBS)
        headset.left_pose, headset.left_buttons = _raised(LEFT_HAND), _buttons(trigger=0.8)
        headset.pose = _raised(HAND)
        left = keys.LEFT_ARM
        moved = _drive_until(run, lambda step: _arm_moved(step, left, ARM_POSES[left]), obs=BIMANUAL_OBS)
        shift = _arm_target(moved, left).translation - ARM_POSES[left].translation
        np.testing.assert_allclose(np.linalg.norm(shift), 0.05, atol=1e-6)
        assert moved.commands[ARM_TARGET_GRIPS[left]] == pytest.approx(0.8)
        assert ARM_COMMANDS[keys.RIGHT_ARM] not in moved.commands
        assert ARM_TARGET_GRIPS[keys.RIGHT_ARM] not in moved.commands

        headset.press(a=1.0)
        # A frame applies the press, so the hand moves only after control of the right arm is on.
        right_on = Badge('Right on (A: off)', TeleopService.CONTROL_ON_COLOUR)
        _drive_until(run, lambda _: right_on in service.view_text().lines, obs=BIMANUAL_OBS)
        headset.pose = _raised(_raised(HAND))
        right = keys.RIGHT_ARM
        moved = _drive_until(run, lambda step: _arm_moved(step, right, ARM_POSES[right]), obs=BIMANUAL_OBS)
        assert moved.commands[ARM_TARGET_GRIPS[right]] == pytest.approx(ARM_GRIPS[right])
        assert moved.commands[ARM_TARGET_GRIPS[left]] == pytest.approx(0.8)
        shift = _arm_target(moved, right).translation - ARM_POSES[right].translation
        np.testing.assert_allclose(np.linalg.norm(shift), 0.05, atol=1e-6)
        np.testing.assert_allclose(_arm_target(moved, left).translation, ARM_POSES[left].translation + shift, atol=1e-6)
        run.close()


def test_in_a_bimanual_session_in_umi_mode_each_arm_is_at_the_pose_of_its_hand(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, operator_position=None, arms='BIMANUAL')
        moved = _drive_until(run, lambda step: ARM_COMMANDS[keys.LEFT_ARM] in step.commands, obs=BIMANUAL_OBS)
        np.testing.assert_allclose(_arm_target(moved, keys.LEFT_ARM).translation, LEFT_HAND.translation, atol=1e-6)
        np.testing.assert_allclose(_arm_target(moved, keys.RIGHT_ARM).translation, HAND.translation, atol=1e-6)
        run.close()


# The cameras of the Trossen rig, and each gripper pointing across the table at the other
TROSSEN_VIEWS = [keys.EXTERIOR_IMAGE, keys.WRIST_LEFT_IMAGE, keys.WRIST_RIGHT_IMAGE]
_LEFT_ACROSS = geom.Rotation.from_rotation_matrix(np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]))
ACROSS_POSES = {
    keys.LEFT_ARM: geom.Transform3D(np.array([0.3, 0.3, 0.2]), _LEFT_ACROSS),
    keys.RIGHT_ARM: geom.Transform3D(
        np.array([0.3, -0.3, 0.2]), geom.Rotation.from_rotvec(np.array([0.0, 0.0, np.pi])) * _LEFT_ACROSS
    ),
}
ACROSS_REQUEST = {
    protocol.TASK: OBS[keys.TASK],
    **{keys.arm_channel(protocol.EE_POSE, arm): _vector(pose) for arm, pose in ACROSS_POSES.items()},
    **{keys.arm_channel(protocol.GRIP, arm): [0.0] for arm in ACROSS_POSES},
    **dict.fromkeys(TROSSEN_VIEWS, OBS[keys.EXTERIOR_IMAGE]),
}
HELD_HANDS = {
    webxr.LEFT: geom.Transform3D(LEFT_HAND.translation, CONTROLLER_AXES),
    webxr.RIGHT: geom.Transform3D(HAND.translation, CONTROLLER_AXES),
}


def _rolled_hands(angle: float, shift: float = 0.0) -> dict[str, geom.Transform3D]:
    """``HELD_HANDS`` after a roll by ``angle`` about the forward axis of each controller, and a shift up."""
    roll = geom.Rotation.from_rotvec(np.array([0.0, -angle, 0.0]))
    return {
        name: geom.Transform3D(hand.translation + [0.0, shift, 0.0], hand.rotation * roll)
        for name, hand in HELD_HANDS.items()
    }


def _arm_targets(
    service: TeleopService, connection: TeleopConnection, hands: dict[str, geom.Transform3D]
) -> dict[str, geom.Transform3D]:
    service.take_sample(hands, {webxr.LEFT: _buttons(), webxr.RIGHT: _buttons()})
    element = connection.frame(ACROSS_REQUEST)
    return {
        arm: geom.Transform3D.from_vector(element[keys.arm_channel(ACTION, arm)][:7], geom.Rotation.Representation.QUAT)
        for arm in ACROSS_POSES
    }


def _world_target(arm: str, hand: geom.Transform3D) -> geom.Transform3D:
    """The target of ``arm`` by the world mapping, from control on at ``HELD_HANDS``."""
    tracker = Tracker(OperatorPosition.BACK.value)
    tracker.turn_on(ACROSS_POSES[arm], HELD_HANDS[service_module.ARM_CONTROLLERS[arm]])
    return tracker.update(hand)


def _both_on(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], **params: Any
) -> TeleopConnection:
    query = session_query(operator_position='BACK', arms='BIMANUAL', cameras=TROSSEN_VIEWS, **params)
    connection = _readied_connection(service, socket_path, connect, query)
    for clutch in (0.0, 1.0):
        service.take_sample(HELD_HANDS, dict.fromkeys(HELD_HANDS, _with_current_view(service, _buttons(a=clutch))))
    _arm_targets(service, connection, HELD_HANDS)
    return connection


@pytest.mark.parametrize(
    ('tool_rotation', 'shown'),
    [(None, keys.WRIST_LEFT_IMAGE), (False, keys.WRIST_LEFT_IMAGE), (True, keys.EXTERIOR_IMAGE)],
    ids=['default', 'off', 'no_wrist_view'],
)
def test_with_tool_rotation_off_or_no_wrist_view_each_arm_keeps_the_world_mapping(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    tool_rotation: bool | None,
    shown: str,
):
    connection = _both_on(service, socket_path, connect, tool_rotation=tool_rotation, headset_camera=shown)
    hands = _rolled_hands(0.5, shift=0.05)
    targets = _arm_targets(service, connection, hands)
    for arm, target in targets.items():
        expected = _world_target(arm, hands[service_module.ARM_CONTROLLERS[arm]])
        np.testing.assert_allclose(target.as_matrix, expected.as_matrix, atol=1e-6)
    turn = ', turn: world' if tool_rotation else ''
    lines = [line.text for line in service.view_text().lines if isinstance(line, Badge)]
    assert lines == [f'Left on{turn} (X: off)', f'Right on{turn} (A: off)']
    connection.close()


def test_with_tool_rotation_a_view_change_starts_the_new_mapping_from_the_target_for_the_arm_of_the_view_only(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _both_on(service, socket_path, connect, tool_rotation=True)
    before = _arm_targets(service, connection, _rolled_hands(0.3))
    service.choose_camera(keys.WRIST_LEFT_IMAGE)
    switched = _arm_targets(service, connection, _rolled_hands(0.3))
    for arm in ACROSS_POSES:
        np.testing.assert_allclose(switched[arm].as_matrix, before[arm].as_matrix, atol=1e-6)
    assert Badge('Left on, turn: tool (X: off)', TeleopService.CONTROL_ON_COLOUR) in service.view_text().lines
    assert Badge('Right on, turn: world (A: off)', TeleopService.CONTROL_ON_COLOUR) in service.view_text().lines

    hands = _rolled_hands(0.7)
    after = _arm_targets(service, connection, hands)
    left, right = keys.LEFT_ARM, keys.RIGHT_ARM
    # The gripper of the left arm rolls about its approach axis by the further roll of the hand
    turn = switched[left].rotation.inv * after[left].rotation
    np.testing.assert_allclose(turn.as_rotvec, [0.0, 0.0, 0.4], atol=1e-6)
    expected = _world_target(right, hands[webxr.RIGHT])
    np.testing.assert_allclose(after[right].as_matrix, expected.as_matrix, atol=1e-6)
    connection.close()


def test_with_tool_rotation_a_view_change_keeps_the_shift_axes_of_the_clutch(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    """The controller turns about the vertical after control comes on. A shift then moves the arm as before the view
    change."""
    connection = _both_on(service, socket_path, connect, tool_rotation=True)
    heading = geom.Rotation.from_rotvec(np.array([0.0, 0.6, 0.0]))  # y is up in the headset
    turned = {name: geom.Transform3D(hand.translation, heading * hand.rotation) for name, hand in HELD_HANDS.items()}
    _arm_targets(service, connection, turned)
    service.choose_camera(keys.WRIST_LEFT_IMAGE)
    switched = _arm_targets(service, connection, turned)
    shift = np.array([0.05, 0.02, -0.04])
    shifted = {name: geom.Transform3D(hand.translation + shift, hand.rotation) for name, hand in turned.items()}
    after = _arm_targets(service, connection, shifted)
    for arm in ACROSS_POSES:
        controller = service_module.ARM_CONTROLLERS[arm]
        expected = (
            _world_target(arm, shifted[controller]).translation - _world_target(arm, turned[controller]).translation
        )
        np.testing.assert_allclose(after[arm].translation - switched[arm].translation, expected, atol=1e-6)
    connection.close()


LEADER_OBS = {
    keys.TASK: OBS[keys.TASK],
    **{f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.JOINTS_SUFFIX}': q for arm, q in FOLLOWER_JOINTS.items()},
    **{keys.arm_channel(keys.GRIP, arm): grip for arm, grip in ARM_GRIPS.items()},
    **{f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.STATUS_SUFFIX}': RobotStatus.AVAILABLE for arm in ARM_GRIPS},
}


def _pedal(service: TeleopService) -> _Headset:
    """A pedal: it sends the buttons of the right controller with no pose."""
    pedal = _Headset(service)
    pedal.pose = pedal.left_pose = None
    return pedal


def _joints(step: Step, arm: str) -> np.ndarray:
    return step.commands[ARM_COMMANDS[arm]].positions


def test_with_leader_arms_each_arm_follows_its_leader_from_where_the_leader_meets_it(
    leader_service: TeleopService, leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    left, right = keys.LEFT_ARM, keys.RIGHT_ARM
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.hold(a=1.0)
        _assert_no_commands(leader_service, run, LEADER_OBS)
        assert (
            Badge('Left waits: move the leader to the arm, 0.50 rad apart (release A: off)', TeleopService.WAIT_COLOUR)
            in leader_service.view_text().lines
        )
        waits = np.all(leader_service.view(camera=False).image == TeleopService.WAIT_COLOUR, axis=-1)
        assert waits[:, : VIEW_SIZE[0] - 1].any() and not waits[:, VIEW_SIZE[0] - 1 :].any(), 'the wait line wraps'

        leaders[left].joints = FOLLOWER_JOINTS[left] + 0.05
        step = _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        np.testing.assert_allclose(_joints(step, left), FOLLOWER_JOINTS[left] + 0.05)
        assert step.commands[ARM_TARGET_GRIPS[left]] == pytest.approx(ARM_GRIPS[left])
        assert ARM_COMMANDS[right] not in step.commands
        assert Badge('Left on (release A: off)', TeleopService.CONTROL_ON_COLOUR) in leader_service.view_text().lines

        leaders[right].joints, leaders[right].grip = FOLLOWER_JOINTS[right], 0.9
        step = _drive_until(run, lambda step: ARM_COMMANDS[right] in step.commands, obs=LEADER_OBS)
        # The grip waits at the grip of the arm until the leader grip comes to it
        assert step.commands[ARM_TARGET_GRIPS[right]] == pytest.approx(ARM_GRIPS[right])
        leaders[right].grip = ARM_GRIPS[right] + 0.02
        _drive_until(
            run, lambda step: step.commands.get(ARM_TARGET_GRIPS[right]) == pytest.approx(0.52), obs=LEADER_OBS
        )
        leaders[right].joints, leaders[right].grip = FOLLOWER_JOINTS[right] + 0.3, 0.9
        step = _drive_until(
            run, lambda step: step.commands.get(ARM_TARGET_GRIPS[right]) == pytest.approx(0.9), obs=LEADER_OBS
        )
        np.testing.assert_allclose(_joints(step, right), FOLLOWER_JOINTS[right] + 0.3)

        pedal.hold()
        _drive_until(run, lambda step: not step.commands, obs=LEADER_OBS)
        assert not leader_service.state().control
        assert Badge('Left off (hold A: on)', TeleopService.CONTROL_OFF_COLOUR) in leader_service.view_text().lines
        _assert_no_commands(leader_service, run, LEADER_OBS)

        pedal.buttons = _buttons(b=1.0)
        _, end = _drive(run, 2.0, LEADER_OBS)
        assert end is PolicyEnd.COMPLETE
        run.close()
        _until_cleared(leader_service)
    assert not leaders[left].travels and not leaders[right].travels, 'plain teleop drives no leader'


def _with_status(status: RobotStatus) -> dict:
    return {**LEADER_OBS, f'{keys.arm_channel(keys.ROBOT_STATE, keys.LEFT_ARM)}{keys.STATUS_SUFFIX}': status}


@pytest.mark.parametrize(
    ('stop', 'line'),
    [
        ('silent_leader', 'Left off: connection lost, no leader data'),
        ('silent_pedal', 'Left off: connection lost, no pedal data'),
        ('pedal_gone', 'Left off: connection lost, no pedal data'),
        ('not_finite', 'Left off: the leader sends a value that is not finite'),
        ('error', 'Left off: the arm reports an error'),
    ],
)
def test_an_arm_stops_following_its_leader_until_the_pedal_is_pressed_again(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
    line: str,
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.hold(a=1.0)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)

        obs = LEADER_OBS
        if stop == 'silent_leader':
            leaders[left].silent = True
        elif stop == 'silent_pedal':
            monkeypatch.setattr(leader_service, 'silence_limit', 0.0)
        elif stop == 'pedal_gone':
            pedal.right_buttons_sent = False
        elif stop == 'not_finite':
            leaders[left].joints = np.full(6, np.nan)
        else:
            obs = _with_status(RobotStatus.ERROR)
        _drive_until(run, lambda step: ARM_COMMANDS[left] not in step.commands, obs=obs)
        assert any(record.getMessage().startswith(line) for record in caplog.records)
        monkeypatch.setattr(leader_service, 'silence_limit', 60.0)
        leaders[left].joints, leaders[left].silent = FOLLOWER_JOINTS[left], False
        pedal.right_buttons_sent = True
        # The pedal is still down, and following needs a new press of the pedal
        pedal.press_left(a=1.0)
        _assert_no_commands(leader_service, run, LEADER_OBS)

        pedal.hold()
        pedal.hold(a=1.0)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        run.close()


def test_an_arm_meets_its_leader_only_while_it_takes_commands(
    leader_service: TeleopService, leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    """A busy arm runs a move of its driver, so it neither meets its leader nor follows it."""
    left = keys.LEFT_ARM
    busy = _with_status(RobotStatus.BUSY)
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, leader_obs=busy, arms='BIMANUAL')
        pedal.hold(a=1.0)
        _assert_no_commands(leader_service, run, busy)
        leaders[left].joints = FOLLOWER_JOINTS[left] + 0.5
        _assert_no_commands(leader_service, run, LEADER_OBS)

        leaders[left].joints = FOLLOWER_JOINTS[left]
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        _drive_until(run, lambda step: ARM_COMMANDS[left] not in step.commands, obs=busy)
        leaders[left].joints = FOLLOWER_JOINTS[left] + 0.5
        _assert_no_commands(leader_service, run, LEADER_OBS)

        # The pedal is still down, so the arm follows once it meets its leader again
        leaders[left].joints = FOLLOWER_JOINTS[left]
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        run.close()


def _press_space(service: TeleopService) -> None:
    prompt = service.state()
    service.press_clutch_key(prompt.button_view, repeated=False)


@pytest.mark.parametrize('reversed_delivery', [True, False])
def test_a_second_space_before_a_repaint_leaves_the_clutch_off_in_either_delivery_order(
    leader_service: TeleopService, socket_path: Path, runtime: Executor, reversed_delivery: bool
):
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, arms='BIMANUAL')
        view = leader_service.state().button_view
        leader_service.press_clutch_key(view, repeated=reversed_delivery)
        if reversed_delivery:
            with pytest.raises(NoLeaderTrial, match='clutch changed'):
                leader_service.press_clutch_key(view, repeated=False)
        else:
            assert leader_service.state().key_clutch_in is not None
            leader_service.press_clutch_key(view, repeated=True)
        assert leader_service.state().key_clutch_in is None
        _assert_no_commands(leader_service, run, LEADER_OBS)
        _press_space(leader_service)
        assert leader_service.state().key_clutch_in is not None
        run.close()


def test_while_the_key_clutch_holds_the_wait_line_names_the_key_press_that_turns_the_arm_off(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    with (
        TeleopService(
            ServedUnixSocket(socket_path),
            ready_limit=60.0,
            silence_limit=60.0,
            hold_sec=HOLD_SEC,
            leaders=leaders,
            key_delay_sec=0.0,
        ) as service,
        _pedal(service) as pedal,
    ):
        run = _readied_run(service, pedal, runtime, socket_path, arms='BIMANUAL')
        _press_space(service)
        _assert_no_commands(service, run, LEADER_OBS)
        wait = Badge(
            'Left waits: move the leader to the arm, 0.50 rad apart (press Space: off)', TeleopService.WAIT_COLOUR
        )
        assert wait in service.view_text().lines
        run.close()


def test_a_key_clutch_holds_after_its_delay_with_no_pedal_and_its_next_press_stops_the_arm_at_once(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor, clock: _SkippingTime
):
    # Under the silence limit, so the skip of the delay leaves the leader reading fresh
    delay_sec, left = 30.0, keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with (
        TeleopService(
            ServedUnixSocket(socket_path),
            ready_limit=60.0,
            silence_limit=60.0,
            hold_sec=HOLD_SEC,
            leaders=leaders,
            key_delay_sec=delay_sec,
        ) as service,
        _pedal(service) as pedal,
    ):
        with pytest.raises(NoLeaderTrial):
            _press_space(service)
        run = _readied_run(service, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.sending = False

        _press_space(service)
        clutch_in = service.state().key_clutch_in
        assert clutch_in is not None and delay_sec - 5 < clutch_in <= delay_sec
        clock.skip(delay_sec - 5)
        _assert_no_commands(service, run, LEADER_OBS)
        clock.skip(5)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        assert service.state().key_clutch_in == 0.0

        _press_space(service)
        _drive_until(run, lambda step: not step.commands, seconds=0.3, obs=LEADER_OBS)
        assert service.state().key_clutch_in is None
        _assert_no_commands(service, run, LEADER_OBS)
        run.close()


def test_a_release_and_a_press_of_the_clutch_key_between_two_frames_make_the_arm_meet_its_leader_again(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with (
        TeleopService(
            ServedUnixSocket(socket_path),
            ready_limit=60.0,
            silence_limit=60.0,
            hold_sec=HOLD_SEC,
            leaders=leaders,
            key_delay_sec=0.0,
        ) as service,
        _pedal(service) as pedal,
    ):
        run = _readied_run(service, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.sending = False
        _press_space(service)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        _press_space(service)
        _press_space(service)
        moved = FOLLOWER_JOINTS[left] + 0.05
        leaders[left].joints = moved
        _drive_until(
            run,
            lambda step: ARM_COMMANDS[left] in step.commands and np.allclose(_joints(step, left), moved),
            obs=LEADER_OBS,
        )
        run.close()


@pytest.mark.parametrize('offset', [0.09, -0.09])
def test_the_first_target_after_a_meet_and_after_a_busy_move_is_within_the_meet_distance_of_the_arm(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    offset: float,
):
    """The arm starts to follow only near its leader, so its first step is at most ``meet_rad`` at each joint."""
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left] + offset
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.hold(a=1.0)
        for _ in range(2):
            step = _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
            assert np.abs(_joints(step, left) - FOLLOWER_JOINTS[left]).max() <= 0.1
            _drive_until(run, lambda step: ARM_COMMANDS[left] not in step.commands, obs=_with_status(RobotStatus.BUSY))
        run.close()


class _ControlsPedal:
    """A pedal that gives only controls to ``service``, one sample at each ``send``."""

    def __init__(self, service: TeleopService):
        self._service = service
        self._presses: dict[Control, int] = {CLUTCH: 0, CONFIRM: 0, CANCEL: 0}

    def send(self, *down: Control, press: Control | None = None) -> None:
        """A sample of the pedal with ``down`` down, after a press of ``press``."""
        if press is not None:
            self._presses[press] += 1
        self._service.take_controls(ControlSample(frozenset(down), dict(self._presses)))

    def see_prompt(self) -> None:
        self.send()
        self._service.report_window_prompt(self._service.state().button_view)
        self.send()

    def ready(self) -> None:
        """A press of confirm once the service waits for Ready."""
        _until_phase(self._service, Phase.READY_WAIT, seconds=60)
        self.see_prompt()
        self.send(CONFIRM, press=CONFIRM)
        self.send()


def test_a_pedal_that_gives_only_controls_readies_engages_and_completes_a_leader_trial(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    clock: _SkippingTime,
):
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    pedal = _ControlsPedal(leader_service)
    send = pedal.send
    with _in_thread(pedal.ready):
        run = start_policy(runtime, _policy(socket_path, arms='BIMANUAL'))
    _drive_until(run, lambda _: not leader_service.state().waiting_for_robot, obs=LEADER_OBS)
    pedal.see_prompt()
    send(CLUTCH, press=CLUTCH)
    _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
    send()
    _drive_until(run, lambda step: not step.commands, obs=LEADER_OBS)
    send(CONFIRM, press=CONFIRM)
    clock.skip(HOLD_SEC)
    send(CONFIRM)
    _, end = _drive(run, 2.0, LEADER_OBS)
    assert end is PolicyEnd.COMPLETE


def test_each_joint_target_of_a_leader_arm_carries_the_control_mode_of_the_service(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    address = ServedUnixSocket(socket_path)
    served = TeleopService(address, 60.0, 60.0, HOLD_SEC, leaders=leaders, control_mode=DROID_IMPEDANCE)
    with served, _pedal(served) as pedal:
        run = _readied_run(served, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.hold(a=1.0)
        move = _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        assert move.commands[ARM_COMMANDS[left]].mode == DROID_IMPEDANCE
        run.close()


def test_the_window_keys_and_the_clutch_key_with_no_pedal_ready_engage_and_complete_a_leader_trial(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor, clock: _SkippingTime
):
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with TeleopService(
        ServedUnixSocket(socket_path),
        60.0,
        60.0,
        HOLD_SEC,
        leaders=leaders,
        control_names=WINDOW_CONTROL_NAMES,
        key_delay_sec=0.0,
    ) as service:
        window_keys = _ControlsPedal(service)
        with _in_thread(window_keys.ready):
            run = start_policy(runtime, _policy(socket_path, arms='BIMANUAL'))
        _drive_until(run, lambda _: not service.state().waiting_for_robot, obs=LEADER_OBS)
        _press_space(service)
        window_keys.send()
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        _press_space(service)
        _drive_until(run, lambda step: not step.commands, obs=LEADER_OBS)
        assert Badge('Left off (press Space: on)', TeleopService.CONTROL_OFF_COLOUR) in service.view_text().lines
        window_keys.see_prompt()
        window_keys.send(CONFIRM, press=CONFIRM)
        clock.skip(HOLD_SEC)
        window_keys.send(CONFIRM)
        _, end = _drive(run, 2.0, LEADER_OBS)
        assert end is PolicyEnd.COMPLETE


def test_a_silence_of_the_window_keys_releases_the_clutch_key_and_stops_the_arm_until_a_new_press(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor, monkeypatch: pytest.MonkeyPatch
):
    """With no pedal, the window keys are the only way to stop the arm, so a closed window stops it."""
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with TeleopService(
        ServedUnixSocket(socket_path),
        60.0,
        60.0,
        HOLD_SEC,
        leaders=leaders,
        control_names=WINDOW_CONTROL_NAMES,
        key_delay_sec=0.0,
    ) as service:
        window_keys = _ControlsPedal(service)
        with _in_thread(window_keys.ready):
            run = start_policy(runtime, _policy(socket_path, arms='BIMANUAL'))
        _drive_until(run, lambda _: not service.state().waiting_for_robot, obs=LEADER_OBS)
        _press_space(service)
        window_keys.send()
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)

        monkeypatch.setattr(service, 'silence_limit', 0.3)
        _drive_until(run, lambda step: ARM_COMMANDS[left] not in step.commands, obs=LEADER_OBS)
        assert service.state().key_clutch_in is None

        monkeypatch.setattr(service, 'silence_limit', 60.0)
        window_keys.send()
        _assert_no_commands(service, run, LEADER_OBS)
        _press_space(service)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        run.close()


def _release_and_hold_a(pedal: _Headset) -> None:
    pedal.hold()
    pedal.hold(a=1.0)


@pytest.mark.parametrize(
    'repress', [_release_and_hold_a, _Headset.press_a_twice_in_one_sample], ids=['release_sample', 'count_only']
)
def test_a_release_and_a_press_of_the_pedal_between_two_frames_make_the_arm_meet_its_leader_again(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    repress: Callable[[_Headset], None],
):
    """A sample of the pedal up, or only a higher press count, shows the release."""
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.hold(a=1.0)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)

        leaders[left].joints = FOLLOWER_JOINTS[left] + 0.5
        repress(pedal)
        _drive_until(run, lambda step: ARM_COMMANDS[left] not in step.commands, obs=LEADER_OBS)
        _assert_no_commands(leader_service, run, LEADER_OBS)

        leaders[left].joints = FOLLOWER_JOINTS[left]
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        run.close()


def _gap_in_the_samples(pedal: _Headset) -> None:
    pedal.right_buttons_sent = False
    pedal.hold(a=1.0)
    pedal.right_buttons_sent = True
    pedal.hold(a=1.0)


def _silence_over_the_limit(pedal: _Headset) -> None:
    pedal.sending = False
    time.sleep(pedal._service.silence_limit + 0.15)
    pedal.sending = True
    pedal.hold(a=1.0)


def _press_before_a_gap(pedal: _Headset) -> None:
    pedal.hold()
    pedal.hold(a=1.0)
    _gap_in_the_samples(pedal)


@pytest.mark.parametrize(
    'gap',
    [_gap_in_the_samples, _Headset.lose_right_in_a_dropped_sample, _silence_over_the_limit, _press_before_a_gap],
    ids=['samples', 'counted_loss', 'silence', 'press_before_gap'],
)
def test_a_gap_in_the_pedal_data_between_two_frames_stops_the_arm_until_a_new_press(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    gap: Callable[[_Headset], None],
    monkeypatch: pytest.MonkeyPatch,
):
    """A press before the gap does not count after it."""
    monkeypatch.setattr(leader_service, 'silence_limit', 0.3)
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, arms='BIMANUAL')
        pedal.hold(a=1.0)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)

        gap(pedal)
        _drive_until(run, lambda step: ARM_COMMANDS[left] not in step.commands, obs=LEADER_OBS)
        _assert_no_commands(leader_service, run, LEADER_OBS)

        _release_and_hold_a(pedal)
        _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        run.close()


def test_a_leader_travels_on_while_the_clutch_key_holds_with_the_pedal_up_and_stops_at_the_key_release(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    left = keys.LEFT_ARM
    leaders[left].arrives = False
    with (
        TeleopService(
            ServedUnixSocket(socket_path),
            ready_limit=60.0,
            silence_limit=60.0,
            hold_sec=HOLD_SEC,
            leaders=leaders,
            key_delay_sec=0.0,
        ) as service,
        _pedal(service) as pedal,
    ):
        run = _leader_takeover_run(service, pedal, socket_path, runtime)
        _press_space(service)
        _drive_until(run, lambda step: bool(leaders[left].travels), obs=LEADER_OBS)
        _drive(run, 0.3, obs=LEADER_OBS)
        assert len(leaders[left].travels) == 1
        _press_space(service)
        assert leaders[left].travels[-1] is None
        run.close()


def test_a_release_of_the_clutch_frees_a_leader_that_travels_and_the_arms_hold(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    is_held: Callable[[Step], bool],
):
    left = keys.LEFT_ARM
    leaders[left].arrives = False
    manager = _policy(socket_path, takeover=True, arms='BIMANUAL')
    channels = (*ARM_COMMANDS.values(), *ARM_TARGET_GRIPS.values())
    limits = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
    model = _TwoGrips(ARM_GRIPS[left], ARM_GRIPS[keys.RIGHT_ARM])
    policy = SwitchHold(Dagger(model, manager), channels, dict.fromkeys(keys.BIMANUAL_ARMS, limits))
    with _pedal(leader_service) as pedal:
        with _press_in_ready_wait(leader_service, pedal, b=1.0):
            run = start_policy(runtime, policy)
        _drive_until(run, lambda _: not leader_service.state().waiting_for_robot, obs=LEADER_OBS)
        pedal.hold(a=1.0)
        _drive_until(run, lambda step: bool(leaders[left].travels), obs=LEADER_OBS)
        pedal.hold()
        _drive_until(run, lambda step: leaders[left].travels[-1] is None, obs=LEADER_OBS)
        held = _drive_until(run, is_held, obs=LEADER_OBS)
        np.testing.assert_allclose(_joints(held, keys.RIGHT_ARM), FOLLOWER_JOINTS[keys.RIGHT_ARM])
        run.close()


def test_a_leader_travels_again_when_its_held_arm_settles_away_from_the_first_target(
    leader_service: TeleopService, leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    """The arm keeps its last target while it holds, so it can still move after the clutch press."""
    left = keys.LEFT_ARM
    leaders[left].arrives = False
    joints = f'{keys.arm_channel(keys.ROBOT_STATE, left)}{keys.JOINTS_SUFFIX}'
    with _pedal(leader_service) as pedal:
        run = _leader_takeover_run(leader_service, pedal, socket_path, runtime)
        pedal.hold(a=1.0)
        _drive_until(run, lambda step: bool(leaders[left].travels), obs=LEADER_OBS)
        _drive(run, 0.1, obs={**LEADER_OBS, joints: FOLLOWER_JOINTS[left] + 0.01})
        assert len(leaders[left].travels) == 1

        settled = FOLLOWER_JOINTS[left] + 0.3
        _drive_until(run, lambda step: len(leaders[left].travels) == 2, obs={**LEADER_OBS, joints: settled})
        last = leaders[left].travels[-1]
        assert last is not None
        np.testing.assert_allclose(last, settled)
        run.close()


def _until_true(condition: Callable[[], bool], seconds: float = 3.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, 'the condition never held'
        time.sleep(0.005)


def _a_release_of_the_clutch(pedal: _Headset) -> None:
    pedal.hold()


def _a_silent_client(pedal: _Headset) -> None:
    """The client sends no frame request; the pedal stays held."""


@pytest.mark.parametrize('stop', [_a_release_of_the_clutch, _a_silent_client], ids=['release', 'silent_client'])
def test_a_leader_stops_its_travel_with_no_frame_request_on_a_release_or_a_silent_client(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    stop: Callable[[_Headset], None],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(leader_service, 'silence_limit', 0.3)
    left = keys.LEFT_ARM
    leaders[left].arrives = False
    with _pedal(leader_service) as pedal:
        run = _leader_takeover_run(leader_service, pedal, socket_path, runtime)
        pedal.hold(a=1.0)
        _drive_until(run, lambda step: bool(leaders[left].travels), obs=LEADER_OBS)
        stop(pedal)
        _until_true(lambda: leaders[left].travels[-1] is None)
        run.close()


def test_a_service_with_leader_arms_refuses_a_session_of_other_arms(leader_service: TeleopService, socket_path: Path):
    with pytest.raises(RuntimeError, match='leader arms drive'):
        _client(socket_path, session_query()).new_session()
    assert leader_service.phase is Phase.IDLE


# The pedals of the leader arms on a service with both inputs
LEADER_PEDALS = {Control.CLUTCH: 'the left pedal', Control.CONFIRM: 'the right pedal'}


def test_a_service_with_leaders_and_no_headset_opens_them_at_its_start_and_closes_them_at_rest_when_it_stops(
    socket_path: Path, leaders: dict[str | None, _Leader], runtime: Executor
):
    with TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders) as served:
        assert [leader.opens for leader in leaders.values()] == [1, 1]
        with _pedal(served) as pedal:
            run = _readied_run(served, pedal, runtime, socket_path, arms='BIMANUAL')
            run.close()
        assert [leader.closes for leader in leaders.values()] == [0, 0]
    assert [(leader.opens, leader.rests, leader.closes) for leader in leaders.values()] == [(1, 1, 1), (1, 1, 1)]


def _link_threads() -> int:
    return sum(thread.name == LINK_THREAD_NAME for thread in threading.enumerate())


def test_a_service_with_leaders_and_no_headset_does_not_start_when_a_leader_does_not_open(
    socket_path: Path, leaders: dict[str | None, _Leader]
):
    leaders[keys.RIGHT_ARM].open_fails = ConnectionError('the leader does not answer')
    before = _link_threads()
    with pytest.raises(ConnectionError, match='the leader does not answer'):
        TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders).__enter__()
    assert leaders[keys.LEFT_ARM].closes == leaders[keys.LEFT_ARM].opens
    assert _link_threads() == before


def test_leader_control_names_need_leader_arms_and_a_confirm(socket_path: Path, leaders: dict[str | None, _Leader]):
    with pytest.raises(ValueError, match='leader_control_names needs leader arms'):
        TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leader_control_names=LEADER_PEDALS)
    with pytest.raises(ValueError, match='leader_control_names must name confirm'):
        TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders, leader_control_names={})


def test_a_service_runs_no_leader_thread_before_it_starts_or_when_it_refuses_its_settings(
    socket_path: Path, leaders: dict[str | None, _Leader]
):
    before = _link_threads()
    TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders)
    with pytest.raises(ValueError, match='meet_rad'):
        TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders, meet_rad=0.0)
    assert _link_threads() == before


def test_a_service_with_both_inputs_takes_the_contact_buzz_for_the_headset(
    socket_path: Path, leaders: dict[str | None, _Leader]
):
    service = TeleopService(
        ServedUnixSocket(socket_path),
        60.0,
        60.0,
        HOLD_SEC,
        leaders=leaders,
        leader_control_names=LEADER_PEDALS,
        contact_force=10.0,
    )
    assert service.default_input is TeleopInput.HEADSET
    assert service.contact_fields == (protocol.STATUS, protocol.EE_WRENCH)


def test_a_service_with_leader_arms_refuses_a_session_that_asks_for_the_headset(
    leader_service: TeleopService, socket_path: Path
):
    with pytest.raises(RuntimeError, match='asks for the input HEADSET, and the service takes LEADERS'):
        _client(socket_path, session_query(arms='BIMANUAL', teleop_input='HEADSET')).new_session()
    assert leader_service.phase is Phase.IDLE


def test_a_service_with_no_leader_arms_refuses_a_session_that_asks_for_leader_arms(
    service: TeleopService, socket_path: Path
):
    with pytest.raises(RuntimeError, match='asks for the input LEADERS, and the service takes HEADSET'):
        _client(socket_path, session_query(teleop_input='LEADERS')).new_session()
    assert service.phase is Phase.IDLE


def test_a_session_that_names_the_input_of_its_service_drives_as_one_that_names_none(
    leader_service: TeleopService, leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor
):
    left = keys.LEFT_ARM
    with _pedal(leader_service) as pedal:
        run = _readied_run(leader_service, pedal, runtime, socket_path, arms='BIMANUAL', teleop_input='LEADERS')
        pedal.hold(a=1.0)
        leaders[left].joints = FOLLOWER_JOINTS[left]
        step = _drive_until(run, lambda step: ARM_COMMANDS[left] in step.commands, obs=LEADER_OBS)
        np.testing.assert_allclose(_joints(step, left), FOLLOWER_JOINTS[left])


def _leader_takeover_policy(socket_path: Path) -> Policy:
    """A model and the leader arms under a ``SwitchHold``."""
    manager = _policy(socket_path, takeover=True, arms='BIMANUAL')
    limits = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
    channels = (*ARM_COMMANDS.values(), *ARM_TARGET_GRIPS.values())
    model = _TwoGrips(ARM_GRIPS[keys.LEFT_ARM], ARM_GRIPS[keys.RIGHT_ARM])
    return SwitchHold(Dagger(model, manager), channels, dict.fromkeys(keys.BIMANUAL_ARMS, limits))


def _leader_takeover_run(service: TeleopService, pedal: _Headset, socket_path: Path, runtime: Executor) -> PolicyRun:
    """A run of ``_leader_takeover_policy``, past Ready, where the model drives."""
    with _press_in_ready_wait(service, pedal, b=1.0):
        run = start_policy(runtime, _leader_takeover_policy(socket_path))
    first = run.send(LEADER_OBS)
    assert first is not None and first.outputs[CONTROL_SOURCE] == BASE
    return run


def test_a_leader_takeover_holds_the_arms_while_the_leaders_travel_to_them_and_a_press_of_b_hands_back(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    runtime: Executor,
    is_held: Callable[[Step], bool],
):
    left, right = keys.LEFT_ARM, keys.RIGHT_ARM
    with _pedal(leader_service) as pedal:
        run = _leader_takeover_run(leader_service, pedal, socket_path, runtime)
        assert leader_service.view_text().lines[1] == Badge('Model selected', TeleopService.CONTROL_OFF_COLOUR)

        pedal.hold(a=1.0)
        held = _drive_until(run, is_held, obs=LEADER_OBS)
        for arm in (left, right):
            np.testing.assert_allclose(_joints(held, arm), FOLLOWER_JOINTS[arm])
        hints = [line.text for line in leader_service.view_text().lines if isinstance(line, Badge)]
        assert any('hands off' in text for text in hints)
        assert all('move the leader' not in text for text in hints)
        # Each leader travels by its motors to its arm, and its arm follows it from there
        taken = _drive_until(run, lambda step: not is_held(step), obs=LEADER_OBS)
        assert taken.outputs[CONTROL_SOURCE] == MANAGER
        np.testing.assert_allclose(_joints(taken, left), FOLLOWER_JOINTS[left])
        for arm in (left, right):
            first, free = leaders[arm].travels
            assert first is not None and free is None
            np.testing.assert_allclose(first, FOLLOWER_JOINTS[arm])

        pedal.hold()
        released = _drive_until(run, is_held, obs=LEADER_OBS)
        np.testing.assert_allclose(_joints(released, left), FOLLOWER_JOINTS[left])
        pedal.tap_b()
        _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == BASE, obs=LEADER_OBS)

        pedal.right_buttons_sent = False
        with pytest.raises(RuntimeError, match='Lost tracking of the pedal or a leader arm'):
            _drive(run, 5.0, obs=LEADER_OBS)


def test_a_press_of_b_after_a_press_of_the_clutch_between_two_frames_hands_the_arms_back(
    leader_service: TeleopService, socket_path: Path, runtime: Executor, is_held: Callable[[Step], bool]
):
    with _pedal(leader_service) as pedal:
        run = _leader_takeover_run(leader_service, pedal, socket_path, runtime)
        pedal.hold(a=1.0)
        _drive_until(run, is_held, obs=LEADER_OBS)
        pedal.hold()
        _drive(run, 0.1, obs=LEADER_OBS)

        pedal.hold(a=1.0)
        pedal.tap_b(a=1.0)
        _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == BASE, obs=LEADER_OBS)
        run.close()


def test_a_leader_takeover_from_a_pedal_that_gives_only_controls_holds_the_arms_and_hands_them_back(
    leader_service: TeleopService, socket_path: Path, runtime: Executor, is_held: Callable[[Step], bool]
):
    pedal = _ControlsPedal(leader_service)
    with _in_thread(pedal.ready):
        run = start_policy(runtime, _leader_takeover_policy(socket_path))
    _drive_until(run, lambda _: not leader_service.state().waiting_for_robot, obs=LEADER_OBS)
    pedal.see_prompt()
    pedal.send(CLUTCH, press=CLUTCH)
    held = _drive_until(run, is_held, obs=LEADER_OBS)
    np.testing.assert_allclose(_joints(held, keys.RIGHT_ARM), FOLLOWER_JOINTS[keys.RIGHT_ARM])
    pedal.see_prompt()
    pedal.send(CONFIRM, press=CONFIRM)
    pedal.send()
    _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == BASE, obs=LEADER_OBS)
    run.close()


@pytest.mark.parametrize('control', [CONFIRM, CANCEL])
def test_a_pedal_cannot_answer_until_the_window_shows_the_request_and_the_pedal_comes_up(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], control: Control
):
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    pedal = _ControlsPedal(leader_service)
    pedal.ready()
    connection.wait_open()
    request = {
        protocol.TASK: 'Pick up the cube',
        **{keys.arm_channel(protocol.JOINTS, arm): q for arm, q in FOLLOWER_JOINTS.items()},
        CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json(),
    }
    before = leader_service.state().button_view
    assert ANSWER not in connection.frame(request)
    prompt, text = leader_service.text_snapshot()
    assert APPROVE.reason in text.lines
    assert prompt.needs_window_prompt
    leader_service.report_window_prompt(before)
    pedal.send(control, press=control)
    pedal.send()
    assert ANSWER not in connection.frame(request)
    pedal.send(control, press=control)
    leader_service.report_window_prompt(prompt.button_view)
    assert not leader_service.state().needs_window_prompt
    pedal.send(control)
    pedal.send()
    assert ANSWER not in connection.frame(request)
    pedal.send(control, press=control)
    answer = AnswerPress.model_validate(connection.frame(request)[ANSWER])
    assert answer.answer is (HelpAnswer.YES if control is CONFIRM else HelpAnswer.NO)


@pytest.mark.parametrize('expired', [True, False])
def test_a_pedal_needs_a_new_paint_and_release_when_the_window_vanishes(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], expired: bool
):
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    _until_phase(leader_service, Phase.READY_WAIT)
    pedal = _ControlsPedal(leader_service)
    old = leader_service.state().button_view
    pedal.see_prompt()
    if expired:
        time.sleep(leader_service.WINDOW_PROMPT_NS / 1e9 + 0.01)
    else:
        leader_service.report_window_prompt(old, visible=False)
    # A late response to the previous poll cannot bring the hidden window back.
    leader_service.report_window_prompt(old)
    pedal.send(CONFIRM, press=CONFIRM)
    assert leader_service.phase is Phase.READY_WAIT
    view = leader_service.state().button_view
    assert view > old
    leader_service.report_window_prompt(view)
    pedal.send(CONFIRM, press=CONFIRM)
    assert leader_service.phase is Phase.READY_WAIT
    pedal.send()
    pedal.send(CONFIRM, press=CONFIRM)
    connection.wait_open()
    assert leader_service.phase is Phase.RUNNING


@pytest.mark.parametrize('release_sample', [True, False])
def test_an_unseen_repress_does_not_keep_or_start_leader_control(
    leader_service: TeleopService,
    leaders: dict[str | None, _Leader],
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    release_sample: bool,
):
    left = keys.LEFT_ARM
    leaders[left].joints = FOLLOWER_JOINTS[left]
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    pedal = _ControlsPedal(leader_service)
    pedal.ready()
    connection.wait_open()
    request = {
        protocol.TASK: 'Pick up the cube',
        **{keys.arm_channel(protocol.JOINTS, arm): q for arm, q in FOLLOWER_JOINTS.items()},
        **{keys.arm_channel(protocol.GRIP, arm): [0.0] for arm in FOLLOWER_JOINTS},
        **{keys.arm_channel(protocol.STATUS, arm): RobotStatus.AVAILABLE for arm in FOLLOWER_JOINTS},
    }
    assert connection.frame(request) == {}
    pedal.see_prompt()
    pedal.send(CLUTCH, press=CLUTCH)
    if release_sample:
        # Both presses and the release fall between two policy frames.
        pedal.send()
    else:
        connection.frame(request)
        assert leader_service.state().control
    leaders[left].joints = FOLLOWER_JOINTS[left] + 0.5
    leader_service.report_window_prompt(leader_service.state().button_view, visible=False)
    pedal.send(CLUTCH, press=CLUTCH)
    answer = connection.frame(request)
    assert not leader_service.state().control
    assert not leaders[left].travels
    if release_sample:
        assert answer == {}
    else:
        assert answer[HOLD]
        np.testing.assert_allclose(answer[keys.arm_channel(ACTION, left)][:-1], FOLLOWER_JOINTS[left])


def test_a_leader_ignores_a_clutch_with_no_current_view_but_a_hold_can_always_give_up(
    leader_service: TeleopService, socket_path: Path, runtime: Executor, is_held: Callable[[Step], bool]
):
    pedal = _ControlsPedal(leader_service)
    with _in_thread(pedal.ready):
        run = start_policy(runtime, _leader_takeover_policy(socket_path))
    _drive_until(run, lambda _: not leader_service.state().waiting_for_robot, obs=LEADER_OBS)
    counts: dict[Control, int] = {CLUTCH: 0, CONFIRM: 0, CANCEL: 0}
    counts[CONFIRM] = 1
    current = leader_service.state().button_view
    for view in ({}, {CLUTCH: current - 1}, {CLUTCH: None}):
        counts[CLUTCH] += 1
        leader_service.take_controls(ControlSample(frozenset({CLUTCH}), dict(counts), press_views=view))
        step = run.send(LEADER_OBS)
        assert step is not None and step.outputs[CONTROL_SOURCE] == BASE
        leader_service.take_controls(ControlSample(frozenset(), dict(counts), press_views={}))
    counts[CLUTCH] += 1
    leader_service.take_controls(ControlSample(frozenset({CLUTCH}), dict(counts), press_views={CLUTCH: current}))
    _drive_until(run, is_held, obs=LEADER_OBS)
    counts[CANCEL] += 1
    stop = ControlSample(frozenset({CANCEL}), dict(counts), press_views={})
    leader_service.take_controls(stop)
    time.sleep(HOLD_SEC + 0.05)
    leader_service.take_controls(stop)
    assert _drive(run, 2.0, obs=LEADER_OBS)[1] is PolicyEnd.GIVE_UP
    run.close()


def test_a_leader_takeover_that_ends_after_its_first_frame_leaves_no_trial_to_resume(
    leader_service: TeleopService, socket_path: Path, runtime: Executor
):
    with _pedal(leader_service) as pedal:
        _leader_takeover_run(leader_service, pedal, socket_path, runtime).close()
        _until_phase(leader_service, Phase.IDLE)


@pytest.mark.parametrize(
    'gap',
    [_gap_in_the_samples, _Headset.lose_right_in_a_dropped_sample, _silence_over_the_limit],
    ids=['samples', 'counted_loss', 'silence'],
)
def test_a_gap_in_the_pedal_data_between_two_frames_ends_a_leader_takeover(
    leader_service: TeleopService,
    socket_path: Path,
    runtime: Executor,
    gap: Callable[[_Headset], None],
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(leader_service, 'silence_limit', 0.3)
    with _pedal(leader_service) as pedal:
        run = _leader_takeover_run(leader_service, pedal, socket_path, runtime)
        gap(pedal)
        with pytest.raises(RuntimeError, match='Lost tracking of the pedal or a leader arm'):
            run.send(LEADER_OBS)


def test_a_leader_trial_names_the_controls_by_the_names_it_is_given(
    socket_path: Path, leaders: dict[str | None, _Leader], connect: Callable[..., Any]
):
    names = {CLUTCH: PedalPosition.CENTRE, CONFIRM: PedalPosition.RIGHT}
    with TeleopService(
        ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders, control_names=names
    ) as served:
        connection = connect(socket_path, session_query(arms='BIMANUAL'))
        _until_phase(served, Phase.READY_WAIT)
        assert served.view_text().lines == ('Human trial', 'Press the right pedal: Ready')
        served.cancel_ready_wait(served.state().button_view)
        connection.close()


def test_a_leader_service_refuses_control_names_with_no_confirm(socket_path: Path, leaders: dict[str | None, _Leader]):
    with pytest.raises(ValueError, match='must name confirm'):
        TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders, control_names={})


def test_a_service_with_no_leader_arms_refuses_control_names_with_no_clutch(socket_path: Path):
    with pytest.raises(ValueError, match='must name the clutch'):
        TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, control_names={CONFIRM: 'B'})


def test_a_keyboard_handback_releases_space_so_the_next_press_takes_over(
    leaders: dict[str | None, _Leader], socket_path: Path, runtime: Executor, is_held: Callable[[Step], bool]
):
    with TeleopService(
        ServedUnixSocket(socket_path), 60, 60, 1, leaders=leaders, control_names=WINDOW_CONTROL_NAMES, key_delay_sec=0
    ) as service:
        window = _ControlsPedal(service)
        with _in_thread(window.ready):
            run = start_policy(runtime, _leader_takeover_policy(socket_path))
        _drive_until(run, lambda _: not service.state().waiting_for_robot, obs=LEADER_OBS)
        activate = service.state().button_view
        _press_space(service)
        window.send()
        _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == MANAGER and not is_held(step), obs=LEADER_OBS)
        release = service.state().button_view
        window.see_prompt()
        window.send(CONFIRM, press=CONFIRM)
        window.send()
        _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == BASE, obs=LEADER_OBS)
        assert service.state().key_clutch_in is None
        with pytest.raises(NoLeaderTrial, match='changed'):
            service.press_clutch_key(release, repeated=False)
        with pytest.raises(NoLeaderTrial, match='changed'):
            service.press_clutch_key(activate, repeated=False)
        assert service.state().key_clutch_in is None
        _press_space(service)
        window.send()
        _drive_until(run, lambda step: step.outputs[CONTROL_SOURCE] == MANAGER and not is_held(step), obs=LEADER_OBS)
        run.close()


def test_a_leader_takeover_with_only_the_clutch_key_names_the_key(
    socket_path: Path, leaders: dict[str | None, _Leader], connect: Callable[..., Any]
):
    with TeleopService(
        ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders, control_names=WINDOW_CONTROL_NAMES
    ) as served:
        connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
        _until_phase(served, Phase.READY_WAIT)
        assert 'Press Space: take over. Tap Enter: hand back' in served.view_text().lines
        served.cancel_ready_wait(served.state().button_view)
        connection.close()


def test_a_service_with_leader_arms_refuses_the_contact_buzz(socket_path: Path, leaders: dict[str | None, _Leader]):
    with pytest.raises(ValueError, match='the contact buzz needs a controller in the hand'):
        TeleopService(ServedUnixSocket(socket_path), 60.0, 60.0, HOLD_SEC, leaders=leaders, contact_force=10.0)


def test_in_a_one_arm_session_the_left_controller_drives_nothing(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path)
        headset.press_left(a=1.0)
        headset.left_pose = _raised(LEFT_HAND)
        _assert_no_commands(service, run)
        assert not service.state().control
        run.close()


@pytest.mark.parametrize(
    'params', [{}, {'image_fps': 30}, {'video_bitrate': 2_000_000}], ids=['jpeg', 'jpeg-in-the-background', 'h264']
)
def test_the_service_shows_the_camera_image_of_the_run(service, socket_path, runtime, params):
    width, height = VIEW_SIZE
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, cameras=[keys.EXTERIOR_IMAGE], **params)
        # The view is black until the first frame request brings the image. The first H.264 frame writes to new memory
        # of the encoder, and on a loaded host its page faults can take 10 s.
        _drive_until(run, lambda _: service.view().image[height // 2, width // 2].any(), seconds=30.0)
        view = service.view().image
        assert view.shape == (height, width, 3)
        assert abs(int(view[height // 2, width // 2, 0]) - 128) < 10
        run.close()


def test_the_client_sends_the_cameras_that_the_session_names(service, socket_path, runtime):
    obs = {**OBS, keys.WRIST_IMAGE: np.zeros((24, 32, 3), dtype=np.uint8)}
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, cameras=[keys.WRIST_IMAGE])
        deadline = time.monotonic() + 5
        while service.state().cameras != (keys.WRIST_IMAGE,):
            assert time.monotonic() < deadline, 'the service got no camera image'
            run.send(obs)
            time.sleep(0.01)
        run.close()


def test_a_cancel_fails_the_run_before_its_first_step(service, socket_path, runtime):
    with _Headset(service) as headset, _press_in_ready_wait(service, headset, stick=1.0):
        with pytest.raises(RuntimeError, match='cancelled the trial'):
            start_policy(runtime, _policy(socket_path))
    _until_cleared(service)


def test_no_ready_within_the_ready_limit_fails_the_run(socket_path, runtime):
    with TeleopService(ServedUnixSocket(socket_path), ready_limit=0.3, silence_limit=0.1, hold_sec=HOLD_SEC) as service:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match='ready limit'):
            start_policy(runtime, _policy(socket_path))
        assert time.monotonic() - started < 0.3 + 2.0
        _until_cleared(service)


def test_the_end_of_the_ready_limit_says_when_no_controller_data_came_in_the_wait(socket_path):
    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=0.2, silence_limit=0.1, hold_sec=HOLD_SEC)
    with pytest.raises(service_module.TrialNotStarted, match='ready limit.*no controller data came in the wait'):
        service.wait_for_ready(protocol.SessionParams(), threading.Event())
    with _Headset(service), pytest.raises(service_module.TrialNotStarted, match='ready limit') as raised:
        service.wait_for_ready(protocol.SessionParams(), threading.Event())
    assert 'controller data' not in str(raised.value)


def test_the_state_says_whether_a_sample_came_within_the_silence_limit(socket_path: Path, clock: _SkippingTime):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 60.0, HOLD_SEC)
    assert not service.state().tracked
    _take(service, _buttons())
    assert service.state().tracked
    clock.skip(30.0)
    assert service.state().tracked
    clock.skip(30.0)
    assert not service.state().tracked


def test_a_sample_that_tracks_no_controller_is_no_controller_data(socket_path):
    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=0.2, silence_limit=60.0, hold_sec=HOLD_SEC)
    no_controller = {webxr.LEFT: None, webxr.RIGHT: None}
    service.take_sample(no_controller, no_controller)
    service.take_sample({webxr.RIGHT: HAND}, {webxr.RIGHT: ControllerButtons((1.0,), (0,))})
    assert not service.state().tracked
    headset = _Headset(service)
    headset.pose = headset.left_pose = None
    headset.buttons = headset.left_buttons = ControllerButtons((), ())
    with headset, pytest.raises(service_module.TrialNotStarted) as raised:
        service.wait_for_ready(protocol.SessionParams(), threading.Event())
    assert 'no controller data came in the wait' in str(raised.value)


def test_a_ready_wait_longer_than_the_infer_timeout_still_ends_with_ready(socket_path, runtime):
    """The wait for Ready is the preparation of the session, so the infer timeout does not bound it."""
    with TeleopService(
        ServedUnixSocket(socket_path), ready_limit=10.0, silence_limit=0.1, hold_sec=HOLD_SEC
    ) as service:
        policy = RemotePolicy('websocket_unix', UnixSocketAddress(socket_path, SESSION_PATH, ''), infer_timeout=1.0)
        with _Headset(service) as headset:

            def press_late() -> None:
                _until_phase(service, Phase.READY_WAIT)
                time.sleep(1.5)
                headset.press(b=1.0)

            with _in_thread(press_late):
                run = start_policy(runtime, policy)
                assert service.phase is Phase.RUNNING
            run.close()


# A teleoperator on a real rig can take about this long to get ready, and the opening of the session waits for it.
TELEOPERATOR_GETS_READY_SEC = 300.0


class _FakeTime:
    """The ``time`` module as one module sees it, on a clock that moves only when that module sleeps or waits, or when
    the test sets ``now``.

    It replaces the module's ``time`` name, not the attributes of ``time``: a thread that an earlier test left
    running and that sleeps would otherwise move this clock too."""

    time_ns = staticmethod(time.time_ns)

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def monotonic_ns(self) -> int:
        return round(self.now * 1e9)

    def sleep(self, seconds: float) -> None:
        self.now += seconds


# A client stack the fake teleop server declares on Ready.
_TELEOP_STACK = Sequential(EndOnField(), HoldLatestCommands(fps=1.0))


class _ReadyWaitOnAFakeClock(wire.ClientConnection):
    """A teleop session on the fake clock ``clock``: a waiting status at each interval of the model server, and Ready
    at ``ready_at``. A wait that ends before the next message advances the clock and times out. After Ready, the
    server echoes the end of the session."""

    def __init__(self, clock: _FakeTime, ready_at: float):
        self._clock = clock
        self._ready_at = ready_at
        self._next_waiting = clock.now
        self._sent: list[bytes] = []

    def send(self, message: bytes, timeout: float | None = None) -> None:
        assert self._clock.now >= self._ready_at, 'the opening sends nothing before Ready'
        self._sent.append(message)

    def recv(self, timeout: float | None = None) -> bytes:
        if self._sent:
            return self._sent.pop(0)
        arrives = min(self._next_waiting, self._ready_at)
        if timeout is not None and arrives - self._clock.now > timeout:
            self._clock.now += timeout
            raise TimeoutError('no message within the timeout')
        self._clock.now = max(self._clock.now, arrives)
        if arrives == self._ready_at:
            return serialise({
                STATUS: ServerStatus.READY,
                PROTOCOL_VERSION: ProtocolVersion.V3.value,
                META: {server_keys.LOCAL_STACK: _TELEOP_STACK.to_spec()},
                SESSION_ID: 'teleop',
            })
        self._next_waiting += ModelServer.WAITING_INTERVAL_SEC
        return serialise({STATUS: ServerStatus.WAITING})

    def close(self, timeout: float | None = None) -> str:
        return 'closed'


def test_the_default_deadlines_of_a_teleop_policy_outlast_a_five_minute_wait_for_ready(
    runtime: Executor, statics: dict[str, Any]
):
    """A run of ``cfg.policy.teleop`` with its default deadlines starts when Ready comes after five minutes."""
    clock = _FakeTime()
    ready_at = TELEOPERATOR_GETS_READY_SEC + ModelServer.WAITING_INTERVAL_SEC
    policy = positronic.cfg.policy.teleop.instantiate()
    with (
        patch.object(WebsocketUnixClientWire, 'dial', return_value=_ReadyWaitOnAFakeClock(clock, ready_at)),
        patch('positronic.offboard.client.time', clock),
    ):
        run = start_policy(runtime, policy)
    try:
        assert statics[policy_keys.SESSION_ID] == 'teleop'
        assert clock.now == ready_at
    finally:
        run.close()


def test_a_silent_headset_reads_as_not_tracked_and_turns_control_off(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path)
        headset.press(a=1.0)
        _drive_until(run, lambda _: service.state().control)
        headset.pose = None
        _drive_until(run, lambda step: not service.state().control and not step.commands)
        headset.pose = geom.Transform3D(HAND.translation + np.array([0.0, 0.0, 0.05]), HAND.rotation)
        _assert_no_commands(service, run)
        run.close()


def test_the_service_refuses_a_second_session_while_a_trial_runs(service, socket_path, runtime):
    with _Headset(service) as headset:
        first = _readied_run(service, headset, runtime, socket_path)
        with pytest.raises(RuntimeError, match='one session at a time'):
            _client(socket_path).new_session()
        first.close()


def test_a_session_with_a_wrong_operator_position_is_refused_at_connect(service, socket_path):
    with pytest.raises(RuntimeError, match='operator_position must be one of'):
        _client(socket_path, 'operator_position="SIDE"').new_session()


def test_a_session_with_a_headset_camera_that_it_does_not_send_is_refused_at_connect(service, socket_path):
    with pytest.raises(RuntimeError, match='headset_camera must be one of the cameras'):
        _client(socket_path, 'headset_camera="image.wrist"').new_session()


def test_a_session_with_unknown_arms_is_refused_at_connect(service, socket_path):
    with pytest.raises(RuntimeError, match='arms must be one of ONE, BIMANUAL'):
        _client(socket_path, 'arms="BOTH"').new_session()


def test_a_warm_up_parameter_is_refused_at_connect_as_an_unknown_parameter(service, socket_path):
    with pytest.raises(RuntimeError, match="Unknown session parameters: \\['warm_up'\\]"):
        _client(socket_path, 'warm_up=true').new_session()
    assert service.phase is Phase.IDLE


@pytest.mark.parametrize('parameter', ['license', 'intervention_license'])
def test_the_client_cannot_state_the_intervention_license(service, socket_path, parameter):
    with pytest.raises(RuntimeError, match='Unknown session parameters'):
        _client(socket_path, f'takeover=true&{parameter}="terms"').new_session()
    assert service.phase is Phase.IDLE


@pytest.mark.parametrize('params', [{'operator_position': None}, {'takeover': 'false'}])
def test_takeover_requires_a_boolean_and_a_clutch(params):
    with pytest.raises(ValueError, match='takeover'):
        session_query(**{'takeover': True, **params})


def test_a_session_with_a_jpeg_quality_out_of_range_is_refused_at_connect(service, socket_path):
    with pytest.raises(RuntimeError, match='jpeg_quality must be an integer between 0 and 100'):
        _client(socket_path, 'jpeg_quality=101').new_session()
    assert service.phase is Phase.IDLE


def test_a_session_query_refuses_a_wrong_value_or_an_unknown_parameter():
    with pytest.raises(ValueError, match='operator_position must be one of'):
        session_query(operator_position='SIDE')
    with pytest.raises(TypeError, match='fps'):
        session_query(fps=10)
    with pytest.raises(ValueError, match='cameras must be a list of camera names'):
        session_query(cameras=keys.WRIST_IMAGE)
    with pytest.raises(ValueError, match='headset_camera must be one of the cameras'):
        session_query(cameras=[keys.WRIST_IMAGE], headset_camera=keys.EXTERIOR_IMAGE)
    with pytest.raises(ValueError, match='must not be a field of a frame request'):
        session_query(cameras=[protocol.TASK])
    with pytest.raises(ValueError, match='must not be a field of a frame request'):
        session_query(arms='BIMANUAL', cameras=[keys.arm_channel(protocol.GRIP, keys.LEFT_ARM)])
    with pytest.raises(ValueError, match='must not be a field of a frame request'):
        session_query(cameras=[protocol.EE_WRENCH])
    with pytest.raises(ValueError, match='must not be a field of a frame request'):
        session_query(cameras=[keys.arm_channel(protocol.JOINTS, None)])
    with pytest.raises(ValueError, match='must not be a field of a frame request'):
        session_query(cameras=[protocol.STATUS])
    with pytest.raises(ValueError, match='jpeg_quality must be an integer between 0 and 100'):
        session_query(jpeg_quality=90.5)
    with pytest.raises(ValueError, match='video_bitrate must be a positive integer'):
        session_query(video_bitrate=0)
    with pytest.raises(ValueError, match='video_fps must be a positive integer'):
        session_query(video_fps=2.5)
    with pytest.raises(ValueError, match='hand_cutoff_hz must be finite and positive'):
        session_query(hand_cutoff_hz=0)
    with pytest.raises(ValueError, match='image_fps must be a positive integer'):
        session_query(image_fps=0)
    with pytest.raises(ValueError, match='image_fps sends JPEG images, and a session with a video_bitrate sends H.264'):
        session_query(image_fps=30, video_bitrate=1_000_000)
    with pytest.raises(TypeError, match='warm_up'):
        session_query(warm_up=True)
    with pytest.raises(ValueError, match='remote must be a boolean'):
        session_query(remote='true')
    with pytest.raises(ValueError, match='teleop_input must be one of HEADSET, LEADERS, or null'):
        session_query(teleop_input='PEDAL')
    assert protocol.SessionParams.from_json(None, 'ONE', [], teleop_input='LEADERS').teleop_input is (
        protocol.TeleopInput.LEADERS
    )
    assert protocol.SessionParams(teleop_input=protocol.TeleopInput.HEADSET).to_json()['teleop_input'] == 'HEADSET'
    assert session_query(operator_position=None, cameras=[keys.WRIST_IMAGE]) == (
        'operator_position=null&cameras=%5B%22image.wrist%22%5D'
    )


def test_session_params_refuse_an_operator_position_that_is_no_operator_position():
    with pytest.raises(ValueError, match="operator_position must be one of .*, got '.BACK'"):
        protocol.SessionParams('.BACK')  # pyright: ignore[reportArgumentType]
    assert protocol.SessionParams(None).operator() is None


def test_the_client_stack_ends_the_run_outside_a_schedule_that_asks_for_one_frame_at_a_time():
    stack = TeleopModel.client_stack(protocol.SessionParams(cameras=(keys.WRIST_IMAGE,)))
    end, playback, codec = stack['seq']
    assert end['name'] == EndOnField.WIRE_NAME
    assert playback['name'] == HoldLatestCommands.WIRE_NAME
    assert EndCommand.WIRE_NAME in json.dumps(codec)


def test_the_client_stack_carries_the_waiting_help_request_to_the_service_and_the_answer_press_back():
    stack = TeleopModel.client_stack(protocol.SessionParams(cameras=(keys.WRIST_IMAGE,)))
    assert protocol.HelpFields.WIRE_NAME in json.dumps(stack)
    fields = from_spec(protocol.HelpFields().to_spec())
    assert isinstance(fields, protocol.HelpFields)
    waiting = {CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    assert fields.encode({**OBS, **waiting}) == waiting
    assert fields.encode(OBS) == {}
    press = AnswerPress(answer=HelpAnswer.NO, time=7, n=1).to_commands()
    target = ROBOT_POSE.as_vector(geom.Rotation.Representation.QUAT).tolist()
    assert fields.decode([{**press, ACTION: target}, {ACTION: target}]) == [press, {}]


@pytest.mark.parametrize('arms', list(protocol.Arms))
def test_the_client_stack_states_the_grip_point_as_the_frame_of_the_pose_and_the_target_of_each_arm(arms):
    client_stack = TeleopModel.client_stack(protocol.SessionParams(cameras=(keys.WRIST_IMAGE,), arms=arms))
    stack = declared_stack({server_keys.LOCAL_STACK: client_stack})
    frames = ee_frames(stack.meta())
    for arm in arms.value:
        pose = f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_POSE_SUFFIX}'
        target = f'{keys.arm_channel(keys.ROBOT_COMMAND, arm)}{keys.POSE_SUFFIX}'
        assert frames[pose] == frames[target] == EEFrame(site=GRIPPER_SITE)


# A wrench estimate with no contact that is not zero, as the Franka gives with a gripper on it, and with a push of 15 N
FREE_WRENCH = np.array([3.0, -2.0, 5.0, 0.0, 0.0, 0.0])
PUSHED_WRENCH = FREE_WRENCH + np.array([0.0, 0.0, 15.0, 0.0, 0.0, 0.0])
STATUSES = {
    arm: f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.STATUS_SUFFIX}'
    for arm in (*keys.ONE_ARM, *keys.BIMANUAL_ARMS)
}
CONTACT_OBS = {**OBS, STATUSES[None]: RobotStatus.AVAILABLE}


def _estimates(obs: dict, *wrench_keys: str) -> Iterator[dict]:
    """``obs`` without end. The torque of each wrench differs in each one, as in an estimate: a wrench that reads the
    same is an arm error (`contact_frozen_sec`). A frame takes only some of them, so no two are the same."""
    for index in itertools.count():
        noise = np.array([0.0, 0.0, 0.0, 1e-4 * index, 0.0, 0.0])
        yield {**obs, **{key: obs[key] + noise for key in wrench_keys}}


@pytest.fixture
def contact_service(socket_path, request):
    """A service with the force rule and the lag rule on, or with the rules that the parameter of the test names."""
    rules = getattr(request, 'param', {'contact_force': 10.0, 'contact_lag': 0.02})
    with TeleopService(
        ServedUnixSocket(socket_path),
        ready_limit=60.0,
        silence_limit=60.0,
        hold_sec=HOLD_SEC,
        contact_after_error_sec=1.0,
        **rules,
    ) as served:
        yield served


def _contact_logs(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if 'contact' in record.getMessage()]


# A frame request of the arm with no contact, and the time between two frames of a session that a test drives
CONTACT_REQUEST = {**FRAME_REQUEST, protocol.STATUS: RobotStatus.AVAILABLE}
FRAME_SEC = 0.01


def _contact_frames(connection, clock: _FakeTime, requests: Iterator[dict], seconds: float) -> None:
    """Send each next one of ``requests`` as one frame each ``FRAME_SEC`` of ``clock``, for ``seconds``."""
    for _ in range(round(seconds / FRAME_SEC)):
        connection.frame(next(requests))
        clock.now += FRAME_SEC


def test_a_contact_of_the_arm_under_control_buzzes_its_controller_once(
    contact_service, socket_path, connect, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    clock = _FakeTime()
    monkeypatch.setattr(service_module, 'time', clock)
    closed = {**CONTACT_REQUEST, protocol.GRIP: [0.8]}
    free = _estimates({**closed, protocol.EE_WRENCH: FREE_WRENCH}, protocol.EE_WRENCH)
    pushed = _estimates({**closed, protocol.EE_WRENCH: PUSHED_WRENCH}, protocol.EE_WRENCH)
    connection = _readied_connection(contact_service, socket_path, connect)
    _contact_frames(connection, clock, pushed, 0.2)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 0}
    _take(contact_service, _buttons(a=1.0))
    _take(contact_service, _buttons())
    assert connection.frame(next(free))[ACTION][-1] == pytest.approx(0.8)
    clock.now += FRAME_SEC
    _contact_frames(connection, clock, free, 0.1)
    _contact_frames(connection, clock, pushed, 0.3)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 1}
    _contact_frames(connection, clock, pushed, 0.2)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 1}
    assert _contact_logs(caplog) == ['Control contact (force): the force changed by 15.0 N and held for 0.1 s']


@pytest.mark.parametrize(
    'contact_service',
    [{'contact_force': 10.0, 'contact_lag': 0.02}, {'contact_lag': 0.02}],
    ids=['force and lag', 'lag only, no wrench'],
    indirect=True,
)
def test_a_target_that_stays_below_the_arm_under_control_buzzes_its_controller_once(
    contact_service, socket_path, runtime, caplog
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    # A frame of an arm with no wrench has only the status of the contact fields
    free: dict | Iterator[dict] = CONTACT_OBS
    if contact_service.contact_force is not None:
        free = _estimates({**CONTACT_OBS, keys.EE_WRENCH: FREE_WRENCH}, keys.EE_WRENCH)
    with _Headset(contact_service) as headset:
        run = _readied_run(contact_service, headset, runtime, socket_path)
        headset.press(a=1.0)
        _drive_until(run, _is_move, obs=free)
        headset.pose = geom.Transform3D(HAND.translation + np.array([0.0, -0.03, 0.0]), HAND.rotation)
        pressed = _drive_until(
            run,
            lambda step: _is_move(step) and bool(_target(step).translation[2] < ROBOT_POSE.translation[2] - 0.02),
            obs=free,
        )
        np.testing.assert_allclose(_target(pressed).translation, ROBOT_POSE.translation - [0.0, 0.0, 0.03], atol=1e-6)
        _drive_until(run, lambda _: contact_service.buzzes()[webxr.RIGHT] == 1, obs=free)
        _drive(run, 0.5, free)
        assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 1}
        run.close()
    assert _contact_logs(caplog) == ['Control contact (lag): the target stayed 30 mm below the arm for 0.3 s']


def test_an_error_status_of_the_arm_gives_no_buzz_for_the_time_after_an_error(
    contact_service, socket_path, connect, monkeypatch
):
    clock = _FakeTime()
    monkeypatch.setattr(service_module, 'time', clock)
    free = _estimates({**CONTACT_REQUEST, protocol.EE_WRENCH: FREE_WRENCH}, protocol.EE_WRENCH)
    pushed = _estimates({**CONTACT_REQUEST, protocol.EE_WRENCH: PUSHED_WRENCH}, protocol.EE_WRENCH)
    error = itertools.repeat({**CONTACT_REQUEST, protocol.EE_WRENCH: FREE_WRENCH, protocol.STATUS: RobotStatus.ERROR})
    connection = _readied_connection(contact_service, socket_path, connect)
    _take(contact_service, _buttons(a=1.0))
    _take(contact_service, _buttons())
    _contact_frames(connection, clock, free, 0.1)
    _contact_frames(connection, clock, error, 0.05)
    _contact_frames(connection, clock, free, 0.1)
    _contact_frames(connection, clock, pushed, 0.3)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 0}
    _contact_frames(connection, clock, free, 0.7)
    _contact_frames(connection, clock, pushed, 0.3)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 1}


def test_a_wrench_that_is_not_finite_gives_no_buzz_and_one_error_log_and_a_later_contact_buzzes_once(
    contact_service, socket_path, connect, monkeypatch, caplog
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    clock = _FakeTime()
    monkeypatch.setattr(service_module, 'time', clock)
    free = _estimates({**CONTACT_REQUEST, protocol.EE_WRENCH: FREE_WRENCH}, protocol.EE_WRENCH)
    pushed = _estimates({**CONTACT_REQUEST, protocol.EE_WRENCH: PUSHED_WRENCH}, protocol.EE_WRENCH)
    bad_wrench = FREE_WRENCH + np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
    bad = _estimates({**CONTACT_REQUEST, protocol.EE_WRENCH: bad_wrench}, protocol.EE_WRENCH)
    connection = _readied_connection(contact_service, socket_path, connect)
    _take(contact_service, _buttons(a=1.0))
    _take(contact_service, _buttons())
    _contact_frames(connection, clock, free, 0.1)
    _contact_frames(connection, clock, bad, 0.2)
    _contact_frames(connection, clock, free, 0.5)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 0}
    _contact_frames(connection, clock, pushed, 0.3)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 1}
    _contact_frames(connection, clock, bad, 0.2)
    _contact_frames(connection, clock, pushed, 0.2)
    assert contact_service.buzzes() == {webxr.LEFT: 0, webxr.RIGHT: 1}
    errors = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert errors == ['Control contact: a frame with a force that is not finite gives no buzz (one log in each trial)']


def test_in_a_bimanual_session_a_contact_of_the_left_arm_buzzes_the_left_controller(
    contact_service, socket_path, runtime
):
    wrenches = {arm: f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_WRENCH_SUFFIX}' for arm in keys.BIMANUAL_ARMS}
    statuses = {STATUSES[arm]: RobotStatus.AVAILABLE for arm in keys.BIMANUAL_ARMS}
    free_obs = {**BIMANUAL_OBS, **statuses, **dict.fromkeys(wrenches.values(), FREE_WRENCH)}
    free = _estimates(free_obs, *wrenches.values())
    pushed = _estimates({**free_obs, wrenches[keys.LEFT_ARM]: PUSHED_WRENCH}, *wrenches.values())
    with _Headset(contact_service) as headset:
        run = _readied_run(contact_service, headset, runtime, socket_path, arms='BIMANUAL')
        headset.press_left(a=1.0)
        headset.press(a=1.0)
        right_on = Badge('Right on (A: off)', TeleopService.CONTROL_ON_COLOUR)
        _drive_until(run, lambda _: right_on in contact_service.view_text().lines, obs=free)
        _drive_until(run, lambda _: contact_service.buzzes()[webxr.LEFT] == 1, obs=pushed)
        assert contact_service.buzzes()[webxr.RIGHT] == 0
        run.close()


@pytest.mark.parametrize(
    ('rules', 'status', 'wrench'),
    [
        ({}, False, False),
        ({'contact_lag': 0.02}, True, False),
        ({'contact_force': 10.0}, True, True),
        ({'contact_force': 10.0, 'contact_lag': 0.02}, True, True),
    ],
    ids=['no rule', 'lag', 'force', 'force and lag'],
)
def test_a_session_asks_for_the_status_of_each_arm_with_a_rule_on_and_for_its_wrench_with_the_force_rule_on(
    socket_path, rules, status, wrench
):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC, **rules)
    settings = protocol.SessionParams(cameras=(keys.WRIST_IMAGE,), arms=protocol.Arms.BIMANUAL)
    stack = json.dumps(TeleopModel.client_stack(settings, service.contact_fields))
    wrenches = [f'{keys.arm_channel(keys.ROBOT_STATE, arm)}{keys.EE_WRENCH_SUFFIX}' for arm in keys.BIMANUAL_ARMS]
    assert all((STATUSES[arm] in stack) is status for arm in keys.BIMANUAL_ARMS)
    assert all((field in stack) is wrench for field in wrenches)


# A mono view for a bridge test that does not look at the view
_BLANK_VIEW = service_module.HeadsetView(np.zeros((2, 2, 3), np.uint8), None)


def test_the_headset_bridge_emits_the_buzz_counts_of_the_service_at_the_start_and_at_each_change(
    socket_path, monkeypatch
):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC, contact_force=10.0)
    counts = [{webxr.LEFT: 2, webxr.RIGHT: 5}]
    monkeypatch.setattr(service, 'buzzes', lambda: counts[0])
    monkeypatch.setattr(service, 'view', lambda camera=True, task=True: _BLANK_VIEW)
    bridge = command._Bridge(service)
    buzzes = RecordingEmitter[dict[str, int]]()
    bridge.buzz._bind(buzzes, clock=SystemClock())
    bridge.page_state._bind(RecordingEmitter[dict](), clock=SystemClock())
    bridge.view._bind(RecordingEmitter[np.ndarray](), clock=SystemClock())
    for receiver in (bridge.controller_positions, bridge.buttons, bridge.page_input):
        receiver._bind(ManualCommandReceiver())
    loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), SystemClock())
    next(loop)
    counts[0] = {webxr.LEFT: 2, webxr.RIGHT: 6}
    next(loop)
    next(loop)
    counts[0] = {webxr.LEFT: 3, webxr.RIGHT: 7}
    next(loop)
    assert [counts for _, counts in buzzes.emitted] == [
        {webxr.LEFT: 2, webxr.RIGHT: 5},
        {webxr.LEFT: 2, webxr.RIGHT: 6},
        {webxr.LEFT: 3, webxr.RIGHT: 7},
    ]


def test_a_contact_of_each_arm_between_two_messages_of_the_page_buzzes_both_controllers(socket_path, monkeypatch):
    """The bridge sees a contact of the left arm and then one of the right arm before the next message of the page. The
    signal from the bridge to the WebXR driver keeps only its last value, and the page still gets both hands."""
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC, contact_force=10.0)
    counts = [{webxr.LEFT: 0, webxr.RIGHT: 0}]
    monkeypatch.setattr(service, 'buzzes', lambda: counts[0])
    monkeypatch.setattr(service, 'view', lambda camera=True, task=True: _BLANK_VIEW)
    bridge = command._Bridge(service)
    port = free_port()
    served = WebXR(port, use_https=False, pairing_key=PAIRING_KEY)
    with pimm.World() as world:
        emitter, receiver = world.local_pipe()
        bridge.buzz._bind(emitter, clock=SystemClock())
        served.buzz._bind(receiver)
        bridge.page_state._bind(RecordingEmitter[dict](), clock=SystemClock())
        bridge.view._bind(RecordingEmitter[np.ndarray](), clock=SystemClock())
        for receiver_of_bridge in (bridge.controller_positions, bridge.buttons, bridge.page_input):
            receiver_of_bridge._bind(ManualCommandReceiver())
        served.controller_positions._bind(RecordingEmitter(), clock=SystemClock())
        served.buttons._bind(RecordingEmitter(), clock=SystemClock())
        loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), SystemClock())
        next(loop)
        stop = types.SimpleNamespace(value=False)
        server = served.run(cast(pimm.SignalReceiver, stop), cast(pimm.Clock, None))
        next(server)
        try:
            page = f'http://127.0.0.1:{port}'
            while True:
                try:
                    httpx.get(page + STATE_PATH).raise_for_status()
                    break
                except httpx.TransportError:
                    next(server)  # It raises when the server thread stops
                    time.sleep(0.05)
            pose = webxr.controller_message({webxr.RIGHT: geom.Transform3D()}, {webxr.RIGHT: _buttons()})
            paired = f'?{webxr.PAIRING_FIELD}={PAIRING_KEY}'
            with ws_client.connect(page.replace('http', 'ws') + webxr.CONTROLLER_PATH + paired) as ws:
                assert webxr.SIGNAL_FIELD in json.loads(ws.recv(timeout=5)), 'the first message gives the ICE servers'
                ws.send(json.dumps(pose))
                with pytest.raises(TimeoutError):
                    ws.recv(timeout=0.3)
                counts[0] = {webxr.LEFT: 1, webxr.RIGHT: 0}
                next(loop)
                counts[0] = {webxr.LEFT: 1, webxr.RIGHT: 1}
                next(loop)
                ws.send(json.dumps(pose))
                assert json.loads(ws.recv(timeout=5)) == {webxr.BUZZ_FIELD: [webxr.LEFT, webxr.RIGHT]}
        finally:
            stop.value = True
            list(server)


@pytest.mark.parametrize(
    'params, fps', [({}, 100), ({'video_bitrate': 1_000_000, 'video_fps': 15}, 15)], ids=['jpeg', 'h264']
)
def test_an_h264_session_asks_for_frames_at_most_at_the_video_frame_rate(params, fps):
    stack = TeleopModel.client_stack(protocol.SessionParams(cameras=(keys.WRIST_IMAGE,), **params))
    assert stack['seq'][1] == HoldLatestCommands(fps).to_spec()


@pytest.mark.parametrize(
    'params, encoder',
    [
        ({'jpeg_quality': 70}, {'name': EncodeImages.WIRE_NAME, 'args': {'quality': 70, 'encoder': 'opencv'}}),
        (
            {'video_bitrate': 1_000_000, 'video_fps': 15},
            {
                'name': EncodeVideo.WIRE_NAME,
                'args': {'paths': [[keys.WRIST_IMAGE], [keys.EXTERIOR_IMAGE]], 'bitrate': 1_000_000, 'fps': 15},
            },
        ),
    ],
    ids=['jpeg', 'h264'],
)
def test_the_client_stack_sends_the_camera_images_as_jpeg_or_with_a_video_bit_rate_as_h264(params, encoder):
    cameras = (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
    stack = TeleopModel.client_stack(protocol.SessionParams(cameras=cameras, **params))
    last = stack['seq'][-1]['seq'][-1]
    assert {'name': last['name'], 'args': last['args']} == encoder


def _components(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Each component of the spec ``node``, with the components in the arguments of a component."""
    for part in node.get('seq', node.get('par', [])):
        yield from _components(part)
    if 'name' in node:
        yield node
        for value in node.get('args', {}).values():
            if isinstance(value, dict):
                yield from _components(value)


@pytest.mark.parametrize('leader_joints', [None, {None: 7}], ids=['headset', 'leader-arms'])
@pytest.mark.parametrize('takeover', [False, True], ids=['teleop', 'takeover'])
def test_with_an_image_fps_the_client_stack_encodes_each_camera_image_on_a_thread_of_its_own_at_that_rate(
    takeover: bool, leader_joints: dict[str | None, int] | None
):
    cameras = (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
    settings = protocol.SessionParams(cameras=cameras, jpeg_quality=70, image_fps=20, takeover=takeover)
    stack = TeleopModel.client_stack(settings, leader_joints=leader_joints)
    assert stack['seq'][1] == HoldLatestCommands(TeleopModel.FRAME_FPS, synchronous=takeover).to_spec()
    backgrounds = [part for part in _components(stack) if part['name'] == EncodeInBackground.WIRE_NAME]
    assert [background['args']['fps'] for background in backgrounds] == [20, 20]
    encoders = [part['args'] for part in _components(stack) if part['name'] == EncodeImages.WIRE_NAME]
    in_background = [
        part['args']
        for background in backgrounds
        for part in _components(background)
        if part['name'] == EncodeImages.WIRE_NAME
    ]
    assert encoders == in_background == [{'quality': 70, 'encoder': 'opencv'}] * 2, 'only the threads encode the images'


def test_with_an_image_fps_the_delivery_count_of_a_camera_goes_with_its_image_to_the_phone():
    camera = keys.EXTERIOR_IMAGE
    count = keys.camera_delivery(camera)
    stack = TeleopModel.client_stack(protocol.SessionParams(cameras=(camera,), image_fps=100), touch=True)
    [background] = [part for part in _components(stack) if part['name'] == EncodeInBackground.WIRE_NAME]
    codec = from_spec(background)
    assert isinstance(codec, EncodeInBackground)
    encoded = [codec.encode({**OBS, count: 1})]
    deadline = time.monotonic() + 5
    while not encoded[-1]:
        assert time.monotonic() < deadline, 'no encode gave the camera image'
        time.sleep(0.001)
        encoded.append(codec.encode({**OBS, count: 2}))
    assert encoded[0] == {}
    assert encoded[-1].keys() == {camera, count} and encoded[-1][count] == 1


class TestControlsBetweenTrials:
    def test_a_control_released_after_the_trial_presses_again_in_the_next(self):
        controls = ControlMap(HOLD_SEC)
        controls.events(_controls(CONFIRM), 0)
        assert controls.events(_controls(CONFIRM), 500_000_000) == [Event.COMPLETE]
        controls.observe(_controls(), 600_000_000)
        assert controls.ready_answer(_controls(CONFIRM), 700_000_000) is ReadyAnswer.READY

    def test_a_confirm_held_from_the_last_trial_is_no_ready(self):
        controls = ControlMap(HOLD_SEC)
        controls.observe(_controls(CONFIRM), 0)
        assert controls.ready_answer(_controls(CONFIRM), 100_000_000) is None

    def test_a_cancel_held_from_the_last_trial_gives_no_give_up_in_the_next(self):
        controls = ControlMap(HOLD_SEC)
        assert controls.events(_controls(CANCEL), 0) == []
        controls.observe(_controls(CANCEL), 100_000_000)
        assert controls.ready_answer(_controls(CANCEL, CONFIRM), 500_000_000) is ReadyAnswer.READY
        assert controls.events(_controls(CANCEL), 900_000_000) == []

    def test_a_cancel_held_into_the_ready_wait_gives_no_give_up_in_the_trial(self):
        controls = ControlMap(HOLD_SEC)
        assert controls.events(_controls(CANCEL), 0) == []
        assert controls.ready_answer(_controls(CANCEL, CONFIRM), 500_000_000) is ReadyAnswer.READY
        assert controls.events(_controls(CANCEL), 900_000_000) == []


def _raw_connection(socket_path: Path):
    """A websocket on the service, before its session is ready."""
    return unix_connect(str(socket_path), f'ws://localhost{SESSION_PATH}')


def _raw_session(service: TeleopService, socket_path: Path):
    """A websocket on the service whose session the teleoperator readied, and the ID of its session."""
    websocket = _raw_connection(socket_path)
    _until_phase(service, Phase.READY_WAIT)
    _take(service, _buttons())
    _take(service, _buttons(b=1.0))
    _take(service, _buttons())
    while (message := deserialise(websocket.recv(5)))[STATUS] != ServerStatus.READY:
        pass
    return websocket, message[SESSION_ID]


def _drop(websocket) -> None:
    """End the connection as a client process that exits does: with no close of the session."""
    websocket.socket.shutdown(socket.SHUT_RDWR)
    websocket.socket.close()


def _frames(websocket, session_id: str, count: int) -> None:
    for _ in range(count):
        websocket.send(serialise({SESSION_ID: session_id, OBSERVATION: FRAME_REQUEST}))
        deserialise(websocket.recv(5))[RESULT]


def test_a_stop_of_the_service_ends_its_waits(socket_path):
    service = TeleopService(ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=0.1, hold_sec=HOLD_SEC)
    with service:
        websocket = _raw_connection(socket_path)
        _until_phase(service, Phase.READY_WAIT)
        stopped_at = time.monotonic()
    assert time.monotonic() - stopped_at < 5
    websocket.close()


def test_a_service_that_cannot_bind_raises_the_cause_at_once(tmp_path):
    started_at = time.monotonic()
    with pytest.raises(OSError, match='too long'):
        with TeleopService(ServedUnixSocket(tmp_path / ('x' * 120) / 'teleop.sock'), 1.0, 0.1, HOLD_SEC):
            pass
    assert time.monotonic() - started_at < 5


def test_a_model_server_that_fails_after_its_start_stops_the_process(socket_path, monkeypatch):
    def serve_then_fail(self, wires, on_ready):
        on_ready()
        raise RuntimeError('the event loop failed')

    interrupted = threading.Event()
    monkeypatch.setattr(service_module.ModelServer, 'serve', serve_then_fail)
    monkeypatch.setattr(service_module._thread, 'interrupt_main', interrupted.set)
    monkeypatch.setattr(service_module.ModelServer, 'shutdown', lambda self: None)
    with TeleopService(ServedUnixSocket(socket_path), 1.0, 0.1, HOLD_SEC):
        assert interrupted.wait(timeout=5)


@pytest.mark.parametrize(
    'name',
    [
        'ready_limit',
        'silence_limit',
        'heads_up_limit',
        'contact_window_sec',
        'contact_hold_sec',
        'contact_gap_sec',
        'contact_after_error_sec',
        'contact_frozen_sec',
    ],
)
@pytest.mark.parametrize('value', [0.0, -1.0, float('nan'), float('inf')])
def test_a_time_limit_that_is_not_finite_and_positive_is_refused(socket_path, name, value):
    limits = {'ready_limit': 1.0, 'silence_limit': 0.05, name: value}
    with pytest.raises(ValueError, match=f'{name} must be finite and positive'):
        TeleopService(ServedUnixSocket(socket_path), hold_sec=HOLD_SEC, **limits)


@pytest.mark.parametrize('value', [-0.1, float('nan'), float('inf')])
def test_a_grip_catch_that_is_not_finite_and_nonnegative_is_refused(socket_path, value):
    with pytest.raises(ValueError, match='grip_catch must be finite and nonnegative'):
        TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC, grip_catch=value)


def test_a_socket_directory_that_others_can_open_is_refused(tmp_path):
    shared = tmp_path / 'shared'
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    with pytest.raises(PermissionError, match='mode 700'):
        with TeleopService(ServedUnixSocket(shared / 'teleop.sock'), 1.0, 0.1, HOLD_SEC):
            pass


@contextmanager
def _cancel_in_ready_wait(service: TeleopService) -> Iterator[None]:
    """A block in which the window on the station screen cancels the trial when the service waits for Ready."""

    def cancel() -> None:
        _until_phase(service, Phase.READY_WAIT)
        service.cancel_ready_wait(service.state().button_view)

    with _in_thread(cancel):
        yield


def test_a_service_on_a_host_and_a_port_with_no_token_opens_a_session_with_no_token():
    with TeleopService(ServedHostPort('127.0.0.1', 0), 5.0, 0.1, HOLD_SEC) as service:
        served = service.served_address
        assert isinstance(served, ServedHostPort)
        address = HostPortAddress(served.host, served.port, SESSION_PATH, '')
        with _cancel_in_ready_wait(service), pytest.raises(RuntimeError, match='cancelled the trial'):
            InferenceClient(registry.client_wire('websocket'), address, connect_deadline=5.0).new_session()


def test_a_service_on_a_host_and_a_port_opens_a_session_only_with_its_token():
    with TeleopService(ServedHostPort('127.0.0.1', 0), 5.0, 0.1, HOLD_SEC, auth_token='secret') as service:
        served = service.served_address
        assert isinstance(served, ServedHostPort)
        address = HostPortAddress(served.host, served.port, SESSION_PATH, '')
        client_wire = registry.client_wire('websocket')
        with pytest.raises(wire.ConnectRefused, match='HTTP 403'):
            client_wire.dial(address, None, DEFAULT_OPEN_TIMEOUT)
        token = {AUTH_HEADER: bearer('secret')}
        with _cancel_in_ready_wait(service), pytest.raises(RuntimeError, match='cancelled the trial'):
            InferenceClient(client_wire, address, headers=token, connect_deadline=5.0).new_session()


def test_the_default_socket_with_no_runtime_directory_is_in_a_directory_of_the_user(monkeypatch):
    monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
    assert protocol.default_socket_path().parent.name == f'positronic-{os.getuid()}'


def _readied_connection(service: TeleopService, socket_path: Path, connect, query: str = ''):
    """A test session with ``query`` that the teleoperator readied from the headset."""
    connection = connect(socket_path, query)
    _until_phase(service, Phase.READY_WAIT)
    _take(service, _buttons())
    _take(service, _buttons(b=1.0))
    _take(service, _buttons())
    connection.wait_open()
    return connection


def test_each_takeover_waits_for_ready_and_only_takeovers_get_the_installed_license(socket_path, connect):
    with TeleopService(ServedUnixSocket(socket_path), 60, 60, HOLD_SEC, intervention_license='terms') as service:
        ordinary = _readied_connection(service, socket_path, connect)
        assert policy_keys.LICENSE not in ordinary.session.metadata
        assert LIVE_FRAME_TIMEOUT_S not in ordinary.session.metadata
        ordinary.frame(FRAME_REQUEST)
        ordinary.close()
        for _ in range(2):
            connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
            assert connection.session.metadata[policy_keys.LICENSE] == 'terms'
            assert connection.session.metadata[LIVE_FRAME_TIMEOUT_S] == service.silence_limit
            assert connection.frame(FRAME_REQUEST) == {}
            connection.close()
            _until_cleared(service)


@pytest.mark.parametrize('loss', ['pose', 'silence'])
def test_takeover_waits_for_ready_with_a_tracked_right_controller(service, socket_path, connect, loss):
    connection = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    assert 'Press B: Ready. The model starts.' in service.view_text().lines
    _take(service, _buttons())
    if loss == 'silence':
        _go_silent(service)
        _take(service, _buttons(b=1))
        service.silence_limit = 60
    else:
        service.take_sample({webxr.RIGHT: None}, {webxr.RIGHT: _buttons(b=1)})
    _take(service, _buttons(presses={Button.B: 1}))
    with pytest.raises(TimeoutError):
        connection.opening.result(timeout=0.05)
    _take(service, _buttons(b=1, presses={Button.B: 2}))
    connection.wait_open()
    assert connection.frame(FRAME_REQUEST) == {}


def test_bimanual_takeover_needs_both_controllers_before_and_after_ready(service, socket_path, connect):
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    _until_phase(service, Phase.READY_WAIT)
    assert 'Press A: take both arms, pause, resume' in service.view_text().lines
    _take(service, _buttons())
    _take(service, _buttons(b=1))
    poses = {webxr.RIGHT: HAND, webxr.LEFT: LEFT_HAND}
    buttons = {webxr.RIGHT: _buttons(presses={Button.B: 1}), webxr.LEFT: _buttons()}
    service.take_sample(poses, buttons)
    with pytest.raises(TimeoutError):
        connection.opening.result(timeout=0.05)
    service.take_sample(
        poses, {**buttons, webxr.RIGHT: _with_current_view(service, _buttons(b=1, presses={Button.B: 2}))}
    )
    connection.wait_open()
    # A fresh sample must not hide a brief tracking failure while the model drives.
    service.take_sample(poses, {webxr.RIGHT: _buttons()})
    service.take_sample(poses, buttons)
    with pytest.raises(RuntimeError, match='Lost tracking of the left controller'):
        connection.frame(FRAME_REQUEST)


@pytest.mark.parametrize('intervening', [False, True])
@pytest.mark.parametrize('loss', ['pose', 'buttons', 'left_only', 'silence', 'gap', 'invalid', 'bad_pose'])
def test_takeover_latches_a_loss_even_between_frames_and_never_hands_back(
    service, socket_path, connect, intervening, loss
):
    query = session_query(takeover=True, hand_cutoff_hz=5.0)
    connection = _readied_connection(service, socket_path, connect, query)
    assert policy_keys.LICENSE not in connection.session.metadata
    if intervening:
        _press_a(service, connection)
    assert service.state().control == intervening
    match loss:
        case 'pose':
            service.take_sample({webxr.RIGHT: None}, {webxr.RIGHT: _buttons(a=1)})
        case 'buttons':
            service.take_sample({webxr.RIGHT: HAND}, {})
        case 'left_only':
            service.take_sample({webxr.LEFT: LEFT_HAND}, {webxr.LEFT: _buttons()})
        case 'silence' | 'gap':
            _go_silent(service)
        case 'invalid':
            _take(service, _buttons(trigger=float('nan')))
        case 'bad_pose':
            invalid = geom.Transform3D(np.array([0.0, 0.0, np.nan]), HAND.rotation)
            service.take_sample({webxr.RIGHT: invalid}, {webxr.RIGHT: _buttons()})
    if loss != 'silence':
        _take(service, _buttons(a=1))
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        connection.frame(FRAME_REQUEST)
    assert service.phase is Phase.ENDED and not service.state().control
    _take(service, _buttons())
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        connection.frame(FRAME_REQUEST)


def _both(right: ControllerButtons, left: ControllerButtons) -> dict[str, ControllerButtons]:
    return {webxr.RIGHT: right, webxr.LEFT: left}


@pytest.mark.parametrize(('arms', 'lost'), [('ONE', webxr.RIGHT), ('BIMANUAL', webxr.LEFT), ('BIMANUAL', webxr.RIGHT)])
def test_takeover_fails_on_a_loss_that_the_headset_counted_for_a_required_controller_and_does_not_resume(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], arms: str, lost: str
):
    connection = connect(socket_path, session_query(takeover=True, arms=arms))
    _until_phase(service, Phase.READY_WAIT)
    poses = {webxr.RIGHT: HAND, webxr.LEFT: LEFT_HAND}
    # The counts before the trial are the base, and do not read as a loss
    service.take_sample(poses, _both(_buttons(losses=3), _buttons(losses=5)))
    service.take_sample(poses, _both(_with_current_view(service, _buttons(b=1, losses=3)), _buttons(losses=5)))
    connection.wait_open()
    counted = {webxr.RIGHT: 3, webxr.LEFT: 5, lost: {webxr.RIGHT: 3, webxr.LEFT: 5}[lost] + 1}
    after_loss = _both(_buttons(losses=counted[webxr.RIGHT]), _buttons(losses=counted[webxr.LEFT]))
    service.take_sample(poses, after_loss)
    with pytest.raises(RuntimeError, match=f'Lost tracking of the {lost} controller'):
        connection.frame(FRAME_REQUEST)
    # Samples that track both controllers, and a press of B, do not start the trial again
    service.take_sample(poses, after_loss)
    service.take_sample(
        poses, {**after_loss, webxr.RIGHT: _buttons(b=1, presses={Button.B: 2}, losses=counted[webxr.RIGHT])}
    )
    assert service.phase is Phase.ENDED and not service.state().control
    with pytest.raises(RuntimeError, match=f'Lost tracking of the {lost} controller'):
        connection.frame(FRAME_REQUEST)


@pytest.mark.parametrize('intervening', [False, True])
def test_a_loss_count_of_a_controller_that_drives_no_arm_does_not_stop_a_takeover(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], intervening: bool
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    if intervening:
        _press_a(service, connection)
    poses = {webxr.RIGHT: HAND, webxr.LEFT: LEFT_HAND}
    service.take_sample(poses, _both(_buttons(), _buttons()))
    service.take_sample(poses, _both(_buttons(), _buttons(losses=1)))
    element = connection.frame(FRAME_REQUEST)
    assert (ACTION in element) == intervening and service.state().control == intervening


def test_a_loss_count_does_not_turn_off_the_control_of_an_ordinary_trial(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect)
    _press_a(service, connection)
    _take(service, _buttons(losses=1))
    assert ACTION in connection.frame(FRAME_REQUEST) and service.state().control


def test_a_takeover_names_the_installed_controls_and_omits_an_absent_cancel(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    with TeleopService(
        ServedUnixSocket(socket_path), 60, 60, 1, control_names={CLUTCH: 'take', CONFIRM: 'done'}
    ) as service:
        connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
        connection.frame(FRAME_REQUEST)
        text = ' '.join(str(line) for line in service.view_text().lines).lower()
        connection.close()
        assert 'done' in text and 'complete' in text
        assert 'stick' not in text and 'give up' not in text


def test_takeover_hands_back_to_the_model_while_the_loss_counts_hold(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    for buttons in (_buttons(losses=2), _buttons(b=1, losses=2), _buttons(losses=2)):
        _take(service, buttons)
    connection.wait_open()
    _take(service, _buttons(a=1, losses=2))
    _take(service, _buttons(losses=2))
    assert ACTION in connection.frame(FRAME_REQUEST)
    _take(service, _buttons(b=1, losses=2))
    _take(service, _buttons(presses={Button.B: 1}, losses=2))
    assert connection.frame(FRAME_REQUEST) == {}
    assert service.phase is Phase.RUNNING and not service.state().control


def test_a_ready_press_in_the_sample_of_a_new_loss_does_not_start_a_takeover_and_a_fresh_press_does(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    _take(service, _buttons())
    # The page counted B, and a loss of the right controller in a sample that did not reach the service
    _take(service, _buttons(presses={Button.B: 1}, losses=1))
    with pytest.raises(TimeoutError):
        connection.opening.result(timeout=0.05)
    _take(service, _buttons(b=1, presses={Button.B: 2}, losses=1))
    connection.wait_open()
    # The loss before Ready does not fail the trial
    assert connection.frame(FRAME_REQUEST) == {}


def test_a_new_takeover_after_a_counted_loss_waits_for_a_fresh_ready(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.B: 1}, losses=1))
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        connection.frame(FRAME_REQUEST)
    connection.close()
    _until_cleared(service)
    again = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    # The B press of the last trial is not a Ready
    _take(service, _buttons(presses={Button.B: 1}, losses=1))
    with pytest.raises(TimeoutError):
        again.opening.result(timeout=0.05)
    # A new page counts from 0, and that does not read as a loss
    _take(service, _buttons())
    _take(service, _buttons(b=1))
    again.wait_open()
    assert again.frame(FRAME_REQUEST) == {}
    _take(service, _buttons(losses=1))
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        again.frame(FRAME_REQUEST)


@pytest.mark.parametrize('loss', ['counted', 'silence'])
def test_the_log_tells_a_loss_that_the_headset_counted_from_a_silence(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    caplog: pytest.LogCaptureFixture,
    loss: str,
):
    caplog.set_level(logging.INFO, logger=service_module.__name__)
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    if loss == 'counted':
        _take(service, _buttons(losses=1))
    else:
        _go_silent(service)
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        connection.frame(FRAME_REQUEST)
    counted = (
        'The headset counted a loss of tracking of the right controller in a sample that did not reach the service'
    )
    assert (counted in caplog.text) == (loss == 'counted')


def test_pausing_holds_the_measured_pose_and_grip_until_the_hand_reanchors(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    initial = connection.frame(CLOSED_REQUEST)[ACTION]
    # The hand moved further than the arm could travel. A pause must stop there.
    service.take_sample({RIGHT: _raised(HAND)}, {RIGHT: _with_current_view(service, _buttons(presses={Button.A: 1}))})
    ahead = connection.frame(CLOSED_REQUEST)[ACTION]
    assert not np.allclose(ahead[:3], initial[:3])
    service.take_sample({RIGHT: _raised(HAND)}, {RIGHT: _with_current_view(service, _buttons(presses={Button.A: 2}))})
    paused = connection.frame(CLOSED_REQUEST)
    assert paused[HOLD] is True
    np.testing.assert_allclose(paused[ACTION], initial)
    assert service.state().paused and not service.state().control
    _take(service, _buttons(trigger=1, presses={Button.A: 2}))
    # The arm settles below its target while the operator repositions the hand.
    settled = _vector(geom.Transform3D(ROBOT_POSE.translation - [0, 0, 0.005], ROBOT_POSE.rotation))
    latest = {**FRAME_REQUEST, protocol.EE_POSE: settled}
    still = connection.frame(latest)
    assert still[HOLD] is True
    np.testing.assert_allclose(still[ACTION], initial)
    _take(service, _buttons(presses={Button.A: 3}))
    resumed = connection.frame(latest)
    assert HOLD not in resumed and service.state().control and not service.state().paused
    np.testing.assert_allclose(resumed[ACTION][:-1], settled)
    assert resumed[ACTION][-1] == OBS[keys.GRIP]
    # Only a new hand motion relative to the resume point should move the target.
    service.take_sample({RIGHT: _raised(HAND)}, {RIGHT: _with_current_view(service, _buttons(presses={Button.A: 3}))})
    moved = connection.frame(latest)[ACTION]
    np.testing.assert_allclose(moved[:3] - np.asarray(settled[:3]), ahead[:3] - initial[:3], atol=1e-6)


def test_tracking_loss_during_a_pause_ends_the_takeover(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    _take(service, _buttons(presses={Button.A: 2}))
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    service.take_sample({}, {})
    _take(service, _buttons(presses={Button.A: 3}))
    with pytest.raises(RuntimeError, match='Lost tracking'):
        connection.frame(FRAME_REQUEST)
    assert service.phase is Phase.ENDED and not service.state().control


@pytest.mark.parametrize('take_first', [False, True])
def test_only_a_tap_started_after_a_take_between_frames_can_hand_back(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], take_first: bool
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    if take_first:
        _take(service, _buttons(presses={Button.A: 1}))
    _take(service, _buttons(b=1, presses={Button.A: int(take_first), Button.B: 1}))
    _take(service, _buttons(presses={Button.A: 1, Button.B: 1}))
    element = connection.frame(FRAME_REQUEST)
    assert (ACTION in element) is not take_first
    assert service.state().control is not take_first
    assert not service.state().paused


@pytest.mark.parametrize('clutch_first', [False, True])
def test_a_handback_tap_wins_over_a_clutch_until_the_model_consumes_it(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clutch_first: bool
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    count = 2 if clutch_first else 1
    if clutch_first:
        _take(service, _buttons(presses={Button.A: count}))
    presses = {Button.A: count, Button.B: 1}
    _take(service, _buttons(b=1, presses=presses))
    _take(service, _buttons(presses=presses))
    pending = service.state()
    assert pending.handing_back and pending.confirm_tap is None
    assert Badge('Returning control to the model.', TeleopService.WAIT_COLOUR) in service.view_text().lines
    if not clutch_first:
        _take(service, _buttons(presses={Button.A: 2, Button.B: 1}))
    assert connection.frame(FRAME_REQUEST) == {}
    assert not service.state().control and not service.state().handing_back
    assert service.state().button_view != pending.button_view
    _take(service, _buttons(presses={Button.A: 3, Button.B: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)


def test_a_pause_keeps_the_arm_through_an_approval_and_a_complete_hold(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    _take(service, _buttons(presses={Button.A: 2}))
    approve = {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    assert connection.frame(approve)[HOLD] is True
    assert service.state().confirm_tap is Event.YES and service.state().paused
    assert not any('return control' in str(line) for line in service.view_text().lines)
    presses = {Button.A: 2, Button.B: 1}
    _take(service, _buttons(b=1, presses=presses))
    answered = connection.frame(approve)
    assert AnswerPress.model_validate(answered[ANSWER]).answer is HelpAnswer.YES
    assert answered[HOLD] is True
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    _take(service, _buttons(presses=presses))
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    assert service.state().confirm_tap is Event.HAND_BACK
    assert 'Tap B to return control to the model.' in service.view_text().lines
    complete = _buttons(b=1, presses={Button.A: 2, Button.B: 2})
    _take(service, complete)
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    time.sleep(HOLD_SEC + 0.05)
    _take(service, complete)
    assert connection.frame(FRAME_REQUEST) == {END: PolicyEnd.COMPLETE.value}


def test_the_headset_video_keeps_its_own_prompt_when_the_phone_poll_already_sees_the_next_request(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], monkeypatch: pytest.MonkeyPatch
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    view = service.view()
    approve = {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    connection.frame(approve)
    monkeypatch.setattr(service, 'view', lambda camera, task: view)
    bridge = command._Bridge(service)
    sent, views = RecordingEmitter[dict](), RecordingEmitter[np.ndarray]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(views, clock=SystemClock())
    for receiver in (bridge.controller_positions, bridge.buttons, bridge.page_input):
        receiver._bind(ManualCommandReceiver())
    next(bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), SystemClock()))
    [(stamp, _)] = views.emitted
    [(_, state)] = sent.emitted
    assert stamp.get(command.VIEW_IMAGE) == service.shown_image_count()
    assert stamp.get(command.VIEW_BUTTONS) == view.button_view
    assert state['button_view'] != view.button_view
    assert state['approval_number'] == 1 and state['confirm_tap'] == 'yes'
    assert APPROVE.reason not in json.dumps(state)


def test_an_old_clutch_press_cannot_engage_an_ordinary_replacement_trial(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect)
    old = service.state().button_view - 1
    sample = _buttons(presses={Button.A: 1})
    _take(service, replace(sample, press_views=(old,) * len(sample.values)))
    assert ACTION not in connection.frame(FRAME_REQUEST)


def test_an_old_no_cannot_cancel_the_next_ready(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    ready = service.state().button_view
    _take(service, _buttons())
    for held in (1, 0):
        no = _buttons(stick=held, presses={Button.STICK: 1})
        _take(service, replace(no, press_views=(ready - 1,) * len(no.values)))
    yes = _buttons(b=1, presses={Button.STICK: 1, Button.B: 1})
    _take(service, replace(yes, press_views=(ready,) * len(yes.values)))
    connection.wait_open()
    assert service.phase is Phase.RUNNING


@pytest.mark.parametrize('together', [False, True])
def test_two_presses_on_pause_cannot_resume_tracking(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], together: bool
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))

    def clutch(view: int, count: int) -> None:
        sample = _buttons(presses={Button.A: count})
        _take(service, replace(sample, press_views=(view,) * len(sample.values)))

    take = service.state().button_view
    clutch(take, 1)
    assert ACTION in connection.frame(FRAME_REQUEST)
    pause = service.state().button_view
    if not together:
        clutch(pause, 2)
    clutch(pause, 3)
    pending = service.state().button_view
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    for count, old in enumerate((pause, pending), start=4):
        clutch(old, count)
        assert connection.frame(FRAME_REQUEST)[HOLD] is True
    clutch(service.state().button_view, 6)
    assert HOLD not in connection.frame(FRAME_REQUEST)
    assert service.state().control


@pytest.mark.parametrize('repress', [True, False])
def test_a_complete_hold_survives_a_pause_and_resume_but_a_new_press_needs_the_prompt(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], repress: bool
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    before = service.state().button_view

    def hold(a: int, b: int) -> None:
        sample = _buttons(b=1, presses={Button.A: a, Button.B: b})
        views = [service.state().button_view] * len(sample.values)
        views[Button.B] = before
        _take(service, replace(sample, press_views=tuple(views)))

    hold(1, 1)
    hold(2, 1)
    assert connection.frame(FRAME_REQUEST)[HOLD]
    count = 2 if repress else 1
    hold(3, count)
    assert ACTION in connection.frame(FRAME_REQUEST)
    time.sleep(HOLD_SEC + 0.05)
    hold(3, count)
    assert (connection.frame(FRAME_REQUEST).get(END) == PolicyEnd.COMPLETE.value) is not repress


@pytest.mark.parametrize('request_kind', [TAKEOVER, APPROVE])
def test_only_an_approval_interrupts_a_complete_hold(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], request_kind: Help
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    sample = _buttons(b=1, presses={Button.B: 1})
    complete = replace(sample, press_views=(service.state().button_view,) * len(sample.values))
    _take(service, complete)
    request = WaitingHelp(request=request_kind, n=1)
    assert not connection.frame({**FRAME_REQUEST, CONTROL_WAITING_HELP: request.model_dump_json()})
    assert not connection.frame(FRAME_REQUEST)
    time.sleep(HOLD_SEC + 0.05)
    _take(service, complete)
    assert connection.frame(FRAME_REQUEST) == ({} if request_kind is APPROVE else {END: PolicyEnd.COMPLETE.value})


def test_only_a_fresh_ready_press_on_the_current_prompt_can_start_the_model(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = connect(socket_path, session_query(takeover=True))
    _until_phase(service, Phase.READY_WAIT)
    ready = service.view().button_view
    _take(service, _buttons())
    service.take_sample({RIGHT: HAND}, {RIGHT: _buttons(b=1, presses={Button.B: 1})})
    assert service.phase is Phase.READY_WAIT
    for count, view in enumerate((None, ready - 1, ready), start=2):
        for b in (1, 0):
            press = _buttons(b=b, presses={Button.B: count})
            _take(service, replace(press, press_views=(view,) * len(press.values)))
        if view != ready:
            assert service.phase is Phase.READY_WAIT
    connection.wait_open()
    assert service.phase is Phase.RUNNING


@pytest.mark.parametrize('button', [Button.B, Button.STICK])
def test_only_a_press_on_the_current_request_can_answer_it(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], button: Button
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    hand_back = service.view().button_view
    approve, again = (
        {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=n).model_dump_json()} for n in (1, 2)
    )
    assert ANSWER not in connection.frame(approve)
    first = service.view().button_view
    assert first != hand_back
    assert service.state().approval_number == 1

    def tap(view: int | None, count: int) -> None:
        counts = {Button.A: 1, button: count}
        pressed = _buttons(b=float(button == Button.B), stick=float(button == Button.STICK), presses=counts)
        for sample in (pressed, _buttons(presses=counts)):
            _take(service, replace(sample, press_views=(view,) * len(sample.values)))

    tap(hand_back, 1)
    assert ANSWER not in connection.frame(approve)
    assert ANSWER not in connection.frame(again)
    second = service.view().button_view
    assert second != first
    tap(first, 2)
    assert ANSWER not in connection.frame(again)
    tap(None, 3)
    assert ANSWER not in connection.frame(again)
    tap(second, 4)
    answer = AnswerPress.model_validate(connection.frame(again)[ANSWER])
    assert answer.n == 2 and answer.answer is (HelpAnswer.YES if button is Button.B else HelpAnswer.NO)


def test_a_second_quest_yes_on_the_old_overlay_cannot_hand_back_from_pause(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    _take(service, _buttons(presses={Button.A: 2}))
    approve = {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    assert connection.frame(approve)[HOLD] is True
    yes = service.view().button_view

    def tap(view: int | None, count: int) -> None:
        for level in (1, 0):
            sample = _buttons(b=level, presses={Button.A: 2, Button.B: count})
            _take(service, replace(sample, press_views=(view,) * len(sample.values)))

    tap(yes, 1)
    assert AnswerPress.model_validate(connection.frame(approve)[ANSWER]).answer is HelpAnswer.YES
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    tap(yes, 2)
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    tap(None, 3)
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    tap(service.view().button_view, 4)
    assert ACTION not in connection.frame(FRAME_REQUEST)
    assert not service.state().paused


def test_each_takeover_uses_the_grip_in_its_frame(service, socket_path, connect):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    assert connection.frame(FRAME_REQUEST) == {}
    _take(service, _buttons(presses={Button.A: 1}))
    assert connection.frame({**FRAME_REQUEST, protocol.GRIP: [0.6]})[ACTION][-1] == pytest.approx(0.6)
    _take(service, _buttons(b=1, presses={Button.A: 1, Button.B: 1}))
    _take(service, _buttons(presses={Button.A: 1, Button.B: 1}))
    assert connection.frame(FRAME_REQUEST) == {}
    _take(service, _buttons(presses={Button.A: 2, Button.B: 1}))
    assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == pytest.approx(0.8)


@pytest.mark.parametrize(
    ('buttons', 'end'), [(_buttons(stick=1), PolicyEnd.GIVE_UP), (_buttons(b=1), PolicyEnd.COMPLETE)]
)
def test_takeover_keeps_the_operators_deliberate_trial_end(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    buttons: ControllerButtons,
    end: PolicyEnd,
    clock: _SkippingTime,
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, buttons)
    clock.skip(HOLD_SEC)
    _take(service, buttons)
    assert connection.frame(FRAME_REQUEST) == {END: end.value}


def test_a_hold_of_b_completes_in_one_frame(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clock: _SkippingTime
):
    connection = _readied_connection(service, socket_path, connect)
    _take(service, _buttons(b=1.0))
    clock.skip(HOLD_SEC)
    _take(service, _buttons(b=1.0))
    ended = connection.frame(FRAME_REQUEST)
    assert ended[END] == PolicyEnd.COMPLETE.value
    assert ACTION not in ended
    assert service.phase is Phase.ENDED


def test_b_and_the_stick_answer_only_an_approve_request_and_each_later_element_has_the_press(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clock: _SkippingTime
):
    connection = _readied_connection(service, socket_path, connect)
    approve, takeover, again = (
        {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=request, n=n).model_dump_json()}
        for request, n in ((APPROVE, 1), (TAKEOVER, 1), (APPROVE, 2))
    )
    # A press for a request answers nothing when the next frame request holds another request, also the same `Help`
    # with a new number.
    for asked, then in ((FRAME_REQUEST, FRAME_REQUEST), (takeover, takeover), (approve, takeover), (approve, again)):
        connection.frame(asked)
        for down in (_buttons(b=1.0), _buttons(stick=1.0)):
            _take(service, down)
            _take(service, _buttons())
        assert connection.frame(then) == {}
    assert connection.frame(approve) == {}
    badge = Badge('Help request 1', TeleopService.HELP_COLOUR)
    assert service.view_text(task=False).lines[:3] == (badge, APPROVE.reason, 'Press B: Yes. Press the right stick: No')
    _take(service, _buttons(stick=1.0))
    clock.skip(HOLD_SEC)
    _take(service, _buttons(stick=1.0))
    answered = connection.frame(approve)
    press = AnswerPress.model_validate(answered[ANSWER])
    assert (press.answer, press.n) == (HelpAnswer.NO, 1)
    assert service.phase is Phase.RUNNING, 'the press that answers does not give up'
    assert connection.frame(FRAME_REQUEST) == answered
    assert badge not in service.view_text().lines


def test_each_frame_request_after_the_end_gets_the_same_end(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clock: _SkippingTime
):
    connection = _readied_connection(service, socket_path, connect)
    _take(service, _buttons(stick=1.0))
    clock.skip(HOLD_SEC)
    _take(service, _buttons(stick=1.0))
    ended = connection.frame(FRAME_REQUEST)
    again = connection.frame(FRAME_REQUEST)
    assert ended[END] == again[END] == PolicyEnd.GIVE_UP.value
    assert ACTION not in again and ACTION not in ended


def test_the_first_frame_has_no_target_until_the_clutch_engages(service, socket_path, connect):
    connection = _readied_connection(service, socket_path, connect)
    first = connection.frame(FRAME_REQUEST)
    assert first == {}


def test_a_frame_answers_at_once_with_the_newest_sample(service, socket_path, connect):
    connection = _readied_connection(service, socket_path, connect)
    _take(service, _buttons(a=1.0))
    _take(service, _buttons())
    # No sample comes after this request, so a frame that waits for a newer sample gets no answer.
    connection.frame(FRAME_REQUEST)
    assert service.state().control


def test_a_press_of_a_that_went_down_and_up_between_two_samples_turns_control_on(service, socket_path, connect):
    connection = _readied_connection(service, socket_path, connect)
    # No sample shows A down: only the press count of A steps
    _take(service, _buttons(presses={Button.A: 1}))
    connection.frame(FRAME_REQUEST)
    assert service.state().control


def test_a_press_of_a_while_the_controller_is_not_tracked_turns_control_on_when_it_is_tracked_again(
    service, socket_path, connect
):
    connection = _readied_connection(service, socket_path, connect)
    service.take_sample({webxr.RIGHT: None}, {webxr.RIGHT: None})
    _take(service, _buttons(presses={Button.A: 1}))
    connection.frame(FRAME_REQUEST)
    assert service.state().control


def test_two_presses_of_a_between_two_samples_take_control_again_from_the_new_place_of_the_hand(
    service, socket_path, connect
):
    connection = _readied_connection(service, socket_path, connect)
    _take(service, _buttons(presses={Button.A: 1}))
    connection.frame(FRAME_REQUEST)
    assert service.state().control
    # A goes off and on again while the hand moves 5 cm
    moved = geom.Transform3D(HAND.translation + np.array([0.0, 0.0, 0.05]), HAND.rotation)
    service.take_sample(
        {webxr.RIGHT: moved}, {webxr.RIGHT: _with_current_view(service, _buttons(presses={Button.A: 3}))}
    )
    reply = connection.frame(FRAME_REQUEST)
    assert service.state().control
    np.testing.assert_allclose(reply[ACTION][:3], OBS[keys.EE_POSE][:3], atol=1e-6)


def test_the_grip_holds_when_control_comes_on_and_follows_the_trigger_once_the_trigger_comes_to_it(
    service, socket_path, connect
):
    connection = _readied_connection(service, socket_path, connect)
    connection.frame(CLOSED_REQUEST)
    _take(service, _buttons(a=1.0))
    assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == 0.8, 'a released trigger does not open a closed grip'
    _take(service, _buttons(trigger=0.5))
    assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == 0.8
    _take(service, _buttons(trigger=0.9))
    assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == pytest.approx(0.9)
    _take(service, _buttons(trigger=0.3))
    assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == pytest.approx(0.3)


@pytest.mark.parametrize(('grip_catch', 'follows'), [(0.05, False), (0.35, True)])
def test_the_grip_follows_the_trigger_once_the_trigger_is_within_the_grip_catch_of_the_service(
    socket_path, connect, grip_catch, follows
):
    with TeleopService(
        ServedUnixSocket(socket_path), ready_limit=60.0, silence_limit=60.0, hold_sec=HOLD_SEC, grip_catch=grip_catch
    ) as service:
        connection = _readied_connection(service, socket_path, connect)
        connection.frame(CLOSED_REQUEST)
        _take(service, _buttons(a=1.0))
        assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == 0.8
        _take(service, _buttons(trigger=0.5))
        assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == pytest.approx(0.5 if follows else 0.8)
        connection.close()


def test_control_that_goes_off_and_on_in_one_frame_holds_the_grip_until_the_trigger_comes_to_it_again(
    service, socket_path, connect
):
    connection = _readied_connection(service, socket_path, connect)
    connection.frame(CLOSED_REQUEST)
    _take(service, _buttons(a=1.0))
    connection.frame(CLOSED_REQUEST)
    _take(service, _buttons(trigger=0.9))
    assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == pytest.approx(0.9)
    # A goes off and on again between two frames, with the trigger released. The trigger keeps its press count.
    _take(service, _buttons(presses={Button.TRIGGER: 1, Button.A: 2}))
    assert service.state().control
    assert connection.frame(CLOSED_REQUEST)[ACTION][-1] == pytest.approx(0.9)


def test_a_frame_with_no_sample_within_the_silence_limit_has_no_pose_and_turns_control_off(
    service, socket_path, connect
):
    connection = _readied_connection(service, socket_path, connect)
    _press_a(service, connection)
    assert service.state().control
    _go_silent(service)
    assert connection.frame(FRAME_REQUEST) == {}
    assert not service.state().control


@pytest.mark.parametrize('params', [{}, {'image_fps': 30}], ids=['jpeg', 'jpeg-in-the-background'])
def test_the_service_gets_each_camera_image_at_the_view_size_made_by_opencv_bilinear(
    service: TeleopService, socket_path: Path, runtime: Executor, params: dict[str, Any]
):
    image = np.random.default_rng(0).integers(0, 256, (600, 960, 3), dtype=np.uint8)
    width, height = VIEW_SIZE
    resized = transform_frame(image, width, height, mode=ResizeMode.PAD, resample=Resample.LINEAR)
    sent = deserialise(serialise(encode_jpeg(resized, protocol.SessionParams().jpeg_quality, opencv_jpeg)))
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, cameras=[keys.EXTERIOR_IMAGE], **params)
        obs = {**OBS, keys.EXTERIOR_IMAGE: image}
        _drive_until(run, lambda _: service.state().cameras == (keys.EXTERIOR_IMAGE,), obs=obs)
        np.testing.assert_array_equal(service.camera_image(keys.EXTERIOR_IMAGE), sent, strict=True)
        run.close()


def test_the_view_leaves_the_camera_image_of_the_display_unchanged(service, socket_path, runtime):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, cameras=[keys.EXTERIOR_IMAGE])
        _drive_until(run, lambda _: service.state().cameras == (keys.EXTERIOR_IMAGE,))
        stored = service.camera_image(keys.EXTERIOR_IMAGE)
        before = stored.copy()
        service.view()
        np.testing.assert_array_equal(stored, before)
        run.close()


def test_a_frame_request_with_no_camera_images_keeps_the_last_images_of_the_trial(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect, session_query(cameras=[keys.EXTERIOR_IMAGE]))
    connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: encode_jpeg(np.full((24, 32, 3), 50, np.uint8))})
    connection.frame(FRAME_REQUEST)
    np.testing.assert_allclose(service.camera_image(keys.EXTERIOR_IMAGE), 50, atol=2)
    [feed] = service.camera_feeds().values()
    assert feed.rate_hz == 1 / TeleopService.FEED_SEC
    connection.close()


def test_with_an_image_fps_the_target_follows_the_hand_while_the_camera_images_encode(
    service: TeleopService, socket_path: Path, runtime: Executor, monkeypatch: pytest.MonkeyPatch
):
    gate = threading.Event()
    transform_frames = TransformImages.transform_frames

    def transform_after_the_gate(self: TransformImages, frames: list[np.ndarray]) -> list[np.ndarray]:
        if not gate.wait(30):
            raise TimeoutError('the test did not open the gate')
        return transform_frames(self, frames)

    monkeypatch.setattr(TransformImages, 'transform_frames', transform_after_the_gate)
    with _Headset(service) as headset:
        try:
            run = _readied_run(service, headset, runtime, socket_path, cameras=[keys.EXTERIOR_IMAGE], image_fps=30)
            headset.press(a=1.0)
            _drive_until(run, lambda _: service.state().control)
            headset.pose = _raised(HAND)
            moved = _drive_until(
                run,
                lambda step: (
                    _is_move(step) and bool(np.linalg.norm(_target(step).translation - ROBOT_POSE.translation) > 0.04)
                ),
            )
            shift = _target(moved).translation - ROBOT_POSE.translation
            np.testing.assert_allclose(np.linalg.norm(shift), 0.05, atol=1e-6)
            assert service.state().cameras == (), 'the images wait for the gate'
        finally:
            gate.set()
        _drive_until(run, lambda _: service.state().cameras == (keys.EXTERIOR_IMAGE,))
        run.close()


def test_the_service_takes_no_camera_image_outside_a_running_trial(service):
    service.take_images({keys.EXTERIOR_IMAGE: OBS[keys.EXTERIOR_IMAGE]})
    assert service.state().cameras == () and service.camera_feeds() == {}


def test_the_camera_feeds_count_the_images_of_the_last_feed_span(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clock: _SkippingTime
):
    _readied_connection(service, socket_path, connect, session_query(cameras=[keys.EXTERIOR_IMAGE]))
    for _ in range(4):
        service.take_images({keys.EXTERIOR_IMAGE: OBS[keys.EXTERIOR_IMAGE]})
    [(name, feed)] = service.camera_feeds().items()
    assert name == keys.EXTERIOR_IMAGE and service.state().cameras == (keys.EXTERIOR_IMAGE,)
    assert feed.rate_hz == 4 / TeleopService.FEED_SEC and 0 <= feed.age_sec < 1
    clock.skip(TeleopService.FEED_SEC)
    assert service.camera_feeds() == {}


@pytest.mark.parametrize('headset_camera', [None, keys.EXTERIOR_IMAGE])
def test_the_headset_shows_the_first_camera_or_the_one_that_the_session_names(socket_path, connect, headset_camera):
    images = {
        keys.WRIST_IMAGE: np.full((24, 32, 3), 50, np.uint8),
        keys.EXTERIOR_IMAGE: np.full((48, 64, 3), 200, np.uint8),
    }
    query = session_query(cameras=list(images), headset_camera=headset_camera)
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        encoded = {name: encode_jpeg(image) for name, image in images.items()}
        connection.frame({**FRAME_REQUEST, **encoded})
        shown = keys.WRIST_IMAGE if headset_camera is None else headset_camera
        assert _main_level(service.view().image) == images[shown][0, 0, 0]
        assert service.state().cameras == (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
        connection.close()


def _main_level(view: np.ndarray) -> int:
    """The value at the centre of the part of ``view`` that shows the main camera."""
    width, height = VIEW_SIZE
    return int(view[height // 2, width // 2, 0])


def _column_levels(view: np.ndarray, count: int) -> list[int]:
    """The value at the centre of each of the ``count`` cells of the column of the other cameras."""
    width, height = VIEW_SIZE
    cell = height // count
    return [int(view[row * cell + cell // 2, width + OTHERS_WIDTH // 2, 0]) for row in range(count)]


def test_the_headset_shows_the_other_cameras_in_a_column_beside_the_main_camera(socket_path, connect):
    levels = {keys.EXTERIOR_IMAGE: 200, keys.WRIST_IMAGE: 50, keys.EXTERIOR_IMAGE_2: 120}
    query = session_query(cameras=list(levels))
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        images = {name: encode_jpeg(np.full((48, 64, 3), level, np.uint8)) for name, level in levels.items()}
        frame = {**FRAME_REQUEST, **images}
        connection.frame(frame)
        connection.frame(frame)
        width, height = VIEW_SIZE
        view = service.view().image
        assert view.shape == (height, width + OTHERS_WIDTH, 3)
        assert _main_level(view) == 200
        assert _column_levels(view, 2) == [50, 120]
        service.choose_camera(keys.WRIST_IMAGE)
        assert _main_level(service.view().image) == 50
        assert _column_levels(service.view().image, 2) == [200, 120]
        assert _column_levels(service.view(camera=False).image, 2) == [0, 0], 'a clear panel shows the text alone'
        connection.close()


@pytest.mark.parametrize('frontend', [webxr.Frontend.PHONE])
def test_the_phone_shows_only_the_selected_camera_and_counts_its_source_images(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    cameras = [keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE]
    _readied_connection(service, socket_path, connect, session_query(cameras=cameras))
    bridge = command._Bridge(service)
    sent, views = RecordingEmitter[dict](), RecordingEmitter[np.ndarray]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(views, clock=SystemClock())
    for receiver in (bridge.controller_positions, bridge.buttons, bridge.page_input):
        receiver._bind(ManualCommandReceiver())
    now = [0.0]
    clock = cast(pimm.Clock, types.SimpleNamespace(now=lambda: now[0]))
    loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), clock)
    exterior = np.full((48, 64, 3), 200, np.uint8)
    wrist = np.full((48, 64, 3), 50, np.uint8)
    for selected, images in [
        (keys.EXTERIOR_IMAGE, {keys.EXTERIOR_IMAGE: exterior, keys.WRIST_IMAGE: wrist}),
        (keys.EXTERIOR_IMAGE, {keys.WRIST_IMAGE: wrist}),
        (keys.WRIST_IMAGE, {keys.EXTERIOR_IMAGE: exterior}),
        (keys.WRIST_IMAGE, {keys.WRIST_IMAGE: wrist}),
    ]:
        service.choose_camera(selected)
        service.take_images(images)
        now[0] += 1
        next(loop)
    assert [state['shown_image_count'] for _, state in sent.emitted] == [1, 1, 1, 2]
    # The camera can stream before the first robot frame, but that video cannot authorize a press.
    assert [stamp.get(command.VIEW_IMAGE) for stamp, _ in views.emitted] == [0, 0, 0, 0]
    assert all(stamp.get(command.VIEW_BUTTONS) is None for stamp, _ in views.emitted)
    for (_, view), image in zip(views.emitted, (exterior, exterior, wrist, wrist), strict=True):
        np.testing.assert_array_equal(view, image, 'the phone shows only the selected camera, with no headset prompts')


@pytest.mark.parametrize(
    ('settings', 'allowed'),
    [({}, True), ({'takeover': True}, True), ({'arms': 'BIMANUAL'}, False), ({'operator_position': None}, False)],
)
def test_only_one_arm_with_a_clutch_allows_touch(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    settings: dict[str, Any],
    allowed: bool,
):
    connection = connect(socket_path, session_query(**settings))
    _until_phase(service, Phase.READY_WAIT)
    assert (service.state().touch_trial is not None) is allowed
    service.cancel_ready_wait(service.state().button_view)
    connection.close()


def test_touch_cannot_drive_a_leader_arm(socket_path: Path, connect: Callable[..., TeleopConnection]):
    with TeleopService(
        ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, leaders={None: _Leader(np.zeros(6))}
    ) as service:
        connection = connect(socket_path)
        _until_phase(service, Phase.READY_WAIT)
        assert service.state().touch_trial is None
        service.cancel_ready_wait(service.state().button_view)
        connection.close()


def _touch_ready(service: TeleopService) -> str:
    _until_phase(service, Phase.READY_WAIT)
    trial = service.state().touch_trial
    assert trial is not None
    for b in [0.0, 1.0, 0.0]:
        _take(service, replace(_buttons(b=b), touch=webxr.Touch(trial, None)))
    return trial


def test_a_simulated_trial_with_touch_reaches_the_first_motion_command(service: TeleopService, socket_path: Path):
    camera = keys.EXTERIOR_IMAGE
    runtime = Executor(time.monotonic_ns, simulated=True, charge=InferenceCharge.NONE, max_real_time_factor=1.0)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            ready = pool.submit(_touch_ready, service)
            run = start_policy(runtime, _policy(socket_path, cameras=[camera]))
            trial = ready.result()
        try:
            obs = ({**OBS, keys.camera_delivery(camera): n} for n in itertools.count())
            _drive_until(run, lambda _: service.shown_image_count() > 0, obs=obs)
            touch = webxr.Touch(trial, service.shown_image_count())
            _take(service, replace(_buttons(a=1), touch=touch))
            _drive_until(run, _is_move, obs=obs)
        finally:
            run.close()
    finally:
        runtime.close()


@pytest.mark.parametrize('frontend', [webxr.Frontend.PHONE])
@pytest.mark.parametrize('mode', ['standalone', 'default_dagger', 'switch_hold'])
@pytest.mark.parametrize('release_paused', [True, False])
def test_phone_touch_holds_the_arm_until_explicit_release(
    service: TeleopService,
    socket_path: Path,
    runtime: Executor,
    mode: str,
    release_paused: bool,
    is_held: Callable[[Step], bool],
):
    camera = keys.EXTERIOR_IMAGE
    service.station_cameras = (camera,)
    manager = _policy(socket_path, takeover=mode == 'switch_hold')
    if mode == 'standalone':
        policy = manager
    elif mode == 'default_dagger':
        policy = positronic.cfg.policy.dagger.override(
            base=_Grasp(), **{'manager.address.uds': str(socket_path)}
        ).instantiate()
    else:
        limit = StepLimit(joints=0.05, position=0.02, rotation=0.1, grip=0.2)
        policy = SwitchHold(Dagger(_Grasp(), manager), (keys.ROBOT_COMMAND, keys.TARGET_GRIP), {None: limit})
    with ThreadPoolExecutor(max_workers=1) as pool:
        ready = pool.submit(_touch_ready, service)
        run = start_policy(runtime, policy)
        trial = ready.result()
    measured_grip = 0.8
    observations = ({**OBS, keys.GRIP: measured_grip, keys.camera_delivery(camera): n} for n in itertools.count())

    def send(a: int, b: int = 0, down: bool = False, live: bool = True, release: bool = False) -> None:
        image = service.shown_image_count() if live else None
        counts = {Button.A: a, Button.B: b, Button.RELEASE: int(release)}
        buttons = _buttons(b=float(down), trigger=0.8, presses=counts)
        _take(service, replace(buttons, touch=webxr.Touch(trial, image, image)))

    try:
        first = _drive_until(run, lambda _: service.shown_image_count() > 0, obs=observations)
        assert not first.commands if mode == 'standalone' else first.outputs[CONTROL_SOURCE] == BASE
        send(1)
        taken = _drive_until(run, _is_move, obs=observations)
        assert not is_held(taken)
        measured_grip = 0.6  # A contact can keep the gripper from reaching its target.
        send(1, live=False)
        send(1, live=False)
        send(1)
        paused = _drive_until(run, is_held, obs=observations)
        assert set(paused.commands) == {keys.ROBOT_COMMAND, keys.TARGET_GRIP}
        np.testing.assert_allclose(_target(paused).translation, ROBOT_POSE.translation, atol=1e-6)
        assert paused.commands[keys.TARGET_GRIP] == pytest.approx(0.8)
        assert service.state().paused
        send(2)
        resumed = _drive_until(run, lambda step: not is_held(step), obs=observations)
        np.testing.assert_allclose(_target(resumed).translation, ROBOT_POSE.translation, atol=1e-6)
        assert resumed.commands[keys.TARGET_GRIP] == pytest.approx(0.8)
        if release_paused:
            send(2, live=False)
            _drive_until(run, is_held, obs=observations)
        # A short tap on Complete cannot release control.
        send(2, 1, down=True)
        send(2, 1)
        still_controlled = run.send(next(observations))
        assert _is_move(still_controlled) and is_held(still_controlled) is release_paused
        send(2, 1, release=True)
        released = _drive_until(run, lambda step: not _is_move(step), obs=observations)
        assert not released.commands if mode == 'standalone' else released.outputs[CONTROL_SOURCE] == BASE
        service.take_sample({}, {})
        with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
            _drive(run, 5.0, obs=observations)
    finally:
        run.close()


@pytest.mark.parametrize('stop', ['camera', 'stalled'])
def test_a_touch_interruption_cancels_handback_and_cannot_resume_from_an_old_prompt(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], stop: str
):
    cameras = [keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE]
    connection = connect(socket_path, session_query(takeover=True, cameras=cameras))
    trial = _touch_ready(service)
    frame = {**CLOSED_REQUEST, **{name: encode_jpeg(OBS[keys.EXTERIOR_IMAGE]) for name in cameras}}

    def step(n: int) -> dict[str, Any]:
        return connection.frame({**frame, **{keys.camera_delivery(name): n for name in cameras}})

    assert step(0) == step(1) == {}
    image = service.shown_image_count()
    take = _with_current_view(service, _buttons(presses={Button.A: 1}))
    _take(service, replace(take, touch=webxr.Touch(trial, image)))
    assert ACTION in step(2)
    image = service.shown_image_count()
    handback = _with_current_view(service, _buttons(presses={Button.A: 1, Button.RELEASE: 1}))
    _take(service, replace(handback, touch=webxr.Touch(trial, image)))
    assert service.state().handing_back
    if stop == 'camera':
        service.choose_camera(keys.WRIST_IMAGE)
    else:
        _take(service, replace(handback, touch=webxr.Touch(trial, None, image)))
    assert step(3)[HOLD] is True
    stale = _buttons(presses={Button.A: 2, Button.RELEASE: 1})
    new = webxr.Touch(trial, service.shown_image_count())
    _take(service, replace(stale, press_views=handback.press_views, touch=new))
    assert step(4)[HOLD] is True
    service.take_sample({}, {})
    with pytest.raises(RuntimeError, match='Lost tracking of the right controller'):
        step(5)


def test_a_delayed_touch_reply_cannot_reach_the_arm(
    service: TeleopService, socket_path: Path, runtime: Executor, monkeypatch: pytest.MonkeyPatch
):
    # Delay the reply after the service computes an actual pose and grip. No previous step may play while waiting.
    camera = keys.EXTERIOR_IMAGE
    service.silence_limit = 0.3
    with ThreadPoolExecutor(max_workers=1) as pool:
        ready = pool.submit(_touch_ready, service)
        run = start_policy(runtime, _policy(socket_path, cameras=[camera]))
        trial = ready.result()
    obs = ({**OBS, keys.camera_delivery(camera): n} for n in itertools.count())
    try:
        _drive_until(run, lambda _: service.shown_image_count() > 0, obs=obs)
        touch = webxr.Touch(trial, service.shown_image_count())
        _take(service, replace(_buttons(a=1), touch=touch))
        _drive_until(run, _is_move, obs=obs)
        send = service.next_frame
        held = threading.Event()

        def delayed(observation: dict[str, Any]) -> dict[str, Any]:
            commands = send(observation)
            if ACTION in commands:
                held.set()
                time.sleep(0.6)
            return commands

        monkeypatch.setattr(service, 'next_frame', delayed)
        _take(service, replace(_buttons(trigger=1.0), touch=touch))
        time.sleep(0.05)
        with pytest.raises(TimeoutError, match='No inference response'):
            run.send(next(obs))
        assert held.is_set()
    finally:
        run.close()


@pytest.mark.parametrize('bitrate', [None, 1_000_000], ids=['jpeg', 'h264'])
@pytest.mark.parametrize('secondary', [False, True], ids=['primary', 'right-eye'])
def test_a_held_camera_does_not_refresh_the_phone_even_when_other_images_arrive(
    service: TeleopService, socket_path: Path, runtime: Executor, bitrate: int | None, secondary: bool
):
    wrist, exterior = keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE
    shown = keys.camera_output(wrist, keys.RIGHT_VIEW) if secondary else wrist
    cameras = [shown, exterior, wrist] if secondary else [shown, exterior]
    policy = _policy(socket_path, cameras=cameras, video_bitrate=bitrate)
    with ThreadPoolExecutor(max_workers=1) as pool:
        ready = pool.submit(_touch_ready, service)
        run = start_policy(runtime, policy)
        assert ready.result() == service.state().touch_trial
    image = OBS[exterior]
    # The service drops a delivery that is not newer than the last one, so the numbers go on from call to call.
    deliveries = itertools.count()

    def observations(delivery: int) -> Iterator[dict]:
        for n in deliveries:
            yield {
                **OBS,
                **{name: image.copy() for name in cameras if name != exterior},
                keys.camera_delivery(wrist): n,
                keys.camera_delivery(shown): delivery,
                keys.camera_output(exterior, keys.DELIVERY): n,
            }

    def exterior_is_newer() -> bool:
        # The images of one request arrive less than 0.1 s apart. A feed with no new image for a while goes away.
        feeds = service.camera_feeds()
        return exterior in feeds and (shown not in feeds or feeds[shown].age_sec > feeds[exterior].age_sec + 0.1)

    try:
        start = service.shown_image_count()
        # The first complete observation can contain a cached image from before Ready.
        _drive(run, 0.1, obs=observations(0))
        assert service.shown_image_count() == start
        _drive_until(run, lambda _: service.shown_image_count() > start, obs=observations(1))
        _drive_until(run, lambda _: exterior_is_newer(), obs=observations(1))
        assert service.shown_image_count() == start + 1
        _drive_until(run, lambda _: service.shown_image_count() > start + 1, obs=observations(2))
        assert service.shown_image_count() == start + 2
    finally:
        run.close()


@pytest.mark.parametrize('release', ['null', 'loss', 'stop', 'camera'])
@pytest.mark.parametrize('active', [True, False], ids=['moving', 'queued'])
def test_touch_release_before_the_next_frame_cancels_control_until_a_new_press(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], release: str, active: bool
):
    cameras = [keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE]
    connection = connect(socket_path, session_query(cameras=cameras))
    trial = _touch_ready(service)
    connection.wait_open()
    frame = {
        **CLOSED_REQUEST,
        **{camera: encode_jpeg(OBS[keys.EXTERIOR_IMAGE]) for camera in cameras},
        **{keys.camera_delivery(camera): 1 for camera in cameras},
    }
    assert connection.frame({**frame, **{keys.camera_delivery(name): 0 for name in cameras}}) == {}
    assert connection.frame(frame) == {}
    touch = webxr.Touch(trial, service.shown_image_count())
    assert service.state().touch_grip == pytest.approx(0.8)
    _take(service, replace(_buttons(trigger=0.8, a=1), touch=touch))
    if active:
        assert connection.frame(frame)[ACTION][-1] == pytest.approx(0.8)
    if release == 'null':
        service.take_sample({}, {})
    elif release == 'stop':
        _take(service, replace(_buttons(), touch=webxr.Touch(trial, None)))
    elif release == 'camera':
        service.choose_camera(keys.WRIST_IMAGE)
    losses = int(release == 'loss')
    _take(service, replace(_buttons(losses=losses), touch=touch))
    if release in ('null', 'loss'):
        with pytest.raises(RuntimeError, match='Lost tracking'):
            connection.frame(frame)
        return
    stopped = connection.frame(frame)
    assert stopped.get(HOLD) is True if active else stopped == {}
    assert not service.state().control
    if release == 'camera':
        frame[keys.camera_output(keys.WRIST_IMAGE, keys.DELIVERY)] = 2
        assert connection.frame(frame).keys() == stopped.keys()
        touch = webxr.Touch(trial, service.shown_image_count())
    _take(service, replace(_buttons(a=1, losses=losses, trigger=0.8), touch=touch))
    assert connection.frame(frame)[ACTION][-1] == pytest.approx(0.8)
    _take(service, replace(_buttons(losses=losses), touch=touch))
    assert connection.frame(frame)[ACTION][-1] == pytest.approx(0.0)


@pytest.mark.parametrize('overwritten', [False, True], ids=['read', 'overwritten'])
def test_a_stale_touch_sample_ends_the_trial_even_if_a_fresh_sample_follows(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], overwritten: bool
):
    camera = keys.EXTERIOR_IMAGE
    connection = connect(socket_path, session_query(cameras=[camera]))
    trial = _touch_ready(service)
    frame = {**CLOSED_REQUEST, camera: encode_jpeg(OBS[camera]), keys.camera_output(camera, keys.DELIVERY): 1}
    assert connection.frame({**frame, keys.camera_delivery(camera): 0}) == {}
    assert connection.frame(frame) == {}
    touch = webxr.Touch(trial, service.shown_image_count())
    served = WebXR(port=0, frontend=webxr.Frontend.PHONE, stale_limit=0.05)
    positions, buttons = RecordingEmitter(), RecordingEmitter()
    served.controller_positions._bind(positions, clock=SystemClock())
    served.buttons._bind(buttons, clock=SystemClock())
    now = 0.0
    stream = webxr._ControllerStream(served, lambda: now)

    def sample(sent_ms: int, presses: int, trigger: float, *, read: bool = True) -> None:
        nonlocal now
        state = replace(
            _with_current_view(service, _buttons(trigger=trigger, presses={Button.A: presses})), touch=touch
        )
        stream.take_from_socket(webxr.controller_message({RIGHT: HAND}, {RIGHT: state}, sent_ms))
        now += 0.060
        if read:
            service.take_sample(positions.emitted[-1][1], buttons.emitted[-1][1])

    sample(0, 0, 0.8)
    sample(33, 1, 0.8)
    assert connection.frame(frame)[ACTION][-1] == pytest.approx(0.8)
    # A sample every 60 ms keeps the connection alive, but the delay grows by 27 ms each time.
    sample(66, 2, 0.0, read=not overwritten)
    if overwritten:
        sample(180, 2, 0.0)
        sample(240, 2, 0.0)
    with pytest.raises(RuntimeError, match='Lost tracking'):
        connection.frame(frame)


@pytest.mark.parametrize(
    'params',
    [
        {},
        {'operator_position': None},
        {'operator_position': 'BACK'},
        {'arms': 'BIMANUAL'},
        {'takeover': True},
        {'cameras': [keys.WRIST_IMAGE]},
    ],
)
def test_a_dropped_touch_trial_always_requires_ready_again(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], params: dict[str, Any]
):
    old = connect(socket_path)
    trial = _touch_ready(service)
    assert old.frame(FRAME_REQUEST) == {}
    assert old.session.metadata[LIVE_FRAME_TIMEOUT_S] <= service.silence_limit
    old.close()
    new = connect(socket_path, session_query(**params))
    _until(lambda: new.opening.done() or service.phase is Phase.READY_WAIT, 'the next session')
    assert service.phase is Phase.READY_WAIT
    assert service.state().touch_trial != trial
    for b in [0.0, 1.0]:
        _take(service, replace(_buttons(b=b), touch=webxr.Touch(trial, None)))
    service.cancel_ready_wait(service.state().button_view)
    with pytest.raises(RuntimeError, match='cancelled the trial'):
        new.wait_open()


@pytest.mark.parametrize('params', [{}, {'operator_position': None}, {'takeover': True}, {'arms': 'BIMANUAL'}])
def test_touch_ready_from_an_old_trial_cannot_start_a_new_one(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], params: dict[str, Any]
):
    old = connect(socket_path)
    trial = _touch_ready(service)
    old.wait_open()
    old.close()
    _until_cleared(service)
    new = connect(socket_path, session_query(**params))
    _until_phase(service, Phase.READY_WAIT)
    for b in [0.0, 1.0, 0.0, 1.0]:
        _take(service, replace(_buttons(b=b), touch=webxr.Touch(trial, None)))
    service.cancel_ready_wait(service.state().button_view)
    with pytest.raises(RuntimeError, match='cancelled the trial'):
        new.wait_open()


@pytest.mark.parametrize('button', [Button.B, Button.STICK])
def test_a_touch_press_answers_only_the_request_visible_at_the_press(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], button: Button
):
    camera = keys.EXTERIOR_IMAGE
    connection = connect(socket_path, session_query(cameras=[camera]))
    trial = _touch_ready(service)
    picture = np.full((480, 960, 3), 128, dtype=np.uint8)
    frame = {**FRAME_REQUEST, camera: encode_jpeg(picture), keys.camera_output(camera, keys.DELIVERY): 1}
    assert connection.frame({**frame, keys.camera_delivery(camera): 0}) == {}
    assert connection.frame(frame) == {}
    before = service.shown_image_count()
    frame[CONTROL_WAITING_HELP] = WaitingHelp(request=APPROVE, n=1).model_dump_json()
    # A request can change without a delivery. The same source image can appear with and without it.
    assert connection.frame(frame) == {}
    held = _buttons(b=float(button is Button.B), stick=float(button is Button.STICK))
    _take(service, replace(held, touch=webxr.Touch(trial, before)))
    assert connection.frame(frame) == {}
    frame[keys.camera_output(camera, keys.DELIVERY)] = 2
    assert connection.frame(frame) == {}
    shown = service.shown_image_count()
    previous = webxr.Touch(trial, shown, confirm_image=before, cancel_image=before)
    _take(service, replace(held, touch=previous))
    assert connection.frame(frame) == {}
    first_view = service.phone_view()
    assert first_view.button_view
    # If the first sample was lost, the next one still carries the image at the press.
    frame[CONTROL_WAITING_HELP] = WaitingHelp(request=APPROVE, n=2).model_dump_json()
    assert connection.frame(frame) == {}
    frame[keys.camera_output(camera, keys.DELIVERY)] = 3
    assert connection.frame(frame) == {}
    live = service.shown_image_count()
    second_view = service.phone_view()
    assert second_view.button_view and not np.array_equal(first_view.image, second_view.image)
    late = webxr.Touch(trial, live, confirm_image=shown, cancel_image=shown)
    _take(service, replace(_buttons(presses={button: 2}), touch=late))
    assert connection.frame(frame) == {}
    answer = (
        webxr.Touch(trial, live, confirm_image=live, cancel_image=shown)
        if button is Button.B
        else webxr.Touch(trial, live, confirm_image=shown, cancel_image=live)
    )
    _take(service, replace(_buttons(presses={button: 3}), touch=answer))
    answered = connection.frame(frame)
    press = AnswerPress.model_validate(answered[ANSWER])
    assert press.n == 2 and press.answer is (HelpAnswer.YES if button is Button.B else HelpAnswer.NO)
    frame[CONTROL_WAITING_HELP] = WaitingHelp(request=APPROVE, n=3).model_dump_json()
    assert connection.frame(frame) == answered
    _take(service, replace(_buttons(presses={button: 3}), touch=answer))
    assert connection.frame(frame) == answered


@pytest.mark.parametrize('delayed', [False, True], ids=['frozen', 'delayed'])
def test_a_give_up_hold_on_a_frozen_phone_ends_the_trial_with_an_unseen_approval(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    delayed: bool,
    clock: _SkippingTime,
):
    camera = keys.EXTERIOR_IMAGE
    connection = connect(socket_path, session_query(cameras=[camera]))
    trial = _touch_ready(service)
    connection.wait_open()
    request = {**FRAME_REQUEST, camera: encode_jpeg(OBS[camera]), keys.camera_output(camera, keys.DELIVERY): 1}
    assert connection.frame({**request, keys.camera_delivery(camera): 0}) == {}
    assert connection.frame(request) == {}
    image = service.shown_image_count() if delayed else None
    request[CONTROL_WAITING_HELP] = WaitingHelp(request=APPROVE, n=1).model_dump_json()
    assert connection.frame(request) == {}
    held = replace(_buttons(stick=1), touch=webxr.Touch(trial, image, cancel_image=image))
    _take(service, held)
    assert connection.frame(request) == {}
    clock.skip(HOLD_SEC)
    _take(service, held)
    assert connection.frame(request) == {END: PolicyEnd.GIVE_UP.value}


def _stereo_pair(left: int, right: int) -> np.ndarray:
    """A stereo pair of two grey eyes of 320x240, each with its own level of blue."""
    return np.hstack([np.full((240, 320, 3), (120, 120, level), np.uint8) for level in (left, right)])


@pytest.mark.parametrize('failure', ['stack', 'decoder', 'reconnect'])
def test_failed_touch_setup_releases_the_stereo_feed_and_accepts_the_next_trial(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
):
    camera = keys.EXTERIOR_IMAGE
    service.take_stereo(camera, _stereo_pair(200, 100), 90.0)
    bitrate = 1_000_000 if failure == 'decoder' else None
    query = session_query(cameras=[camera], stereo_camera=camera, video_bitrate=bitrate)
    previous = None
    if failure == 'reconnect':
        first = connect(socket_path, query)
        previous = _touch_ready(service)
        frame = {**FRAME_REQUEST, camera: encode_jpeg(OBS[camera]), keys.camera_output(camera, keys.DELIVERY): 1}
        assert first.frame(frame) == {}
        first.close()
        _until_cleared(service)
        service.take_stereo(camera, _stereo_pair(200, 100), 90.0)
    target, name = (service_module, 'AnnexBDecoder') if failure == 'decoder' else (TeleopModel, 'client_stack')
    with patch.object(target, name, side_effect=ValueError('cannot prepare the trial')):
        failed = connect(socket_path, query)
        trial = _touch_ready(service)
        assert trial != previous
        with pytest.raises(RuntimeError, match='cannot prepare the trial'):
            failed.wait_open()
    assert service.phase is Phase.IDLE
    assert service.state().touch_trial is None and not service.asks_for_stereo(camera)
    monkeypatch.setattr(TeleopService, 'STEREO_WAIT_SEC', 0)
    with pytest.raises(service_module.StereoNotFed):
        service.wait_for_stereo(protocol.SessionParams(cameras=(camera,), stereo_camera=camera), threading.Event())
    new = connect(socket_path)
    assert _touch_ready(service) != trial
    assert new.frame(FRAME_REQUEST) == {}


@contextmanager
def _stereo_trial(
    socket_path: Path, connect: Callable[..., TeleopConnection]
) -> Iterator[tuple[TeleopService, TeleopConnection]]:
    """A running trial of a session that names the exterior camera as its stereo camera, and the wrist camera, with one
    frame of each in mono."""
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, stereo_pitch_deg=30.0) as service:
        service.take_stereo(keys.EXTERIOR_IMAGE, _stereo_pair(200, 100), 90.0)
        query = session_query(cameras=[keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE], stereo_camera=keys.EXTERIOR_IMAGE)
        connection = _readied_connection(service, socket_path, connect, query)
        mono = {keys.EXTERIOR_IMAGE: 150, keys.WRIST_IMAGE: 50}
        images = {name: encode_jpeg(np.full((48, 64, 3), level, np.uint8)) for name, level in mono.items()}
        connection.frame({**FRAME_REQUEST, **images})
        try:
            yield service, connection
        finally:
            connection.close()


def test_touch_counts_the_numbered_mono_image_even_when_old_stereo_pairs_arrive(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    camera = keys.EXTERIOR_IMAGE
    service.take_stereo(camera, _stereo_pair(200, 100), 90.0)
    connection = connect(socket_path, session_query(cameras=[camera], stereo_camera=camera))
    _touch_ready(service)
    connection.wait_open()
    image = encode_jpeg(np.full((VIEW_SIZE[1], VIEW_SIZE[0], 3), 50, np.uint8))
    frame = {**FRAME_REQUEST, camera: image, keys.camera_delivery(camera): 0}
    start = service.shown_image_count()
    assert connection.frame(frame) == {}
    for _ in range(20):
        service.take_stereo(camera, _stereo_pair(200, 100), 90.0)
    assert service.shown_image_count() == start
    frame[keys.camera_output(camera, keys.DELIVERY)] = 1
    assert connection.frame(frame) == {}
    service.take_stereo(camera, _stereo_pair(220, 110), 90.0)
    assert connection.frame(frame) == {}
    assert service.shown_image_count() == start + 1
    assert _main_level(service.phone_view().image) == 50


def test_the_phone_shows_the_left_eye_of_the_stereo_camera(socket_path: Path, connect: Callable[..., TeleopConnection]):
    with _stereo_trial(socket_path, connect) as (service, _):
        view = service.phone_view()
        assert view.stereo is None and view.image.shape == (240, 320, 3)
        assert view.image[120, 160, 2] == 200


def test_the_headset_shows_the_two_eyes_of_the_stereo_camera_side_by_side_with_the_column(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    with _stereo_trial(socket_path, connect) as (service, _):
        view = service.view()
        column = OTHERS_WIDTH * 240 // VIEW_SIZE[1]
        assert view.image.shape == (240, 2 * 320 + column, 3)
        assert view.stereo == service_module.StereoLayout(90.0, (320, 240), 30.0)
        left, right = view.image[:, :320], view.image[:, 320:640]
        assert (left[120, 160, 2], right[120, 160, 2]) == (200, 100)
        np.testing.assert_array_equal(left[..., 0], right[..., 0], 'each eye has the same text at the same place')
        assert (left[..., 0] != 120).any()
        assert view.image[120, 640 + column // 2, 0] == 50, 'the column shows the wrist camera'


def test_a_mono_camera_on_the_headset_shows_the_stereo_camera_as_a_mono_cell_of_the_column(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    with _stereo_trial(socket_path, connect) as (service, _):
        service.choose_camera(keys.WRIST_IMAGE)
        mono = service.view()
        width, height = VIEW_SIZE
        assert mono.stereo is None and mono.image.shape == (height, width + OTHERS_WIDTH, 3)
        assert _main_level(mono.image) == 50
        assert mono.image[height // 2, width + OTHERS_WIDTH // 2, 2] == 200, 'the column shows the left eye of the pair'
        service.choose_camera(keys.EXTERIOR_IMAGE)
        assert service.view().stereo is not None


def test_a_new_stereo_pair_of_the_shown_camera_changes_the_view(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    with _stereo_trial(socket_path, connect) as (service, _):
        count = service.shown_image_count()
        service.take_stereo(keys.EXTERIOR_IMAGE, _stereo_pair(200, 100), 90.0)
        assert service.shown_image_count() == count + 1


def test_a_mono_image_of_the_shown_stereo_camera_leaves_the_view_as_is(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    with _stereo_trial(socket_path, connect) as (service, connection):
        count = service.shown_image_count()
        image = encode_jpeg(np.full((48, 64, 3), 10, np.uint8))
        connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: image, keys.WRIST_IMAGE: image})
        assert service.shown_image_count() == count
        assert service.view().image[120, 160, 2] == 200, 'the stereo pair is the one picture of its camera'


def test_a_takeover_sees_the_stereo_camera_stale_when_its_pairs_stop_and_its_mono_frames_go_on(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clock: _SkippingTime
):
    service.take_stereo(keys.EXTERIOR_IMAGE, _stereo_pair(200, 100), 90.0)
    query = session_query(takeover=True, cameras=[keys.EXTERIOR_IMAGE], stereo_camera=keys.EXTERIOR_IMAGE)
    connection = _readied_connection(service, socket_path, connect, query)
    clock.skip(TeleopService.FEED_SEC)
    connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: encode_jpeg(np.zeros((48, 64, 3), np.uint8))})
    assert keys.EXTERIOR_IMAGE not in service.cameras().live
    valid_until = service.state().valid_until
    assert valid_until is not None and valid_until < clock.monotonic(), 'the shown picture of the camera is stale'
    connection.close()


def test_a_session_with_a_stereo_camera_fails_at_its_start_when_no_stereo_pair_of_it_comes(
    socket_path: Path, runtime: Executor, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(TeleopService, 'STEREO_WAIT_SEC', 0.2)
    service = TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC)
    service.take_stereo(keys.WRIST_IMAGE, _stereo_pair(0, 0), 90.0)
    refusal = 'the session shows image.exterior in stereo, and no stereo pair of it came in 0.2 s'
    cameras = [keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE]
    with service:
        with pytest.raises(RuntimeError, match=refusal):
            start_policy(runtime, _policy(socket_path, cameras=cameras, stereo_camera=keys.EXTERIOR_IMAGE))
        assert service.state().phase is Phase.IDLE
        assert not service.asks_for_stereo(keys.EXTERIOR_IMAGE), 'a session that did not start asks for no pairs'


def _until(condition: Callable[[], bool], what: str, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f'timed out waiting for {what}'
        time.sleep(0.005)


def test_the_service_asks_for_the_stereo_pairs_of_the_stereo_camera_of_a_session_while_the_session_is_open(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        assert not service.asks_for_stereo(keys.EXTERIOR_IMAGE)
        service.take_stereo(keys.EXTERIOR_IMAGE, _stereo_pair(200, 100), 90.0)
        query = session_query(cameras=[keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE], stereo_camera=keys.EXTERIOR_IMAGE)
        connection = _readied_connection(service, socket_path, connect, query)
        assert service.asks_for_stereo(keys.EXTERIOR_IMAGE) and not service.asks_for_stereo(keys.WRIST_IMAGE)
        connection.close()
        _until(lambda: not service.asks_for_stereo(keys.EXTERIOR_IMAGE), 'the end of the ask at the session end')


def _run_feed(feed: StereoFeed, stop: MutableShouldStop) -> None:
    """Run ``feed`` until ``stop``, and sleep for each time that it asks for."""
    for sleep in feed.run(cast(pimm.SignalReceiver, stop), SystemClock()):
        time.sleep(sleep.seconds)


def test_the_stereo_feed_of_the_run_reaches_the_headset_through_the_window(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    port, stop = free_port(), MutableShouldStop()
    feed = StereoFeed(keys.EXTERIOR_IMAGE, port, eye_size=(160, 120))
    pairs, meta = ManualCommandReceiver(), ManualCommandReceiver()
    feed.stereo._bind(pairs)
    feed.meta._bind(meta)
    feed.stereo_on._bind(RecordingEmitter(), clock=SystemClock())
    meta.push({CAMERA_MATRIX: _EYE_MATRIX, EYE_SIZE: [320, 240]})
    pairs.push(pimm.shared_memory.NumpySMAdapter.lazy_init(_stereo_pair(200, 100), None))
    service = TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, stereo_pitch_deg=20.0)
    with service, Window(window_app(service), port), ThreadPoolExecutor(1) as pool:
        running = pool.submit(_run_feed, feed, stop)
        query = session_query(cameras=[keys.EXTERIOR_IMAGE], stereo_camera=keys.EXTERIOR_IMAGE)
        connection = _readied_connection(service, socket_path, connect, query)
        connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: encode_jpeg(np.zeros((48, 64, 3), np.uint8))})
        view = service.view()
        stop.set(True)
        running.result(timeout=5)
        connection.close()
    assert view.stereo is not None and view.stereo.hfov_deg == pytest.approx(90.0)
    assert (view.stereo.eye_size, view.stereo.pitch_deg) == ((160, 120), 20.0)
    assert abs(int(view.image[60, 80, 2]) - 200) < 8 and abs(int(view.image[60, 240, 2]) - 100) < 8


# An eye 320 px wide with a focal length of 160 px is 90 degrees wide
_EYE_MATRIX = [[160.0, 0.0, 160.0], [0.0, 160.0, 120.0], [0.0, 0.0, 1.0]]


class _StereoCamera(pimm.ControlSystem, StereoSource):
    """A camera that sends a black frame each 20 ms, and with it the pair `_stereo_pair(200, 100)` while ``stereo`` is
    bound and ``stereo_on`` is on. It sends `_EYE_MATRIX` and its eye size on ``stereo_meta`` at its start. It counts
    the frames and the pairs that it sent."""

    def __init__(self):
        self.frame = pimm.ControlSystemEmitter[NumpySMAdapter](self)
        self.stereo = pimm.ControlSystemEmitter[NumpySMAdapter](self)
        self.stereo_meta = pimm.ControlSystemEmitter[dict[str, Any]](self)
        self.stereo_on = pimm.DefaultingReceiver[bool](self, default=False)
        self.frames_sent = 0
        self.pairs_sent = 0

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Sleep]:
        self.stereo_meta.emit({CAMERA_MATRIX: _EYE_MATRIX, EYE_SIZE: [320, 240]})
        frame = NumpySMAdapter.lazy_init(np.zeros((240, 320, 3), np.uint8), None)
        pair = NumpySMAdapter.lazy_init(_stereo_pair(200, 100), None)
        while not should_stop.value:
            self.frame.emit(frame)
            self.frames_sent += 1
            if self.stereo.num_bound > 0 and self.stereo_on.value:
                self.stereo.emit(pair)
                self.pairs_sent += 1
            yield pimm.Sleep(0.02)

    def pairs_until_off(self) -> int:
        """Wait until ``stereo_on`` is off and each later pass of the camera reads it so. Return the pairs sent."""
        _until(lambda: not self.stereo_on.value, 'the stereo pairs to turn off')
        frames = self.frames_sent
        _until(lambda: self.frames_sent >= frames + 2, 'two more frames')
        return self.pairs_sent

    def frames_later(self, count: int) -> None:
        """Wait until the camera sends ``count`` more frames."""
        frames = self.frames_sent
        _until(lambda: self.frames_sent >= frames + count, f'{count} more frames')


def _stereo_rig(camera: pimm.ControlSystem, frame: pimm.ControlSystemEmitter) -> Embodiment:
    """A rig that observes ``frame`` of ``camera`` as its exterior image."""
    return Embodiment(
        descriptor='stereo_rig',
        observations={keys.EXTERIOR_IMAGE: Observation(frame, Serializers.camera_images)},
        commands={},
        prepare_handlers={},
        static_meta={'rig': 'stereo'},
        meta_source=None,
        control_systems=(camera,),
    )


def test_a_connected_stereo_feed_sends_the_pairs_of_its_camera_to_the_headset_only_while_a_stereo_session_is_open(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    port, camera = free_port(), _StereoCamera()
    rig, feed = _stereo_rig(camera, camera.frame), StereoFeed(keys.EXTERIOR_IMAGE, port, eye_size=(160, 120))
    service = TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, stereo_pitch_deg=20.0)
    image = encode_jpeg(np.zeros((48, 64, 3), np.uint8))
    with service, Window(window_app(service), port), pimm.World() as world, ThreadPoolExecutor(1) as pool:
        connect_stereo_feed(world, rig, feed)
        running = pool.submit(world.run, [camera, feed])
        try:
            camera.frames_later(5)
            assert camera.pairs_sent == 0, 'no session asks for pairs'
            query = session_query(cameras=[keys.EXTERIOR_IMAGE], stereo_camera=keys.EXTERIOR_IMAGE)
            stereo = _readied_connection(service, socket_path, connect, query)
            for _ in range(2):
                stereo.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: image})
            view = service.view()
            stereo.close()
            pairs = camera.pairs_until_off()
            mono = _readied_connection(service, socket_path, connect, session_query(cameras=[keys.EXTERIOR_IMAGE]))
            for _ in range(2):
                mono.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: image})
            camera.frames_later(5)
            mono.close()
        finally:
            world.request_stop()
            running.result(timeout=5)
    assert view.stereo is not None and view.stereo.hfov_deg == pytest.approx(90.0)
    assert abs(int(view.image[60, 80, 2]) - 200) < 8 and abs(int(view.image[60, 240, 2]) - 100) < 8
    assert pairs > 0 and camera.pairs_sent == pairs, 'a session with no stereo camera asks for no pairs'


def test_a_stereo_feed_turns_the_pairs_off_when_it_loses_the_service_and_on_when_it_connects_again(socket_path: Path):
    port, camera = free_port(), _StereoCamera()
    rig, feed = _stereo_rig(camera, camera.frame), StereoFeed(keys.EXTERIOR_IMAGE, port)
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        service.ask_for_stereo(keys.EXTERIOR_IMAGE)
        with pimm.World() as world, ThreadPoolExecutor(1) as pool:
            connect_stereo_feed(world, rig, feed)
            running = pool.submit(world.run, [camera, feed])
            try:
                with Window(window_app(service), port):
                    _until(lambda: camera.pairs_sent > 0, 'the first pair')
                pairs = camera.pairs_until_off()
                camera.frames_later(5)
                assert camera.pairs_sent == pairs
                with Window(window_app(service), port):
                    _until(lambda: camera.pairs_sent > pairs, 'a pair after the feed connects again')
            finally:
                world.request_stop()
                running.result(timeout=5)


def test_a_stereo_feed_sends_its_pairs_under_the_camera_name_that_it_reads_last(socket_path: Path):
    """A run that changes which camera an image name reads gives the feed of each camera its new name. The service
    then asks the feed of the new name, and no longer the feed of the old one."""
    port, stop = free_port(), MutableShouldStop()
    feed = StereoFeed(keys.EXTERIOR_IMAGE, port)
    meta, names, switches = ManualCommandReceiver(), ManualCommandReceiver(), RecordingEmitter()
    feed.stereo._bind(ManualCommandReceiver())
    feed.meta._bind(meta)
    feed.camera_name._bind(names)
    feed.stereo_on._bind(switches, clock=SystemClock())
    meta.push({CAMERA_MATRIX: _EYE_MATRIX, EYE_SIZE: [320, 240]})

    def last_switch() -> bool | None:
        return switches.emitted[-1][1] if switches.emitted else None

    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        service.ask_for_stereo(keys.EXTERIOR_IMAGE)
        with Window(window_app(service), port), ThreadPoolExecutor(1) as pool:
            running = pool.submit(_run_feed, feed, stop)
            try:
                _until(lambda: last_switch() is True, 'the ask of the exterior camera')
                names.push(keys.EXTERIOR_IMAGE_2)
                _until(lambda: last_switch() is False, 'the end of the ask after the new name')
                service.ask_for_stereo(keys.EXTERIOR_IMAGE_2)
                _until(lambda: last_switch() is True, 'the ask of the new name')
            finally:
                stop.set(True)
                running.result(timeout=5)


def test_a_stereo_feed_connected_to_its_driver_alone_sends_the_pairs_of_that_driver(socket_path: Path):
    """A run that reads a camera through a switch of its own connects the feed to the camera, which no observation
    of the rig names."""
    port, camera = free_port(), _StereoCamera()
    feed = StereoFeed(keys.EXTERIOR_IMAGE, port)
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        service.ask_for_stereo(keys.EXTERIOR_IMAGE)
        with Window(window_app(service), port), pimm.World() as world, ThreadPoolExecutor(1) as pool:
            connect_stereo_source(world, camera, feed)
            running = pool.submit(world.run, [camera, feed])
            try:
                _until(lambda: camera.pairs_sent > 0, 'the first pair')
            finally:
                world.request_stop()
                running.result(timeout=5)


def test_connecting_a_stereo_source_refuses_a_driver_that_sends_no_pairs():
    with pimm.World() as world, pytest.raises(ValueError, match='The driver Passive sends no stereo pairs'):
        connect_stereo_source(world, Passive(), StereoFeed(keys.EXTERIOR_IMAGE))


def test_connecting_a_stereo_feed_refuses_a_camera_that_the_rig_does_not_observe_or_whose_driver_sends_no_pairs():
    camera = _StereoCamera()
    with pimm.World() as world:
        with pytest.raises(ValueError, match="'image.wrist' is not an observation of stereo_rig: image.exterior"):
            connect_stereo_feed(world, _stereo_rig(camera, camera.frame), StereoFeed(keys.WRIST_IMAGE))
        mono = Passive()
        rig = _stereo_rig(mono, pimm.ControlSystemEmitter(mono))
        with pytest.raises(ValueError, match="'image.exterior' sends no stereo pairs: its driver is Passive"):
            connect_stereo_feed(world, rig, StereoFeed(keys.EXTERIOR_IMAGE))


class _Watching(Policy):
    """A policy that commands nothing and counts the observations that it gets."""

    def __init__(self):
        self.observations = 0

    def run(self, runtime: Runtime) -> PolicyGenerator:
        obs = yield
        while True:
            self.observations += 1
            obs = yield Step({}, obs[policy_keys.OBS.TIME_NS] + 20_000_000)


def _record_one_episode(output_dir: Path, socket_path: Path, feed: bool, asked: bool) -> tuple[Episode, int]:
    """One episode of `_stereo_rig` that the operator ends after 5 observations, recorded into ``output_dir``, and the
    count of pairs that the camera sent. A service at ``socket_path`` and its window run beside it. With ``feed``, a
    `StereoFeed` of the exterior camera runs too, and with ``asked``, the service asks it for its pairs. Then the
    episode ends only after the first pair."""
    camera, policy = _StereoCamera(), _Watching()
    rig = _stereo_rig(camera, camera.frame)
    harness = Harness(rig)
    writer = LocalDatasetWriter(output_dir)
    port = free_port()
    service = TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC)
    with service, Window(window_app(service), port), pimm.World() as world:
        service.ask_for_stereo(keys.EXTERIOR_IMAGE if asked else None)
        wire_embodiment(world, harness, rig)
        caller, done = world.pair(harness.perform_task), world.pair(harness.done)
        feeds = [StereoFeed(keys.EXTERIOR_IMAGE, port)] if feed else []
        for stereo_feed in feeds:
            connect_stereo_feed(world, rig, stereo_feed)

        def ended(answer: pimm.calls.Answer) -> bool:
            return answer.done() or (policy.observations >= 5 and (not asked or camera.pairs_sent > 0))

        def script(clock: pimm.Clock) -> Iterator[pimm.Command]:
            answer = caller(Rollout(Task('look', None), policy, writer))
            yield from testing_inference.wait(lambda: ended(answer), 'five steps', clock)
            done.emit({eval_keys.ENDED_BY: eval_keys.EndedBy.OPERATOR, eval_keys.SUCCESS: True})
            yield from testing_inference.wait(answer.done, 'the end of the episode', clock)
            answer.result()

        world.run([harness, camera, *feeds, PageOperator(script)])
    (episode,) = LocalDataset(output_dir)
    return episode, camera.pairs_sent


def test_a_stereo_feed_leaves_the_signals_and_the_statics_of_a_recorded_episode_as_they_are(
    tmp_path: Path, socket_path: Path
):
    mono, no_feed_pairs = _record_one_episode(tmp_path / 'mono', socket_path, feed=False, asked=False)
    for asked in (False, True):
        stereo, pairs = _record_one_episode(tmp_path / f'stereo_{asked}', socket_path, feed=True, asked=asked)
        assert (no_feed_pairs, pairs > 0) == (0, asked), 'the camera sends pairs only while the service asks for them'
        assert sorted(stereo.signals) == sorted(mono.signals)
        assert stereo.static.keys() == mono.static.keys()
        differ = sorted(name for name in mono.static if stereo.static[name] != mono.static[name])
        assert differ == []


def test_a_session_that_names_no_stereo_camera_waits_for_no_stereo_pair_and_shows_mono(
    socket_path: Path, connect: Callable[..., TeleopConnection]
):
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        connection = _readied_connection(service, socket_path, connect, session_query(cameras=[keys.EXTERIOR_IMAGE]))
        service.take_stereo(keys.EXTERIOR_IMAGE, _stereo_pair(200, 100), 90.0)
        connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: encode_jpeg(np.full((480, 640, 3), 150, np.uint8))})
        view = service.view()
        assert view.stereo is None and _main_level(view.image) == 150
        assert not service.asks_for_stereo(keys.EXTERIOR_IMAGE)
        connection.close()


def test_a_session_with_a_stereo_camera_that_it_does_not_send_is_refused_at_connect(
    service: TeleopService, socket_path: Path
):
    with pytest.raises(RuntimeError, match='stereo_camera must be one of the cameras'):
        _client(socket_path, 'cameras=["image.wrist"]&stereo_camera="image.exterior"').new_session()


def test_the_service_refuses_a_stereo_pair_of_no_two_eyes_and_a_pitch_out_of_range(socket_path: Path):
    service = TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC)
    with pytest.raises(ValueError, match='two eyes side by side'):
        service.take_stereo(keys.EXTERIOR_IMAGE, np.zeros((240, 321, 3), np.uint8), 90.0)
    with pytest.raises(ValueError, match='between 0 and 180'):
        service.take_stereo(keys.EXTERIOR_IMAGE, _stereo_pair(0, 0), 180.0)
    with pytest.raises(ValueError, match='stereo_pitch_deg must not exceed 90'):
        TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, stereo_pitch_deg=91.0)


def test_the_headset_view_keeps_its_size_from_the_wait_for_a_trial_to_the_trial(socket_path, connect):
    station = (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, cameras=station) as service:
        idle = service.view().image
        connection = _readied_connection(service, socket_path, connect)
        image = encode_jpeg(np.full((24, 32, 3), 50, np.uint8))
        connection.frame({**FRAME_REQUEST, **dict.fromkeys(station, image)})
        assert service.view().image.shape == idle.shape
        connection.close()


def test_the_wait_for_ready_shows_the_cameras_of_its_session_and_not_those_of_the_last_run(socket_path, connect):
    image = encode_jpeg(np.full((24, 32, 3), 50, np.uint8))
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        last = _readied_connection(service, socket_path, connect, session_query(cameras=[keys.WRIST_IMAGE]))
        for _ in range(2):
            last.frame({**FRAME_REQUEST, keys.WRIST_IMAGE: image})
        last.close()
        _until_cleared(service)
        cameras = [keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2]
        connection = connect(socket_path, session_query(cameras=cameras))
        _until_phase(service, Phase.READY_WAIT)
        assert service.cameras().names == tuple(cameras)
        waiting = service.view().image
        _take(service, _buttons(b=1.0))
        _take(service, _buttons())
        connection.wait_open()
        connection.frame({**FRAME_REQUEST, **dict.fromkeys(cameras, image)})
        assert service.view().image.shape == waiting.shape
        connection.close()


def test_a_wait_for_ready_that_fails_leaves_the_cameras_of_the_station(socket_path):
    session = protocol.SessionParams(cameras=(keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2))
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, cameras=[keys.WRIST_IMAGE]) as service:
        with _cancel_in_ready_wait(service), pytest.raises(service_module.TrialNotStarted, match='cancelled the trial'):
            service.wait_for_ready(session, threading.Event())
        assert service.cameras().names == (keys.WRIST_IMAGE,)


@pytest.mark.parametrize('headset_camera', [None, keys.EXTERIOR_IMAGE])
def test_the_camera_that_the_teleoperator_chose_is_the_main_camera_of_the_wait_for_ready(
    socket_path, connect, headset_camera
):
    station = [keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE]
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, cameras=station) as service:
        service.choose_camera(keys.WRIST_IMAGE)
        connection = connect(socket_path, session_query(cameras=station, headset_camera=headset_camera))
        _until_phase(service, Phase.READY_WAIT)
        assert service.cameras().shown == keys.WRIST_IMAGE
        service.cancel_ready_wait(service.state().button_view)
        connection.close()


def test_a_session_of_one_camera_shows_that_camera_with_no_column(socket_path, connect):
    query = session_query(cameras=[keys.WRIST_IMAGE])
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        connection.frame({**FRAME_REQUEST, keys.WRIST_IMAGE: encode_jpeg(np.zeros((48, 64, 3), np.uint8))})
        assert service.view().image.shape == (48, 64, 3)
        connection.close()


def test_a_session_that_names_no_cameras_gets_the_cameras_of_the_station(socket_path, connect):
    """So a plan need not name the cameras of the rig that the station runs."""
    station = (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, cameras=station) as service:
        assert service.cameras() == CameraState(station, (), None, None)
        connection = _readied_connection(service, socket_path, connect)
        image = encode_jpeg(np.full((24, 32, 3), 50, np.uint8))
        connection.frame({**FRAME_REQUEST, **dict.fromkeys(station, image)})
        assert service.state().cameras == station
        assert service.cameras() == CameraState(station, station, keys.WRIST_IMAGE, None)
        connection.close()


def test_a_station_camera_list_that_is_one_string_is_refused(socket_path):
    with pytest.raises(ValueError, match='cameras must be a list of camera names'):
        TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, cameras=keys.WRIST_IMAGE)


def test_the_cameras_that_a_session_names_go_before_the_cameras_of_the_station(socket_path, connect):
    query = session_query(cameras=[keys.EXTERIOR_IMAGE])
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, cameras=[keys.WRIST_IMAGE]) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: encode_jpeg(np.zeros((24, 32, 3), np.uint8))})
        assert service.state().cameras == (keys.EXTERIOR_IMAGE,)
        connection.close()


def test_the_camera_that_the_teleoperator_chose_goes_before_the_one_of_the_session_and_holds(socket_path, connect):
    images = {
        keys.WRIST_IMAGE: np.full((24, 32, 3), 50, np.uint8),
        keys.EXTERIOR_IMAGE: np.full((48, 64, 3), 200, np.uint8),
    }
    query = session_query(cameras=list(images), headset_camera=keys.WRIST_IMAGE)
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        frame = {**FRAME_REQUEST, **{name: encode_jpeg(image) for name, image in images.items()}}
        # Two frames: a trial that answered one frame stays for a session that resumes it
        connection.frame(frame)
        connection.frame(frame)
        service.choose_camera(keys.EXTERIOR_IMAGE)
        assert _main_level(service.view().image) == 200
        assert service.cameras().shown == keys.EXTERIOR_IMAGE
        service.choose_camera(None)
        assert _main_level(service.view().image) == 50
        service.choose_camera(keys.EXTERIOR_IMAGE)
        connection.close()
        _until_cleared(service)
        assert service.cameras().chosen == keys.EXTERIOR_IMAGE, 'the choice went with the trial'


def test_a_view_with_no_camera_shows_the_text_on_black(socket_path, connect):
    """A clear panel shows black as clear: with no camera image, only the text floats over the room."""
    query = session_query(cameras=[keys.WRIST_IMAGE])
    width, height = VIEW_SIZE
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        bright = np.full((height, width, 3), 200, np.uint8)
        connection.frame({**FRAME_REQUEST, keys.WRIST_IMAGE: encode_jpeg(bright)})
        assert service.view().image[height // 2, width // 2].min() > 150
        assert not service.view(camera=False).image[height // 2, width // 2].any()
        connection.close()


def test_a_view_with_no_task_shows_the_control_line_and_not_the_task(service, socket_path, connect):
    connection = _readied_connection(service, socket_path, connect)
    connection.frame({**FRAME_REQUEST, protocol.TASK: 'Pick the cube.'})
    with_task, no_task = service.view().image, service.view(task=False).image
    other_task = {**FRAME_REQUEST, protocol.TASK: 'Open the drawer and put the cup in it.'}
    connection.frame(other_task)
    assert not np.array_equal(service.view().image, with_task), 'the view with the task shows the new task'
    np.testing.assert_array_equal(service.view(task=False).image, no_task, 'the view with no task shows no task')
    _take(service, _buttons(a=1.0))
    _take(service, _buttons())
    connection.frame(other_task)
    assert service.state().control
    assert not np.array_equal(service.view(task=False).image, no_task), 'the view with no task shows the control line'


def test_the_bottom_of_the_view_names_the_camera_and_the_use_of_y(socket_path, connect):
    query = session_query(cameras=[keys.WRIST_IMAGE])
    width, height = VIEW_SIZE
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        idle = service.view().image
        connection = _readied_connection(service, socket_path, connect, query)
        connection.frame({**FRAME_REQUEST, keys.WRIST_IMAGE: encode_jpeg(np.zeros((height, width, 3), np.uint8))})
        running = service.view(camera=False).image
        connection.close()
    # One line of the hint while no camera shows, and the camera above it while one does
    assert idle[height - 26 :].any() and not idle[height - 48 : height - 30].any()
    assert running[height - 48 : height - 30].any()


def test_a_long_task_wraps_to_the_width_of_the_main_camera(service, socket_path, connect):
    def text_bottom(view: np.ndarray) -> int:
        """The lowest row of the text at the top of a view on black."""
        return int(np.flatnonzero(view[: view.shape[0] // 2].any(axis=(1, 2))).max())

    task = 'Pick each cube from the left bin and place it in the right bin, then close the lid of the box.'
    connection = _readied_connection(service, socket_path, connect)
    connection.frame({**FRAME_REQUEST, protocol.TASK: 'Pick the cube.'})
    short = service.view().image
    connection.frame({**FRAME_REQUEST, protocol.TASK: task})
    long = service.view().image
    assert not long[:, -8:].any(), 'no text reaches the right margin of the view'
    assert text_bottom(long) > text_bottom(short), 'the long task takes more rows'


# A word of 43 letters just fits a row, so a row of it with '...' after it does not
@pytest.mark.parametrize(
    'task', ['Pick the ' + 'a' * 120 + ' cube.', ' '.join(['a' * 43] * 5)], ids=['a long word', 'a long line']
)
def test_each_row_of_a_long_task_fits_the_width_of_the_main_camera(service, socket_path, connect, task):
    connection = _readied_connection(service, socket_path, connect)
    connection.frame({**FRAME_REQUEST, protocol.TASK: task})
    assert not service.view().image[:, -8:].any(), 'no text reaches the right margin of the view'


def test_a_task_of_many_rows_leaves_the_state_of_the_trial_at_the_top_of_the_view(service, socket_path, connect):
    task = ' '.join(['Pick each cube from the left bin and place it in the right bin.'] * 6)
    connection = _readied_connection(service, socket_path, connect)
    connection.frame({**FRAME_REQUEST, protocol.TASK: task})
    view = service.view().image
    middle = view.shape[0] // 2
    assert not view[middle : middle + 30].any(), 'the task, the control line and the line of the ends stay at the top'


def test_a_camera_of_the_run_that_the_station_does_not_name_stays_listed_and_live_between_trials(socket_path, connect):
    query = session_query(cameras=[keys.EXTERIOR_IMAGE])
    image = encode_jpeg(np.full((24, 32, 3), 50, np.uint8))
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC, cameras=[keys.WRIST_IMAGE]) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: image})
        connection.frame({**FRAME_REQUEST, keys.EXTERIOR_IMAGE: image})
        connection.close()
        _until_cleared(service)
        cameras = service.cameras()
    assert cameras.names == (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE)
    assert cameras.live == (keys.EXTERIOR_IMAGE,)


def test_a_camera_stays_live_between_trials_and_not_longer_than_the_live_window(socket_path, connect, monkeypatch):
    """Images come only while a trial runs, when the teleoperator is in the headset and does not see the page."""
    query = session_query(cameras=[keys.WRIST_IMAGE])
    image = encode_jpeg(np.full((24, 32, 3), 50, np.uint8))
    with TeleopService(ServedUnixSocket(socket_path), 5.0, 0.05, HOLD_SEC) as service:
        connection = _readied_connection(service, socket_path, connect, query)
        connection.frame({**FRAME_REQUEST, keys.WRIST_IMAGE: image})
        connection.frame({**FRAME_REQUEST, keys.WRIST_IMAGE: image})
        connection.close()
        _until_cleared(service)
        assert service.cameras().live == (keys.WRIST_IMAGE,)
        monkeypatch.setattr(TeleopService, 'LIVE_SEC', 0.0)
        assert service.cameras().live == ()


def test_the_headset_bridge_takes_the_view_that_the_page_asks_for(socket_path, monkeypatch):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC)
    asked = []

    def view(camera: bool = True, task: bool = True) -> service_module.HeadsetView:
        asked.append((camera, task))
        return service_module.HeadsetView(np.zeros((2, 2, 3), np.uint8), None)

    monkeypatch.setattr(service, 'view', view)
    bridge = command._Bridge(service)
    bridge.page_state._bind(RecordingEmitter[dict](), clock=SystemClock())
    bridge.view._bind(RecordingEmitter[np.ndarray](), clock=SystemClock())
    bridge.controller_positions._bind(ManualCommandReceiver())
    bridge.buttons._bind(ManualCommandReceiver())
    page_input = ManualCommandReceiver()
    bridge.page_input._bind(page_input)
    now = [0.0]
    clock = cast(pimm.Clock, types.SimpleNamespace(now=lambda: now[0]))
    loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), clock)
    next(loop)
    for text_only, task_hidden in ((False, True), (True, False), (False, False)):
        page_input.push({command.TEXT_ONLY: text_only, command.TASK_HIDDEN: task_hidden})
        now[0] += 1 / 16
        next(loop)
    assert asked == [(True, True), (True, False), (False, True), (True, True)]


def test_the_headset_bridge_logs_the_camera_feeds_once_each_log_span(socket_path, monkeypatch, caplog):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC)
    monkeypatch.setattr(service, 'view', lambda camera=True, task=True: _BLANK_VIEW)
    monkeypatch.setattr(service, 'camera_feeds', lambda: {keys.EXTERIOR_IMAGE: service_module.CameraFeed(9.5, 0.04)})
    bridge = command._Bridge(service)
    bridge.page_state._bind(RecordingEmitter[dict](), clock=SystemClock())
    bridge.view._bind(RecordingEmitter[np.ndarray](), clock=SystemClock())
    for receiver in (bridge.controller_positions, bridge.buttons, bridge.page_input):
        receiver._bind(ManualCommandReceiver())
    now = [0.0]
    clock = cast(pimm.Clock, types.SimpleNamespace(now=lambda: now[0]))
    loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), clock)
    with caplog.at_level(logging.INFO, logger=command.__name__):
        next(loop)
        now[0] = command._Bridge.FEED_LOG_SEC
        next(loop)
        next(loop)
    assert [record.getMessage() for record in caplog.records] == [
        f'Camera images: {keys.EXTERIOR_IMAGE} at 9.5 Hz, the last 0.04 s ago'
    ]


def _bridge_on_a_fake_clock(socket_path, monkeypatch, view_fps):
    """A headset bridge at ``view_fps`` on a fake clock, the time of that clock, the count of the images of the shown
    camera, and the views that the bridge sends."""
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC)
    image_count = [0]
    monkeypatch.setattr(service, 'shown_image_count', lambda: image_count[0])
    bridge = command._Bridge(service, view_fps=view_fps)
    views = RecordingEmitter[np.ndarray]()
    bridge.view._bind(views, clock=SystemClock())
    bridge.page_state._bind(RecordingEmitter[dict](), clock=SystemClock())
    for receiver in (bridge.controller_positions, bridge.buttons, bridge.page_input):
        receiver._bind(ManualCommandReceiver())
    now = [0.0]
    clock = cast(pimm.Clock, types.SimpleNamespace(now=lambda: now[0]))
    loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), clock)
    return loop, now, image_count, views


def test_the_headset_bridge_sends_a_new_image_of_the_shown_camera_at_the_next_view_slot(socket_path, monkeypatch):
    loop, now, image_count, views = _bridge_on_a_fake_clock(socket_path, monkeypatch, view_fps=8.0)
    sent = []
    # One view period is 1/8 s, and the bridge sends the view again after two periods with no new image.
    for at, new_image in [(0, 0), (10, 1), (11, 1), (14, 0), (18, 0), (25, 0), (33, 0), (34, 0)]:
        now[0] = at / 64
        image_count[0] += new_image
        next(loop)
        sent.append(len(views.emitted))
    assert sent == [1, 2, 2, 2, 3, 3, 3, 4]


def test_the_headset_bridge_sends_at_most_one_view_each_view_period_under_a_burst_of_images(socket_path, monkeypatch):
    loop, now, image_count, views = _bridge_on_a_fake_clock(socket_path, monkeypatch, view_fps=8.0)
    for poll in range(256):
        now[0] = poll / 256
        image_count[0] += 1
        next(loop)
    assert len(views.emitted) == 8


def test_the_headset_bridge_sends_the_view_at_the_view_rate_under_a_steady_stream_of_images(socket_path, monkeypatch):
    loop, now, image_count, views = _bridge_on_a_fake_clock(socket_path, monkeypatch, view_fps=30.0)
    sent_at = []
    sleep = next(loop)
    while now[0] < 1.0:
        now[0] += sleep.seconds
        image_count[0] += 1
        sleep = next(loop)
        if len(views.emitted) > len(sent_at) + 1:
            sent_at.append(now[0])
    assert len(sent_at) >= 29
    np.testing.assert_allclose(np.diff(sent_at), 1 / 30)


def test_the_service_counts_only_the_images_of_the_shown_camera(service, socket_path, connect):
    query = session_query(cameras=[keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE], headset_camera=keys.WRIST_IMAGE)
    _readied_connection(service, socket_path, connect, query)
    image = OBS[keys.EXTERIOR_IMAGE]
    before = service.shown_image_count()
    service.take_images({keys.EXTERIOR_IMAGE: image})
    assert service.shown_image_count() == before
    service.take_images({keys.EXTERIOR_IMAGE: image, keys.WRIST_IMAGE: image})
    assert service.shown_image_count() == before + 1


def test_a_camera_that_neither_the_run_nor_the_station_has_cannot_be_chosen(socket_path):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC, cameras=[keys.WRIST_IMAGE])
    with pytest.raises(ValueError, match='no camera'):
        service.choose_camera(keys.EXTERIOR_IMAGE)
    service.choose_camera(keys.WRIST_IMAGE)
    assert service.cameras().chosen == keys.WRIST_IMAGE


@pytest.mark.parametrize(
    ('camera', 'chosen'), [(keys.WRIST_IMAGE, keys.WRIST_IMAGE), ([], None), ({'name': keys.WRIST_IMAGE}, None)]
)
def test_the_headset_bridge_takes_the_camera_that_the_page_chose_and_logs_a_camera_that_is_no_name(
    socket_path, camera, chosen
):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC, cameras=[keys.WRIST_IMAGE])
    bridge = command._Bridge(service)
    sent = RecordingEmitter[dict]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(RecordingEmitter[np.ndarray](), clock=SystemClock())
    bridge.controller_positions._bind(ManualCommandReceiver())
    bridge.buttons._bind(ManualCommandReceiver())
    page_input = ManualCommandReceiver()
    page_input.push({command.HEADSET_CAMERA: camera})
    bridge.page_input._bind(page_input)
    stop = types.SimpleNamespace(value=False)
    next(bridge.run(cast(pimm.SignalReceiver, stop), SystemClock()))
    [(_, state)] = sent.emitted
    assert state['chosen'] == chosen and state['cameras'] == (keys.WRIST_IMAGE,)


@pytest.mark.parametrize('view_fps', [0.0, -1.0, float('nan'), float('inf')])
def test_a_view_rate_that_is_not_finite_and_positive_is_refused(socket_path, view_fps):
    with pytest.raises(ValueError, match='view_fps must be finite and positive'):
        command._Bridge(TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC), view_fps)


@pytest.mark.parametrize('terms', [None, 'MIT # research only', '1.3', '@operator'])
def test_the_teleop_command_preserves_literal_station_terms(monkeypatch, terms):
    if terms is None:
        monkeypatch.delenv('POSITRONIC_INTERVENTION_LICENSE', raising=False)
    else:
        monkeypatch.setenv('POSITRONIC_INTERVENTION_LICENSE', terms)
    with patch.object(command, 'TeleopService', side_effect=InterruptedError) as start:
        with pytest.raises(InterruptedError):
            command.serve.override(open_window=False, notice=None).instantiate()
    assert start.call_args.kwargs.get('intervention_license') == terms


def test_the_teleop_command_refuses_a_stale_limit_of_the_headset_above_its_silence_limit():
    # A message that comes later than the silence limit finds control off, so its presses must do nothing
    command_with = command.serve.override(silence_limit=0.1, open_window=False, notice=None)
    with pytest.raises(ValueError, match='stale_limit of the headset must not exceed silence_limit'):
        command_with.instantiate()


def test_the_headset_bridge_sends_the_phase_and_the_control_for_the_phone_page(socket_path):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC)
    bridge = command._Bridge(service)
    sent, views = RecordingEmitter[dict](), RecordingEmitter[np.ndarray]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(views, clock=SystemClock())
    bridge.controller_positions._bind(ManualCommandReceiver())
    bridge.buttons._bind(ManualCommandReceiver())
    stop = types.SimpleNamespace(value=False)
    next(bridge.run(cast(pimm.SignalReceiver, stop), SystemClock()))
    [(_, state)] = sent.emitted
    assert state == {
        'phase': Phase.IDLE.value,
        'control': False,
        'cameras': (),
        'live': (),
        'shown': None,
        'chosen': None,
        'tracked': False,
        'takeover': None,
        'hold_sec': HOLD_SEC,
        'valid_until': None,
        'stereo': None,
        'touch_trial': None,
        'touch_grip': None,
        'shown_image_count': 0,
    }
    # A `Phase` here makes the process of the page import the service to unpickle the state.
    assert type(state['phase']) is str


def test_the_headset_bridge_sends_the_stereo_layout_of_its_view_in_the_page_state(
    socket_path: Path, monkeypatch: pytest.MonkeyPatch
):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 0.05, HOLD_SEC)
    image = np.zeros((240, 800, 3), np.uint8)
    layout = service_module.StereoLayout(90.0, (320, 240), 30.0)
    monkeypatch.setattr(service, 'view', lambda camera, task: service_module.HeadsetView(image, layout))
    bridge = command._Bridge(service)
    sent, views = RecordingEmitter[dict](), RecordingEmitter[np.ndarray]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(views, clock=SystemClock())
    bridge.controller_positions._bind(ManualCommandReceiver())
    bridge.buttons._bind(ManualCommandReceiver())
    next(bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), SystemClock()))
    [(_, state)] = sent.emitted
    [(_, view)] = views.emitted
    assert view is image
    assert json.loads(json.dumps(state))['stereo'] == {'hfov_deg': 90.0, 'eye_size': [320, 240], 'pitch_deg': 30.0}


def test_the_headset_bridge_sends_whether_the_service_gets_controller_data(socket_path):
    service = TeleopService(ServedUnixSocket(socket_path), 1.0, 60.0, HOLD_SEC)
    bridge = command._Bridge(service)
    sent = RecordingEmitter[dict]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(RecordingEmitter[np.ndarray](), clock=SystemClock())
    positions, buttons = ManualCommandReceiver(), ManualCommandReceiver()
    bridge.controller_positions._bind(positions)
    bridge.buttons._bind(buttons)
    bridge.page_input._bind(ManualCommandReceiver())
    now = [0.0]
    clock = cast(pimm.Clock, types.SimpleNamespace(now=lambda: now[0]))
    loop = bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), clock)
    next(loop)
    positions.push({webxr.RIGHT: HAND})
    buttons.push({webxr.RIGHT: _buttons()})
    now[0] += 1.0
    next(loop)
    assert [state['tracked'] for _, state in sent.emitted] == [False, True]


class _RecordingNotice:
    def __init__(self):
        self.calls: list[str] = []

    def show(self, text: command.NoticeText) -> None:
        self.calls.append(f'show {text.message}')

    def hide(self) -> None:
        self.calls.append('hide')


NOTICE_TEXTS = {
    Phase.HEADS_UP: command.NoticeText('Teleoperation run', 'A teleop episode comes'),
    Phase.READY_WAIT: command.NoticeText('Teleoperation trial', 'Press Ready'),
}


def _phase_notice_after(phases: list[Phase]) -> tuple[_RecordingNotice, MutableShouldStop, Generator]:
    """A phase notice that has read ``phases``, its stop flag and its loop."""
    notice, polled = _RecordingNotice(), iter(phases)
    phase_notice = command._PhaseNotice(notice, NOTICE_TEXTS, lambda: TrialState(next(polled), '', False, (), False, 0))
    stop = MutableShouldStop()
    loop = cast(Generator, phase_notice.run(cast(pimm.SignalReceiver, stop), SystemClock()))
    for _ in phases:
        next(loop)
    return notice, stop, loop


def test_the_notice_shows_while_a_trial_waits_for_ready():
    phases = [Phase.IDLE, Phase.READY_WAIT, Phase.READY_WAIT, Phase.RUNNING, Phase.ENDED, Phase.IDLE, Phase.READY_WAIT]
    notice, _, _ = _phase_notice_after([*phases, Phase.IDLE])
    assert notice.calls == ['show Press Ready', 'hide', 'show Press Ready', 'hide']


def test_the_notice_shows_the_heads_up_of_a_run_until_its_trial_waits_for_ready():
    notice, _, _ = _phase_notice_after([Phase.IDLE, Phase.HEADS_UP, Phase.HEADS_UP, Phase.READY_WAIT, Phase.RUNNING])
    assert notice.calls == ['show A teleop episode comes', 'hide', 'show Press Ready', 'hide']


def _service_notice(service: TeleopService) -> tuple[_RecordingNotice, Callable[[], None]]:
    """A phase notice of ``service``, and a function that runs one poll of its loop."""
    notice = _RecordingNotice()
    phase_notice = command._PhaseNotice(notice, NOTICE_TEXTS, service.state)
    loop = cast(Generator, phase_notice.run(cast(pimm.SignalReceiver, MutableShouldStop()), SystemClock()))
    return notice, lambda: next(loop)


def test_each_warm_up_shows_the_notice_again(service):
    notice, poll = _service_notice(service)
    service.start_heads_up(protocol.SessionParams())
    poll()
    service.start_heads_up(protocol.SessionParams())
    poll()
    assert notice.calls == ['show A teleop episode comes', 'hide', 'show A teleop episode comes']


def test_a_heads_up_that_stays_shows_the_notice_once(service):
    notice, poll = _service_notice(service)
    service.start_heads_up(protocol.SessionParams())
    for _ in range(3):
        poll()
    assert notice.calls == ['show A teleop episode comes']


def test_a_remote_session_shows_no_notice_and_the_next_session_at_the_station_shows_it(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    notice, poll = _service_notice(service)
    warm_up = connect(socket_path, 'remote=true', headers={wire.SESSION_PURPOSE_HEADER: wire.WARM_UP_PURPOSE})
    warm_up.wait_open()
    poll()
    warm_up.session.close()
    connect(socket_path, 'remote=true')
    _until_phase(service, Phase.READY_WAIT)
    poll()
    assert notice.calls == [], 'a remote teleoperator is away from the screen of the service'
    service.cancel_ready_wait(service.state().button_view)
    _until_cleared(service)
    connect(socket_path)
    _until_phase(service, Phase.READY_WAIT)
    poll()
    assert notice.calls == ['show Press Ready']
    service.cancel_ready_wait(service.state().button_view)


def test_the_notice_hides_the_heads_up_when_it_expires():
    notice, _, _ = _phase_notice_after([Phase.HEADS_UP, Phase.IDLE])
    assert notice.calls == ['show A teleop episode comes', 'hide']


def test_a_service_that_stops_in_the_ready_wait_hides_the_notice():
    notice, stop, loop = _phase_notice_after([Phase.READY_WAIT])
    stop.set(True)
    next(loop, None)
    assert notice.calls == ['show Press Ready', 'hide']


def test_a_world_that_closes_the_loop_in_the_ready_wait_hides_the_notice():
    notice, _, loop = _phase_notice_after([Phase.READY_WAIT])
    loop.close()
    assert notice.calls == ['show Press Ready', 'hide']


MACOS_DIALOG = ['osascript', '-e', 'display alert "Teleoperation trial" message "Press \\"Ready\\""']
LINUX_DIALOG = ['zenity', '--info', '--no-markup', '--width=700', '--title=Teleoperation trial', '--text=Press "Ready"']
LINUX_SOUND = ['paplay', '/sounds/ready.wav']


class _Process:
    def __init__(self, command: list[str], started: list[list[str]]):
        started.append(command)
        self.command = command
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True


@pytest.mark.parametrize(
    'platform, commands',
    [('darwin', [['afplay', '/sounds/ready.wav'], MACOS_DIALOG]), ('linux', [LINUX_DIALOG, LINUX_SOUND])],
    ids=['macos', 'linux'],
)
def test_the_desktop_notice_runs_the_notice_commands_of_the_platform(monkeypatch, platform, commands):
    started: list[list[str]] = []
    monkeypatch.setattr(command.sys, 'platform', platform)
    monkeypatch.setattr(command, 'subprocess', types.SimpleNamespace(Popen=lambda argv, env: _Process(argv, started)))
    command.DesktopNotice(sound='/sounds/ready.wav').show(command.NoticeText('Teleoperation trial', 'Press "Ready"'))
    assert started == commands


@pytest.mark.parametrize('platform, dialog', [('darwin', 'osascript'), ('linux', 'zenity')], ids=['macos', 'linux'])
def test_hide_closes_the_dialog(monkeypatch, platform, dialog):
    processes: list[_Process] = []

    def start(argv: list[str], env: dict[str, str] | None) -> _Process:
        processes.append(_Process(argv, []))
        return processes[-1]

    monkeypatch.setattr(command.sys, 'platform', platform)
    monkeypatch.setattr(command, 'subprocess', types.SimpleNamespace(Popen=start))
    notice = command.DesktopNotice()
    notice.show(NOTICE_TEXTS[Phase.READY_WAIT])
    notice.hide()
    assert [process.command[0] for process in processes if process.terminated] == [dialog]


def test_the_linux_dialog_starts_with_no_session_bus_and_no_accessibility_bus(monkeypatch):
    envs: dict[str, dict[str, str] | None] = {}

    def start(argv: list[str], env: dict[str, str] | None) -> _Process:
        envs[argv[0]] = env
        return _Process(argv, [])

    monkeypatch.setattr(command.sys, 'platform', 'linux')
    monkeypatch.setattr(command, 'subprocess', types.SimpleNamespace(Popen=start))
    command.DesktopNotice().show(NOTICE_TEXTS[Phase.READY_WAIT])
    zenity_env = envs['zenity']
    assert zenity_env is not None
    assert (zenity_env['DBUS_SESSION_BUS_ADDRESS'], zenity_env['NO_AT_BRIDGE']) == ('disabled:', '1')
    assert envs['paplay'] is None


def test_a_notice_program_that_is_missing_is_logged_and_the_next_one_runs(monkeypatch, caplog):
    started: list[list[str]] = []

    def start(argv: list[str], env: dict[str, str] | None) -> _Process:
        if argv[0] == 'zenity':
            raise FileNotFoundError(argv[0])
        return _Process(argv, started)

    monkeypatch.setattr(command.sys, 'platform', 'linux')
    monkeypatch.setattr(command, 'subprocess', types.SimpleNamespace(Popen=start))
    command.DesktopNotice().show(NOTICE_TEXTS[Phase.READY_WAIT])
    assert [argv[0] for argv in started] == ['paplay']
    assert 'Cannot show the notice with zenity' in caplog.text


@pytest.mark.parametrize('ending', ['give_up', 'time_limit'])
def test_every_end_of_a_session_leaves_no_trial_in_the_service(service, socket_path, runtime, ending):
    with _Headset(service) as headset:
        run = _readied_run(service, headset, runtime, socket_path, cameras=[keys.EXTERIOR_IMAGE])
        headset.press(a=1.0)
        _drive_until(run, _is_move)
        headset.buttons = _buttons(trigger=0.8)
        _drive_until(run, lambda step: step.commands.get(keys.TARGET_GRIP) == pytest.approx(0.8))
        assert service.state().task == OBS[keys.TASK] and service.state().cameras == (keys.EXTERIOR_IMAGE,)
        if ending == 'give_up':
            headset.buttons = _buttons(stick=1.0)
            assert _drive(run, 2.0)[1] is PolicyEnd.GIVE_UP
        run.close()
        _until_cleared(service)


def test_a_dropped_connection_in_the_ready_wait_frees_the_service_for_the_next_session(service, socket_path, connect):
    websocket = _raw_connection(socket_path)
    _until_phase(service, Phase.READY_WAIT)
    _drop(websocket)
    _until_cleared(service)
    _readied_connection(service, socket_path, connect)
    assert service.phase is Phase.RUNNING


def test_a_dropped_connection_after_frames_leaves_no_trial_in_the_service(service, socket_path):
    websocket, session_id = _raw_session(service, socket_path)
    _frames(websocket, session_id, count=2)
    assert service.state().task == OBS[keys.TASK]
    _drop(websocket)
    _until_cleared(service)


def test_a_session_that_drops_before_its_second_frame_resumes_with_no_second_ready(service, socket_path, connect):
    websocket, session_id = _raw_session(service, socket_path)
    _frames(websocket, session_id, count=1)
    _drop(websocket)
    connection = connect(socket_path)
    connection.wait_open()
    assert service.phase is Phase.RUNNING
    assert connection.frame(FRAME_REQUEST) == {}


def test_a_session_with_a_stereo_camera_and_no_stereo_pair_fails_and_leaves_the_dropped_trial_to_resume(
    service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    runtime: Executor,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(TeleopService, 'STEREO_WAIT_SEC', 0.2)
    websocket, session_id = _raw_session(service, socket_path)
    _frames(websocket, session_id, count=1)
    _drop(websocket)
    refusal = 'the session shows image.exterior in stereo, and no stereo pair of it came in 0.2 s'
    with pytest.raises(RuntimeError, match=refusal):
        start_policy(runtime, _policy(socket_path, cameras=[keys.EXTERIOR_IMAGE], stereo_camera=keys.EXTERIOR_IMAGE))
    connection = connect(socket_path)
    connection.wait_open()
    assert service.phase is Phase.RUNNING
    assert connection.frame(FRAME_REQUEST) == {}


def test_a_resumed_trial_keeps_its_clutch(service, socket_path, connect):
    with _Headset(service) as headset:
        websocket = _raw_connection(socket_path)
        _until_phase(service, Phase.READY_WAIT)
        headset.press(b=1.0)
        while (message := deserialise(websocket.recv(5)))[STATUS] != ServerStatus.READY:
            pass
        headset.press(a=1.0)
        _frames(websocket, message[SESSION_ID], count=1)
        assert service.state().control
        _drop(websocket)
        connection = connect(socket_path)
        connection.wait_open()
        assert service.state().control
        headset.press(a=1.0)
        connection.frame(FRAME_REQUEST)
        assert not service.state().control


def test_a_dropped_trial_that_no_session_resumes_in_time_is_forgotten(service, socket_path, monkeypatch):
    monkeypatch.setattr(TeleopService, 'RESUME_LIMIT_SEC', 0.2)
    websocket, session_id = _raw_session(service, socket_path)
    _frames(websocket, session_id, count=1)
    _drop(websocket)
    _until_cleared(service)


@pytest.mark.parametrize('ending', ['close', 'drop'])
def test_a_session_that_ends_before_its_first_frame_ends_its_trial_at_once(service, socket_path, connect, ending):
    if ending == 'close':
        _readied_connection(service, socket_path, connect).session.close()
    else:
        websocket, _ = _raw_session(service, socket_path)
        _drop(websocket)
    _until_cleared(service)
    connection = connect(socket_path)
    _until_phase(service, Phase.READY_WAIT)
    assert not connection.opening.done(), 'the next session waits for Ready'
    service.cancel_ready_wait(service.state().button_view)


def _warm_up(service: TeleopService, socket_path: Path, connect) -> None:
    """Open and close a warm-up session."""
    connection = connect(socket_path, headers={wire.SESSION_PURPOSE_HEADER: wire.WARM_UP_PURPOSE})
    connection.wait_open()
    assert service.phase is Phase.HEADS_UP
    connection.session.close()


def test_a_warm_up_session_opens_with_no_ready_and_leaves_the_heads_up_of_the_run(service, socket_path, connect):
    _warm_up(service, socket_path, connect)
    assert service.phase is Phase.HEADS_UP
    assert service.view_text().lines == ('Waiting for a trial',), 'the headset view shows no heads-up'


def test_the_heads_up_stays_until_the_trial_of_the_run_waits_for_ready(service, socket_path, connect):
    _warm_up(service, socket_path, connect)
    _take(service, _buttons())
    _take(service, _buttons(b=1.0))
    _take(service, _buttons())
    assert service.phase is Phase.HEADS_UP, 'a press of B in the heads-up readies nothing'
    connection = connect(socket_path)
    _until_phase(service, Phase.READY_WAIT)
    assert not connection.opening.done(), 'the trial of the run waits for Ready'
    _take(service, _buttons(b=1.0))
    _take(service, _buttons())
    connection.wait_open()
    assert service.phase is Phase.RUNNING


def test_the_heads_up_goes_after_its_time_limit(service, socket_path, connect, monkeypatch):
    clock = _FakeTime()
    monkeypatch.setattr(service_module, 'time', clock)
    _warm_up(service, socket_path, connect)
    clock.now += service.heads_up_limit
    _until_cleared(service)


def test_the_heads_up_logs_its_start_and_its_expiry_after_the_lock(
    service, socket_path, connect, lock_probe, monkeypatch
):
    clock = _FakeTime()
    monkeypatch.setattr(service_module, 'time', clock)
    _warm_up(service, socket_path, connect)
    clock.now += service.heads_up_limit
    _until_cleared(service)
    changes = [(message, free) for message, free in lock_probe.lines if Phase.HEADS_UP in message]
    assert changes == [
        ('Teleop trial: idle -> heads_up (a warm-up session starts)', True),
        ('Teleop trial: heads_up -> idle (the heads-up expired)', True),
    ]


def test_a_warm_up_session_does_not_resume_a_dropped_trial(service, socket_path, connect):
    websocket, session_id = _raw_session(service, socket_path)
    _frames(websocket, session_id, count=1)
    _drop(websocket)
    _warm_up(service, socket_path, connect)
    connection = connect(socket_path)
    _until_phase(service, Phase.READY_WAIT)
    assert not connection.opening.done(), 'the dropped trial went with the heads-up, so the session waits for Ready'
    service.cancel_ready_wait(service.state().button_view)


def test_the_next_session_of_a_run_starts_a_new_trial_after_the_last_one_ended(service, socket_path, runtime):
    with _Headset(service) as headset:
        first = _readied_run(service, headset, runtime, socket_path)
        _drive(first, 0.2)
        headset.buttons = _buttons(stick=1.0)
        assert _drive(first, 2.0)[1] is PolicyEnd.GIVE_UP
        first.close()
        headset.buttons = _buttons()
        _until_cleared(service)
        second = _readied_run(service, headset, runtime, socket_path)
        assert service.phase is Phase.RUNNING
        headset.press(a=1.0)
        _drive_until(second, _is_move)
        headset.buttons = _buttons(trigger=0.8)
        _drive_until(second, lambda step: step.commands.get(keys.TARGET_GRIP) == pytest.approx(0.8))
        second.close()
        _until_cleared(service)


def test_a_symlink_in_place_of_the_socket_directory_is_refused(tmp_path):
    own = tmp_path / 'own'
    own.mkdir(mode=0o700)
    link = tmp_path / 'link'
    link.symlink_to(own)
    with pytest.raises(PermissionError, match='not a link'):
        with TeleopService(ServedUnixSocket(link / 'teleop.sock'), 1.0, 0.1, HOLD_SEC):
            pass


@pytest.mark.parametrize('between_frames', [True, False])
def test_a_seen_handback_tap_can_finish_across_a_pause(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], between_frames: bool
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(FRAME_REQUEST)
    prompt = service.state().button_view

    def sample(a: int, b: int) -> None:
        state = _buttons(b=b, presses={Button.A: a, Button.B: 1})
        _take(service, replace(state, press_views=(prompt,) * len(state.values)))

    sample(1, 1)
    sample(2, 1)
    if between_frames:
        assert connection.frame(FRAME_REQUEST)[HOLD]
    sample(2, 0)
    assert ACTION not in connection.frame(FRAME_REQUEST)
    assert not service.state().control


def test_the_first_pedal_confirmation_cannot_arrive_after_the_paint_expires(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    _until_phase(leader_service, Phase.READY_WAIT)
    pedal = _ControlsPedal(leader_service)
    pedal.send()
    view = leader_service.state().button_view
    time.sleep(leader_service.WINDOW_PROMPT_NS / 1e9 + 0.01)
    leader_service.report_window_prompt(view)
    assert leader_service.state().needs_window_prompt
    assert leader_service.state().button_view > view


@pytest.mark.parametrize(('height', 'width', 'fits'), [(120, 160, False), (720, 160, False), (720, 960, True)])
def test_a_small_stereo_view_cannot_authorize_an_approval_it_cropped(
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    height: int,
    width: int,
    fits: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    with _stereo_trial(socket_path, connect) as (service, connection):
        clock = _FakeTime()
        clock.now = time.monotonic()
        monkeypatch.setattr(service_module, 'time', clock)
        service.take_stereo(keys.EXTERIOR_IMAGE, np.zeros((height, width * 2, 3), np.uint8), 90.0)
        image = encode_jpeg(np.full((48, 64, 3), 10, np.uint8))
        connection.frame({
            keys.EXTERIOR_IMAGE: image,
            keys.WRIST_IMAGE: image,
            **FRAME_REQUEST,
            protocol.TASK: 'Put the blue cube on the wooden table in front of the arm',
            CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json(),
        })
        assert APPROVE.reason in service.view_text().lines
        view = service.view()
        assert view.stereo is not None
        assert (view.button_view == service.state().button_view) is fits


def _leader_frame() -> dict[str, Any]:
    return {
        protocol.TASK: 'Pick up the cube',
        **{keys.arm_channel(protocol.JOINTS, arm): q for arm, q in FOLLOWER_JOINTS.items()},
        **{keys.arm_channel(protocol.GRIP, arm): [grip] for arm, grip in ARM_GRIPS.items()},
        **{keys.arm_channel(protocol.STATUS, arm): RobotStatus.AVAILABLE for arm in FOLLOWER_JOINTS},
    }


@pytest.mark.parametrize('separated', [True, False])
def test_a_pedal_pressed_while_space_holds_cannot_undo_the_key_release(
    leaders: dict[str | None, _Leader], socket_path: Path, connect: Callable[..., TeleopConnection], separated: bool
):
    left = keys.LEFT_ARM
    for arm, joints in FOLLOWER_JOINTS.items():
        leaders[arm].joints = joints
    request = _leader_frame()
    with TeleopService(ServedUnixSocket(socket_path), 60, 60, HOLD_SEC, leaders=leaders, key_delay_sec=0) as service:
        pedal = _ControlsPedal(service)
        connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
        pedal.ready()
        connection.wait_open()
        connection.frame(request)
        _press_space(service)
        connection.frame(request)
        assert service.state().control
        if separated:
            leaders[left].joints = FOLLOWER_JOINTS[left] + 0.5
        leaders[left].arrives = False
        pedal.see_prompt()
        pedal.send(CLUTCH, press=CLUTCH)
        _press_space(service)
        for _ in range(2):
            assert connection.frame(request).get(HOLD) is True
            assert not service.state().control
            assert not leaders[left].travels
        pedal.see_prompt()
        pedal.send(CLUTCH, press=CLUTCH)
        connection.frame(request)
        if separated:
            assert leaders[left].travels
        else:
            assert service.state().control
        connection.close()


@pytest.mark.parametrize('button', [Button.A, Button.B])
def test_a_clipped_view_cannot_resume_a_paused_takeover_or_hand_back(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], button: Button
):
    camera = keys.EXTERIOR_IMAGE
    service.take_stereo(camera, np.zeros((120, 320, 3), np.uint8), 90.0)
    query = session_query(takeover=True, cameras=[camera], stereo_camera=camera)
    connection = _readied_connection(service, socket_path, connect, query)
    request = {
        **FRAME_REQUEST,
        camera: encode_jpeg(np.zeros((48, 64, 3), np.uint8)),
        protocol.TASK: 'Put the blue cube on the wooden table in front of the arm',
    }
    _take(service, _buttons(presses={Button.A: 1}))
    assert ACTION in connection.frame(request)
    _take(service, _buttons(presses={Button.A: 2}))
    assert connection.frame(request)[HOLD]
    view = service.view()
    assert view.stereo is not None and service.state().paused
    counts = {Button.A: 3} if button == Button.A else {Button.A: 2, Button.B: 2}
    down = _buttons(a=float(button == Button.A), b=float(button == Button.B), presses=counts)
    for sample in (down, _buttons(presses=counts)):
        _take(service, replace(sample, press_views=(view.button_view,) * len(sample.values)))
    assert connection.frame(request)[HOLD]
    assert view.button_view == 0
    # A press that can only stop the trial still works without the video.
    stop = _buttons(stick=1, presses={**counts, Button.STICK: 1})
    stop = replace(stop, press_views=(view.button_view,) * len(stop.values))
    _take(service, stop)
    time.sleep(HOLD_SEC + 0.05)
    _take(service, stop)
    assert connection.frame(request) == {END: PolicyEnd.GIVE_UP.value}


@pytest.mark.parametrize('input_device', ['Space', 'pedal'])
def test_waiting_screen_before_first_frame(
    leader_service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    leaders: dict[str | None, _Leader],
    input_device: str,
):
    for arm, joints in FOLLOWER_JOINTS.items():
        leaders[arm].joints = joints
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    pedal = _ControlsPedal(leader_service)
    pedal.ready()
    connection.wait_open()
    waiting = leader_service.state()
    assert not waiting.needs_window_prompt
    old = waiting.button_view
    if input_device == 'Space':
        with pytest.raises(NoLeaderTrial):
            _press_space(leader_service)
    else:
        pedal.see_prompt()
        pedal.send(CLUTCH, press=CLUTCH)
    request = _leader_frame()
    connection.frame(request)
    assert not leader_service.state().control
    assert not any(leader.travels for leader in leaders.values())
    assert leader_service.state().button_view != old
    with pytest.raises(NoLeaderTrial):
        leader_service.press_clutch_key(old, repeated=False)
    leader_service.report_window_prompt(old)
    pedal.send(CLUTCH, press=CLUTCH)
    connection.frame(request)
    assert not leader_service.state().control
    pedal.see_prompt()
    pedal.send(CLUTCH, press=CLUTCH)
    connection.frame(request)
    assert leader_service.state().control
    connection.close()


@pytest.mark.parametrize('fits', [False, True])
@pytest.mark.parametrize('frontend', [webxr.Frontend.PHONE])
def test_an_approval_on_the_touch_page_needs_the_entire_request(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], fits: bool
):
    camera = keys.EXTERIOR_IMAGE
    connection = connect(socket_path, session_query(cameras=[camera]))
    trial = _touch_ready(service)
    connection.wait_open()
    picture = np.full((480, 960, 3), 128, dtype=np.uint8)
    frame = {**FRAME_REQUEST, camera: encode_jpeg(picture), keys.camera_output(camera, keys.DELIVERY): 1}
    frame[CONTROL_WAITING_HELP] = WaitingHelp(
        request=Help(kind=HelpKind.APPROVE, reason='Can you move? ' * (1 if fits else 80)), n=1
    ).model_dump_json()
    assert connection.frame(frame) == {}
    frame[keys.camera_output(camera, keys.DELIVERY)] = 2
    assert connection.frame(frame) == {}
    bridge = command._Bridge(service)
    sent, views = RecordingEmitter[dict](), RecordingEmitter[np.ndarray]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(views, clock=SystemClock())
    for receiver in (bridge.controller_positions, bridge.buttons, bridge.page_input):
        receiver._bind(ManualCommandReceiver())
    next(bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), SystemClock()))
    [(stamp, _)] = views.emitted
    image = stamp.get(command.VIEW_IMAGE)
    assert image == (service.shown_image_count() if fits else 0)
    _take(service, replace(_buttons(presses={Button.B: 2}), touch=webxr.Touch(trial, image, confirm_image=image)))
    assert (ANSWER in connection.frame(frame)) is fits
    connection.close()


@pytest.mark.parametrize('queued', [False, True])
def test_pressing_the_pedal_cannot_bypass_the_space_countdown(
    leader_service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    leaders: dict[str | None, _Leader],
    queued: bool,
):
    pedal = _ControlsPedal(leader_service)
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    pedal.ready()
    connection.wait_open()
    request = _leader_frame()
    connection.frame(request)
    if queued:
        pedal.see_prompt()
        pedal.send(CLUTCH, press=CLUTCH)
    _press_space(leader_service)
    if not queued:
        pedal.see_prompt()
        pedal.send(CLUTCH, press=CLUTCH)
    remaining = leader_service.state().key_clutch_in
    assert remaining is not None and remaining > 0
    assert connection.frame(request) == {}
    assert not any(leader.travels for leader in leaders.values())
    lines = ' '.join(line.text if isinstance(line, Badge) else line for line in leader_service.view_text().lines)
    assert 'Space' in lines and 'cancel' in lines and 'hands off' in lines
    assert 'hold a' not in lines.lower()
    _press_space(leader_service)
    assert connection.frame(request) == {}
    connection.close()


@pytest.mark.parametrize('tap_first', [False, True])
def test_only_a_tap_after_the_first_leader_clutch_press_can_cancel_the_pending_travel(
    leader_service: TeleopService,
    socket_path: Path,
    connect: Callable[..., TeleopConnection],
    leaders: dict[str | None, _Leader],
    tap_first: bool,
):
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    pedal = _ControlsPedal(leader_service)
    pedal.ready()
    connection.wait_open()
    request = _leader_frame()
    assert connection.frame(request) == {}
    pedal.see_prompt()
    if tap_first:
        pedal.send(CONFIRM, press=CONFIRM)
        pedal.send(CLUTCH, CONFIRM, press=CLUTCH)
    else:
        pedal.send(CLUTCH, press=CLUTCH)
        pedal.send(CLUTCH, CONFIRM, press=CONFIRM)
    pedal.send(CLUTCH)
    result = connection.frame(request)
    assert bool(result) is tap_first
    assert all(bool(leader.travels) is tap_first for leader in leaders.values())
    if not tap_first:
        pedal.send(CLUTCH)
        assert connection.frame(request) == {}
    connection.close()


@pytest.mark.parametrize('explicit_loss', [False, True])
def test_a_quest_leader_needs_a_fresh_ready_after_the_pedal_loses_tracking(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], explicit_loss: bool
):
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    _until_phase(leader_service, Phase.READY_WAIT)
    _take(leader_service, _buttons())
    if explicit_loss:
        leader_service.take_sample({}, {})
    lost = 0 if explicit_loss else 1
    _take(leader_service, _buttons(presses={Button.B: 1}, losses=lost))
    with pytest.raises(TimeoutError):
        connection.opening.result(timeout=0.05)
    _take(leader_service, _buttons(b=1, presses={Button.B: 2}, losses=lost))
    connection.wait_open()
    assert connection.frame(_leader_frame()) == {}
    connection.close()


def test_a_stale_stereo_pair_cannot_approve_a_request_while_the_mono_camera_updates(
    socket_path: Path, connect: Callable[..., TeleopConnection], monkeypatch: pytest.MonkeyPatch
):
    with _stereo_trial(socket_path, connect) as (service, connection):
        clock = _FakeTime()
        clock.now = time.monotonic()
        monkeypatch.setattr(service_module, 'time', clock)
        camera = keys.EXTERIOR_IMAGE
        pair = np.zeros((720, 1920, 3), np.uint8)
        service.take_stereo(camera, pair, 90.0)
        image = encode_jpeg(np.full((48, 64, 3), 10, np.uint8))
        request = {
            **FRAME_REQUEST,
            camera: image,
            keys.WRIST_IMAGE: image,
            CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json(),
        }
        connection.frame(request)
        first = service.view().button_view
        assert first == service.state().button_view
        clock.sleep(service.FEED_SEC + 0.1)
        press = _buttons(presses={Button.B: 2})
        _take(service, replace(press, press_views=(first,) * len(press.values)))
        assert ANSWER not in connection.frame(request)
        assert service.view().button_view == 0
        service.choose_camera(keys.WRIST_IMAGE)
        assert service.view().button_view == 0
        assert service.view(camera=False).button_view == service.state().button_view
        service.take_stereo(camera, pair, 90.0)
        assert first != service.view().button_view == service.state().button_view
        _take(service, _buttons(presses={Button.B: 3}))
        assert ANSWER in connection.frame(request)


@pytest.mark.parametrize('shown', [None, 0, -1])
def test_a_press_with_no_live_prompt_pauses_a_moving_arm_but_cannot_resume_it(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], shown: int | None
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))

    def press(button: Button, count: int) -> None:
        view = service.state().button_view - 1 if shown == -1 else shown
        sample = _buttons(presses={Button.A: count, Button.B: 1 + (button is Button.B)})
        _take(service, replace(sample, press_views=(view,) * len(sample.values)))

    press(Button.A, 1)
    assert connection.frame(FRAME_REQUEST) == {}, 'A press with no prompt took over'
    _take(service, _buttons(presses={Button.A: 2, Button.B: 1}))
    assert HOLD not in connection.frame(FRAME_REQUEST)
    assert service.state().control
    # Two presses between two frames must not pause and resume.
    press(Button.A, 3)
    press(Button.A, 4)
    assert connection.frame(FRAME_REQUEST)[HOLD] is True
    press(Button.A, 5)
    assert connection.frame(FRAME_REQUEST)[HOLD] is True, 'A press with no prompt resumed the correction'
    press(Button.B, 5)
    assert connection.frame(FRAME_REQUEST)[HOLD] is True, 'A press with no prompt handed back'
    connection.close()


@pytest.mark.parametrize('frontend', [webxr.Frontend.PHONE])
def test_a_phone_pose_press_pauses_while_the_station_does_not_show_the_approval(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(service, socket_path, connect, session_query(takeover=True))
    _take(service, _buttons(presses={Button.A: 1}))
    request = {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    assert HOLD not in connection.frame(request)
    assert service.page_snapshot()[0].button_view == 0
    for count in (2, 3):
        _take(service, _buttons(presses={Button.A: count, Button.B: count}))
        paused = connection.frame(request)
        assert paused[HOLD] is True and ANSWER not in paused
    connection.close()


def test_a_stopped_touch_camera_needs_a_new_image_to_answer(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clock: _SkippingTime
):
    camera = keys.EXTERIOR_IMAGE
    connection = connect(socket_path, session_query(cameras=[camera]))
    trial = _touch_ready(service)
    connection.wait_open()
    request = {
        **FRAME_REQUEST,
        camera: encode_jpeg(np.full((480, 960, 3), 128, np.uint8)),
        CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json(),
    }

    def frame(delivery: int):
        return connection.frame({**request, keys.camera_delivery(camera): delivery})

    assert frame(0) == frame(1) == {}
    image = service.shown_image_count()
    assert service.phone_view().button_view
    clock.skip(service.FEED_SEC + 0.1)
    assert not service.phone_view().button_view
    for count, delivery in ((2, 1), (3, 2)):
        assert not frame(delivery)
        touch = webxr.Touch(trial, image, confirm_image=image)
        _take(service, replace(_buttons(presses={Button.B: count}), touch=touch))
        assert ANSWER not in frame(delivery)
    assert service.phone_view().button_view
    fresh = service.shown_image_count()
    _take(service, replace(_buttons(presses={Button.B: 4}), touch=webxr.Touch(trial, fresh, confirm_image=fresh)))
    assert ANSWER in frame(2)
    connection.close()


@pytest.mark.parametrize('explicit', [False, True])
def test_a_loss_after_ready_before_the_leader_trial_starts_requires_a_fresh_press(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], explicit: bool
):
    connection = connect(socket_path, session_query(takeover=True, arms='BIMANUAL'))
    _until_phase(leader_service, Phase.READY_WAIT)
    _take(leader_service, _buttons())
    # Keep the waiting thread asleep until the service has taken the controller's next sample.
    with leader_service._changed:
        _take(leader_service, _buttons(b=1, presses={Button.B: 1}))
        if explicit:
            leader_service.take_sample({}, {})
        losses = 0 if explicit else 1
        _take(leader_service, _buttons(presses={Button.B: 1}, losses=losses))
    with pytest.raises(TimeoutError):
        connection.opening.result(timeout=0.05)
    _take(leader_service, _buttons(b=1, presses={Button.B: 2}, losses=losses))
    connection.wait_open()
    assert connection.frame(_leader_frame()) == {}
    connection.close()


def test_a_complete_prompt_does_not_offer_handback_across_the_first_leader_frame(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(
        leader_service, socket_path, connect, session_query(takeover=True, arms='BIMANUAL')
    )
    request = _leader_frame()
    assert connection.frame(request) == {}
    initial = leader_service.state()
    assert initial.confirm_tap is None
    _take(leader_service, _buttons(a=1, presses={Button.A: 1, Button.B: 1}))
    b = _buttons(a=1, b=1, presses={Button.A: 1, Button.B: 2})
    stale = replace(b, press_views=(initial.button_view,) * len(b.values))
    _take(leader_service, stale)
    assert connection.frame(request)
    _take(leader_service, replace(stale, values=_buttons(a=1).values))
    assert connection.frame(request), 'The phone offered Complete when B went down'
    assert leader_service.state().confirm_tap is Event.HAND_BACK
    connection.close()


@pytest.mark.parametrize('frontend', [webxr.Frontend.PHONE])
def test_a_phone_pose_press_needs_the_station_to_show_the_request(
    service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection], clock: _SkippingTime
):
    connection = _readied_connection(service, socket_path, connect)
    request = {**FRAME_REQUEST, CONTROL_WAITING_HELP: WaitingHelp(request=APPROVE, n=1).model_dump_json()}
    assert connection.frame(request) == {}
    state, text = service.text_snapshot()
    assert state.needs_window_prompt and APPROVE.reason in text.lines
    bridge = command._Bridge(service)
    sent, views = RecordingEmitter[dict](), RecordingEmitter[np.ndarray]()
    bridge.page_state._bind(sent, clock=SystemClock())
    bridge.view._bind(views, clock=SystemClock())
    for receiver in (bridge.controller_positions, bridge.buttons, bridge.page_input):
        receiver._bind(ManualCommandReceiver())
    next(bridge.run(cast(pimm.SignalReceiver, types.SimpleNamespace(value=False)), SystemClock()))
    ((_, page),) = sent.emitted
    assert page['confirm_tap'] == 'yes' and page['button_view'] == 0
    assert APPROVE.reason not in json.dumps(page)

    def press(count: int, view: int):
        buttons = _buttons(presses={Button.B: count})
        _take(service, replace(buttons, press_views=(view,) * len(buttons.values)))

    press(2, state.button_view)
    assert ANSWER not in connection.frame(request)
    service.report_window_prompt(state.button_view)
    assert service.page_snapshot()[0].button_view == state.button_view
    clock.skip(service.WINDOW_PROMPT_NS / 1e9)
    press(3, state.button_view)
    assert ANSWER not in connection.frame(request)
    assert service.page_snapshot()[0].button_view == 0
    old = service.state().button_view
    service.report_window_prompt(old)
    request[CONTROL_WAITING_HELP] = WaitingHelp(request=APPROVE, n=2).model_dump_json()
    assert ANSWER not in connection.frame(request)
    assert service.page_snapshot()[0].button_view == 0
    press(4, old)
    assert ANSWER not in connection.frame(request)
    service.report_window_prompt(service.state().button_view)
    press(5, service.page_snapshot()[0].button_view)
    assert AnswerPress.model_validate(connection.frame(request)[ANSWER]).n == 2
    connection.close()


def test_the_leader_countdown_shows_handback_if_the_operator_already_took_over(
    leader_service: TeleopService, socket_path: Path, connect: Callable[..., TeleopConnection]
):
    connection = _readied_connection(
        leader_service, socket_path, connect, session_query(takeover=True, arms='BIMANUAL')
    )
    request = _leader_frame()
    connection.frame(request)
    _take(leader_service, _buttons(a=1))
    assert connection.frame(request)
    _take(leader_service, _buttons(presses={Button.A: 1}))
    assert connection.frame(request)
    _press_space(leader_service)
    assert leader_service.state().confirm_tap is Event.HAND_BACK
    lines = ' '.join(line.text if isinstance(line, Badge) else line for line in leader_service.view_text().lines)
    assert 'hands off' in lines and 'cancel' in lines and 'hand back' in lines
    connection.close()
