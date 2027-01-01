import dataclasses
import hashlib
import http.server
import json
import logging
import math
import pathlib
import re
import socket
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from positronic_model_server import keys as offboard_keys
from positronic_model_server import protocol, serialization, spec, websocket_wire
from positronic_wire import grpc, registry, websocket, wire

from pimm.time import Time
from positronic import keys, telemetry, telemetry_keys
from positronic.cfg import codecs
from positronic.cfg import codecs as cfg_codecs
from positronic.drivers.roboarm import keys as roboarm_keys
from positronic.drivers.roboarm.command import CartesianPosition
from positronic.drivers.roboarm.models import (
    EE_LINK,
    FRANKA_HAND_FRAME,
    GRIPPER_SITE,
    EEFrame,
    bundled_franka_model,
    ee_frames_entry,
)
from positronic.eval import InferenceCharge
from positronic.eval import keys as eval_keys
from positronic.geom import Rotation, Transform3D
from positronic.gui.station import Outcome, Phase
from positronic.gui.video_stream import AnnexBDecoder
from positronic.gui.web import EndBody
from positronic.offboard import protocol as legacy_protocol
from positronic.offboard.client import (
    CANCEL_POLL_S,
    DEFAULT_CONNECT_DEADLINE,
    DEFAULT_INFER_TIMEOUT,
    DEFAULT_OPEN_TIMEOUT,
    DEFAULT_UNRESOLVED_HOST_DEADLINE,
    DOWNLINK_MS,
    LIVE_FRAME_TIMEOUT_S,
    RECV_MS,
    SEND_MS,
    STATUS_UPDATE_TIMEOUT_S,
    UPLINK_MS,
    ConnectRetries,
    InferenceClient,
    InferenceSession,
    Reply,
    SessionOpeningCancelled,
    server_compute_ms,
)
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import keys as policy_keys
from positronic.policy.base import Capabilities, Obs, Policy, PolicyEnd, Step, prepare
from positronic.policy.codecs import (
    ChangeEEFrame,
    ChangesOnly,
    Codec,
    EncodeDepth,
    EncodeVideo,
    EndCommand,
    Metadata,
    PackFields,
    PolicyCommandError,
    ResizeMode,
    SelectObservationFields,
    TransformImages,
)
from positronic.policy.episode_log import EpisodeLog
from positronic.policy.executor import ExecutionRuntime, Executor, WaitStatus, _WorkerAnswer
from positronic.policy.keys import ACTION_FPS, OBS, CallLog
from positronic.policy.needs import Needs, UnmetNeeds, needs_entry
from positronic.policy.processors import (
    ChunkedSchedule,
    ConstantDuration,
    EndOnField,
    HoldLatestCommands,
    InferenceSchedule,
    Periodic,
    RequestTiming,
    TrajectoryMerge,
    TrajectoryPlayer,
)
from positronic.policy.remote import RemotePolicy, prepare_obs, request_digest, round_trip
from positronic.policy.sequential import Sequential
from positronic.policy.spec import from_spec
from positronic.policy.tests.fakes import start_policy
from positronic.policy.tests.test_harness import run_robot_rollout
from positronic.tests.testing_inference import post, read_status, run_attended, wait
from positronic.utils import flatten_dict
from positronic.utils.opening import cancel_opening_if, opening_cancellation

CHUNKED_STACK = {'local_stack': {'name': 'chunked_schedule', 'version': 2, 'args': {'fps': 10}}}


class _FakeWire(wire.ClientWire[wire.HostPortAddress]):
    """A client wire that answers each dial from ``outcomes``: a connection to return, or a refusal to raise."""

    NAME = 'fake'
    ADDRESS = wire.HostPortAddress

    def __init__(self, *outcomes: wire.ClientConnection | wire.ConnectRefused):
        self._outcomes = list(outcomes)
        self.dials: list[tuple[wire.HostPortAddress, Mapping[str, str] | None, float]] = []

    def session_url(self, address: wire.HostPortAddress) -> str:
        query = f'?{address.query}' if address.query else ''
        return f'fake://{wire.netloc(address, 0)}{address.path}{query}'

    def probe(
        self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, open_timeout: float
    ) -> wire.Refusal | None:
        return None

    def keepalive(self, address, headers, timeout) -> int | None:
        raise wire.KeepaliveUnsupported('this wire answers sessions alone')

    def dial(self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, open_timeout: float):
        self.dials.append((address, headers, open_timeout))
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, wire.ConnectRefused):
            raise outcome
        return outcome


class _SlowWire(_FakeWire):
    """A wire to a server that answers each dial after a delay on ``clock``, from ``answers``: (delay, outcome).

    A dial whose open timeout ends first is refused as silent, as a dial to a server that answers nothing is.
    """

    def __init__(self, clock, *answers: tuple[float, wire.ClientConnection | wire.ConnectRefused | None]):
        super().__init__()
        self._clock = clock
        self._answers = list(answers)

    def dial(self, address: wire.HostPortAddress, headers: Mapping[str, str] | None, open_timeout: float):
        self.dials.append((address, headers, open_timeout))
        delay, outcome = self._answers.pop(0)
        if not self._clock.answer(delay, open_timeout):
            raise wire.ConnectRefused(wire.Refusal.SILENT, 'no answer within the open timeout')
        if isinstance(outcome, wire.ConnectRefused):
            raise outcome
        assert outcome is not None
        return outcome


# A delay no timeout of these tests outlasts: a server that never answers.
_NEVER = math.inf


def _address(host: str, port: int, query: str = '') -> wire.HostPortAddress:
    """Where a network wire opens a session."""
    return wire.HostPortAddress(host, port, wire.SESSION_PATH, query)


_ADDRESS = wire.HostPortAddress('localhost', 8000, wire.SESSION_PATH, '')


def _mock_session(metadata=None):
    session = MagicMock()
    session.metadata = metadata or {}
    session.sent_alone = None
    session.max_in_flight = 1
    session.infer.return_value = {'action': 'test'}
    session.infer_reply.side_effect = lambda obs: Reply(session.infer(obs), b'answer')
    session.serialise.side_effect = legacy_protocol.serialise
    session.served_timing = {}
    session.wire_timing = {SEND_MS: 1.0, RECV_MS: 2.0}
    return session


def _mock_remote_policy(metadata=None, infer_return=None):
    """A RemotePolicy whose wire client is mocked out; returns (policy, mock_session)."""
    mock_session = _mock_session(metadata)
    if infer_return is not None:
        mock_session.infer.return_value = infer_return
    policy = RemotePolicy('websocket', _address('localhost', 0))
    policy._client = MagicMock()
    policy._client.new_session.return_value = mock_session
    return policy, mock_session


def _make_image(h, w):
    return np.zeros((h, w, 3), dtype=np.uint8)


class TestPrepareObs:
    """The border's own settings. Image geometry is the declared stack's business (see TransformImages)."""

    def test_images_pass_through_untouched_by_default(self):
        obs = {'cam': _make_image(480, 640), 'state': np.array([1.0])}
        prepared = prepare_obs(obs, compress_images=False)
        assert prepared.keys() == obs.keys()
        assert all(prepared[key] is value for key, value in obs.items())

    def test_compression_reaches_nested_images(self):
        result = prepare_obs(
            {
                'cam': _make_image(48, 64),
                'video': {'wrist': _make_image(48, 64)},
                'state': np.array([1.0, 2.0]),
                keys.TASK: 'pick cube',
            },
            compress_images=True,
        )
        assert isinstance(result['cam'], dict)
        assert isinstance(result['video']['wrist'], dict)
        np.testing.assert_array_equal(result['state'], np.array([1.0, 2.0]))
        assert result[keys.TASK] == 'pick cube'


class TestInferenceClientHeaders:
    def test_default_headers_empty(self):
        assert InferenceClient(websocket.WebsocketClientWire(), _ADDRESS).headers is None

    def test_headers_stored_and_copied(self):
        headers = {'Modal-Key': 'k', 'Modal-Secret': 's'}
        client = InferenceClient(websocket.WebsocketClientWire(), _ADDRESS, headers=headers)
        assert client.headers == headers
        # Defensive copy — mutating the caller's dict must not affect the client.
        headers['Modal-Key'] = 'mutated'
        assert client.headers is not None and client.headers['Modal-Key'] == 'k'

    def test_new_session_dials_with_the_headers(self):
        headers = {'Modal-Key': 'k', 'Modal-Secret': 's'}
        conn = MagicMock()
        fake = _FakeWire(conn)
        with patch('positronic.offboard.client.InferenceSession') as mock_session_cls:
            InferenceClient(fake, _ADDRESS, headers=headers).new_session()

        assert fake.dials == [(_ADDRESS, headers, DEFAULT_OPEN_TIMEOUT)]
        assert mock_session_cls.call_args.args[0] is conn
        assert mock_session_cls.call_args.kwargs['infer_timeout'] == DEFAULT_INFER_TIMEOUT

    def test_new_session_without_headers_dials_with_none(self):
        fake = _FakeWire(MagicMock())
        with patch('positronic.offboard.client.InferenceSession'):
            InferenceClient(fake, _ADDRESS).new_session()

        assert fake.dials == [(_ADDRESS, None, DEFAULT_OPEN_TIMEOUT)]


def test_every_session_dials_the_same_address():
    address = wire.HostPortAddress('localhost', 8000, wire.SESSION_PATH, 'fps=10')
    fake = _FakeWire(MagicMock(), MagicMock())
    with patch('positronic.offboard.client.InferenceSession'):
        client = InferenceClient(fake, address)
        client.new_session()
        client.new_session()

    assert [dialed for dialed, _headers, _timeout in fake.dials] == [address, address]
    assert client.session_url == 'fake://localhost:8000/api/v1/session?fps=10'


def _refused(refusal: wire.Refusal) -> wire.ConnectRefused:
    return wire.ConnectRefused(refusal, 'refused')


class TestNewSessionRetriesRefusedConnects:
    """Which refusals are a backend still coming up, and which are the endpoint saying no."""

    @pytest.mark.usefixtures('fake_clock')
    def test_a_forbidden_refusal_retries_and_the_session_that_follows_is_returned(self):
        fake = _FakeWire(_refused(wire.Refusal.FORBIDDEN), MagicMock())
        with patch('positronic.offboard.client.InferenceSession') as mock_session_cls:
            session = InferenceClient(fake, _ADDRESS).new_session()

        assert len(fake.dials) == 2
        assert session is mock_session_cls.return_value

    @pytest.mark.usefixtures('fake_clock')
    def test_a_forbidden_refusal_gives_up_once_its_attempts_are_spent(self):
        fake = _FakeWire(*[_refused(wire.Refusal.FORBIDDEN)] * (ConnectRetries.MAX_FORBIDDEN_ATTEMPTS + 5))
        with patch('positronic.offboard.client.InferenceSession'), pytest.raises(wire.ConnectRefused):
            InferenceClient(fake, _ADDRESS).new_session()

        assert len(fake.dials) == ConnectRetries.MAX_FORBIDDEN_ATTEMPTS

    @pytest.mark.usefixtures('fake_clock')
    def test_a_final_refusal_is_raised_at_once(self):
        fake = _FakeWire(_refused(wire.Refusal.FINAL))
        with patch('positronic.offboard.client.InferenceSession'), pytest.raises(wire.ConnectRefused) as refused:
            InferenceClient(fake, _ADDRESS).new_session()

        assert len(fake.dials) == 1
        assert refused.value.refusal is wire.Refusal.FINAL

    @pytest.mark.usefixtures('fake_clock')
    @pytest.mark.parametrize('refusal', [wire.Refusal.COLD, wire.Refusal.SILENT])
    def test_a_server_not_up_yet_retries_to_the_deadline(self, refusal):
        fake = _FakeWire(_refused(refusal))
        with (
            patch('positronic.offboard.client.InferenceSession'),
            pytest.raises(TimeoutError, match='fake://localhost:8000'),
        ):
            InferenceClient(fake, _ADDRESS, connect_deadline=0.0).new_session()

        assert len(fake.dials) == 1

    @pytest.mark.usefixtures('fake_clock')
    def test_each_session_opens_on_a_full_budget(self):
        """A client that spent forbidden refusals opening one session still gets all of them for the next."""
        one_session = [_refused(wire.Refusal.FORBIDDEN)] * (ConnectRetries.MAX_FORBIDDEN_ATTEMPTS - 1) + [MagicMock()]
        fake = _FakeWire(*one_session * 2)
        with patch('positronic.offboard.client.InferenceSession'):
            client = InferenceClient(fake, _ADDRESS)
            client.new_session()
            client.new_session()

        assert len(fake.dials) == 2 * len(one_session)

    @pytest.mark.usefixtures('fake_clock')
    def test_no_attempt_begins_past_the_connect_deadline(self):
        """An attempt that begins past the deadline runs a whole `open_timeout`, which the caller never granted."""
        deadline = 1.0
        fake = _FakeWire(*[_refused(wire.Refusal.COLD)] * 5)

        with patch('positronic.offboard.client.InferenceSession'), pytest.raises(TimeoutError):
            InferenceClient(fake, _ADDRESS, connect_deadline=deadline).new_session()

        assert len(fake.dials) == 1, f'the loop dialled {len(fake.dials)} times inside a {deadline}s deadline'

    @pytest.mark.usefixtures('fake_clock')
    def test_a_wait_that_leaves_budget_still_retries(self):
        deadline = 3.0
        fake = _FakeWire(*[_refused(wire.Refusal.COLD)] * 5)

        with patch('positronic.offboard.client.InferenceSession'), pytest.raises(TimeoutError):
            InferenceClient(fake, _ADDRESS, connect_deadline=deadline).new_session()

        assert len(fake.dials) == 2, f'a {deadline}s deadline took {len(fake.dials)} attempt(s)'

    def test_a_connect_backoff_does_not_sleep_past_the_deadline(self, fake_clock):
        deadline = 0.5
        fake = _FakeWire(*[_refused(wire.Refusal.COLD)] * 5)

        with patch('positronic.offboard.client.InferenceSession'), pytest.raises(TimeoutError):
            InferenceClient(fake, _ADDRESS, connect_deadline=deadline).new_session()

        assert fake_clock.now == deadline, f'a {deadline}s connect deadline gave up at {fake_clock.now}s'

    def test_the_first_dial_waits_no_longer_than_the_connect_deadline(self, fake_clock):
        fake = _SlowWire(fake_clock, *[(_NEVER, None)] * 5)
        with pytest.raises(TimeoutError):
            InferenceClient(fake, _ADDRESS, open_timeout=5.0, connect_deadline=2.0).new_session()

        assert fake_clock.now <= 2.0

    def test_the_default_deadline_keeps_the_whole_open_timeout_and_status_wait(self, fake_clock):
        """The server answers the dial and sends Ready each just inside the default waits, and the session opens."""
        slow = fake_clock.connection((STATUS_UPDATE_TIMEOUT_S - 1.0, _ready('slow')))
        fake = _SlowWire(fake_clock, (DEFAULT_OPEN_TIMEOUT - 1.0, slow))

        assert InferenceClient(fake, _ADDRESS).new_session().session_id == 'slow'
        assert fake_clock.now == DEFAULT_OPEN_TIMEOUT + STATUS_UPDATE_TIMEOUT_S - 2.0

    def test_a_retry_dials_with_no_more_than_the_time_left_to_connect(self, fake_clock):
        """The first dial is refused after 40 s, and every retry dials a server that never answers."""
        fake = _SlowWire(fake_clock, (40.0, _refused(wire.Refusal.COLD)), *[(_NEVER, None)] * 5)
        with pytest.raises(TimeoutError):
            InferenceClient(fake, _ADDRESS, open_timeout=900.0, connect_deadline=60.0).new_session()

        assert fake_clock.now <= 60.0


class TestAHostNameThatDoesNotResolve:
    """A resolver with no answer for the host name gets a limit of its own on the retries, not the deadline."""

    def test_a_name_that_never_resolves_fails_at_the_limit_not_at_the_deadline(self, fake_clock):
        fake = _SlowWire(fake_clock, *[(0.0, _refused(wire.Refusal.UNRESOLVED))] * 40)
        with pytest.raises(wire.ConnectRefused) as refused:
            InferenceClient(fake, _ADDRESS).new_session()

        assert refused.value.refusal is wire.Refusal.UNRESOLVED
        assert fake_clock.now == DEFAULT_UNRESOLVED_HOST_DEADLINE < DEFAULT_CONNECT_DEADLINE

    def test_a_name_that_resolves_inside_the_limit_still_connects(self, fake_clock):
        """The name resolves on the attempt at 271 s, the last one before the limit, and the server answers."""
        refusals = [(0.0, _refused(wire.Refusal.UNRESOLVED))] * 13
        fake = _SlowWire(fake_clock, *refusals, (0.0, fake_clock.connection((0.0, _ready('resolved')))))

        assert InferenceClient(fake, _ADDRESS).new_session().session_id == 'resolved'
        assert fake_clock.now == 271.0

    def test_a_name_that_resolved_between_failures_starts_a_new_limit(self, fake_clock):
        """The name resolves at 241 s to a server still starting, and stops resolving again at 271 s."""
        answers = [(0.0, _refused(wire.Refusal.UNRESOLVED))] * 12 + [(0.0, _refused(wire.Refusal.COLD))]
        answers += [(0.0, _refused(wire.Refusal.UNRESOLVED))] * 40
        fake = _SlowWire(fake_clock, *answers)
        with pytest.raises(wire.ConnectRefused):
            InferenceClient(fake, _ADDRESS).new_session()

        assert fake_clock.now == 271.0 + DEFAULT_UNRESOLVED_HOST_DEADLINE

    def test_a_websocket_dial_to_a_name_that_never_resolves_names_the_host(self, fake_clock, monkeypatch):
        def no_answer_yet(*_args, **_kwargs):
            raise socket.gaierror(socket.EAI_AGAIN, 'Temporary failure in name resolution')

        monkeypatch.setattr(websocket, 'connect', no_answer_yet)
        address = _address('policy.example', 8000)
        with pytest.raises(wire.ConnectRefused, match='policy.example') as refused:
            InferenceClient(websocket.WebsocketClientWire(), address).new_session()

        assert refused.value.refusal is wire.Refusal.UNRESOLVED
        assert fake_clock.now == DEFAULT_UNRESOLVED_HOST_DEADLINE

    def test_a_remote_policy_retries_a_name_for_the_limit_it_was_given(self, fake_clock, monkeypatch):
        """Attempts at 0, 1, 3, 7, 15 and 31 s are refused, and the pause after the last ends at the 60 s limit."""

        def no_answer_yet(*_args, **_kwargs):
            raise socket.gaierror(socket.EAI_AGAIN, 'Temporary failure in name resolution')

        monkeypatch.setattr(websocket, 'connect', no_answer_yet)
        policy = RemotePolicy('websocket', _address('policy.example', 8000), unresolved_host_deadline=60.0)
        runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
        with pytest.raises(wire.ConnectRefused) as refused:
            start_policy(runtime, policy)

        assert refused.value.refusal is wire.Refusal.UNRESOLVED
        assert fake_clock.now == 60.0


class TestACancelledSessionOpening:
    """A caller that gives up on a server ends the opening's retries, in place of waiting out the deadline."""

    def test_a_cancel_before_the_opening_dials_nothing(self):
        fake = _FakeWire(MagicMock())
        with patch('positronic.offboard.client.InferenceSession'), pytest.raises(SessionOpeningCancelled):
            InferenceClient(fake, _ADDRESS).new_session(cancelled=lambda: True)

        assert fake.dials == []

    @pytest.mark.parametrize('deadline', [2.05, 3.0])
    def test_discard_during_a_successful_retry_closes_the_connection_by_the_opening_deadline(
        self, fake_clock, deadline
    ):
        refused = _refused(wire.Refusal.COLD)
        conn = fake_clock.connection((1.0, _ready('retry')), (_NEVER, b''))
        fake = _FakeWire(refused, conn)

        def slow_close(timeout=None):
            fake_clock.answer(10.0, timeout)
            return 'closed'

        with patch.object(conn, 'close', side_effect=slow_close) as close:
            with pytest.raises(SessionOpeningCancelled) as discarded, cancel_opening_if(lambda: fake_clock.now >= 1.5):
                InferenceClient(fake, _ADDRESS, connect_deadline=deadline).new_session()
        assert discarded.value.__cause__ is refused
        assert str(refused) in str(discarded.value)
        close.assert_called_once()
        assert fake_clock.now <= min(deadline, 2.0 + CANCEL_POLL_S)

    def test_a_transport_close_error_does_not_replace_the_discard(self, fake_clock, caplog):
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'discarded', protocol.END_SESSION: True})
        conn = fake_clock.connection((1.0, _ready('discarded')), (0.0, end_ack))
        with patch.object(conn, 'close', side_effect=OSError('wire close failed')):
            with pytest.raises(SessionOpeningCancelled), cancel_opening_if(lambda: fake_clock.now > 0):
                InferenceClient(_FakeWire(conn), _ADDRESS).new_session()
        assert 'wire close failed' in caplog.text

    def test_a_failed_discard_check_after_ready_is_not_retried(self, fake_clock):
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'first', protocol.END_SESSION: True})
        conn = fake_clock.connection((1.0, _ready('first')), (0.0, end_ack))
        fake = _FakeWire(conn, fake_clock.connection((0.0, _ready('second'))))

        def cancelled():
            if fake_clock.now >= 1.0:
                raise TimeoutError('discard signal timed out')
            return False

        with (
            patch.object(conn, 'close', wraps=conn.close) as close,
            pytest.raises(TimeoutError, match='discard signal'),
        ):
            InferenceClient(fake, _ADDRESS).new_session(cancelled)
        close.assert_called_once()
        assert len(fake.dials) == 1

    @pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
    def test_a_ready_server_acknowledges_the_discard_before_the_caller_returns(self, fake_clock, version):
        end = {protocol.SESSION_ID: 'ready', protocol.END_SESSION: True}
        ack_s = CANCEL_POLL_S / 2
        conn = fake_clock.connection((1.0, _ready('ready', version=version)), (ack_s, legacy_protocol.serialise(end)))
        with patch.object(conn, 'send', wraps=conn.send) as send, pytest.raises(SessionOpeningCancelled):
            InferenceClient(_FakeWire(conn), _ADDRESS).new_session(lambda: fake_clock.now >= 1.0)
        assert legacy_protocol.deserialise(send.call_args.args[0]) == end
        assert fake_clock.now == 1.0 + ack_s

    def test_unexpected_discard_cleanup_failure_reaches_the_caller(self, fake_clock):
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'ready', protocol.END_SESSION: True})
        conn = fake_clock.connection((1.0, _ready('ready')), (0.0, end_ack))
        with (
            patch.object(conn, 'close', side_effect=TypeError('bad close')),
            pytest.raises(TypeError, match='bad close'),
        ):
            InferenceClient(_FakeWire(conn), _ADDRESS).new_session(lambda: fake_clock.now >= 1.0)

    def test_failed_cleanup_after_handshake_failure_stops_retries(self, fake_clock):
        conn = fake_clock.connection((0.0, TimeoutError('handshake timed out')))
        fake = _FakeWire(conn, fake_clock.connection((0.0, _ready('second'))))
        with (
            patch.object(conn, 'close', side_effect=TimeoutError('close timed out')),
            pytest.raises(RuntimeError, match='close') as failure,
        ):
            InferenceClient(fake, _ADDRESS).new_session()
        assert isinstance(failure.value.__cause__, TimeoutError)
        assert len(fake.dials) == 1

    def test_a_cancel_ends_the_pause_it_comes_in_and_no_attempt_follows(self, fake_clock):
        """Attempts at 0, 1 and 3 s are refused; the cancel comes in the 4 s pause after the third."""
        fake = _SlowWire(fake_clock, *[(0.0, _refused(wire.Refusal.SILENT))] * 10)
        cancel_at = 5.05
        with pytest.raises(SessionOpeningCancelled) as cancelled:
            InferenceClient(fake, _ADDRESS).new_session(cancelled=lambda: fake_clock.now >= cancel_at)

        assert len(fake.dials) == 3
        assert cancel_at <= fake_clock.now <= cancel_at + CANCEL_POLL_S
        assert isinstance(cancelled.value.__cause__, wire.ConnectRefused)

    def test_the_cancel_names_the_session_url_once_and_the_last_refusal(self, fake_clock):
        fake = _SlowWire(fake_clock, (0.0, wire.ConnectRefused(wire.Refusal.SILENT, 'nothing answered')))
        with pytest.raises(SessionOpeningCancelled) as cancelled:
            InferenceClient(fake, _ADDRESS).new_session(cancelled=lambda: fake_clock.now > 0)

        assert 'nothing answered' in str(cancelled.value)
        assert str(cancelled.value).count('fake://localhost:8000') == 1

    def test_a_discard_observed_once_during_backoff_stops_the_retry(self, fake_clock):
        refused = _refused(wire.Refusal.COLD)
        fake = _FakeWire(refused, fake_clock.connection((0.0, _ready('replacement'))))
        discard_reads = iter([True])

        def discarded_after_first_dial():
            return bool(fake.dials) and next(discard_reads, False)

        with pytest.raises(SessionOpeningCancelled) as discarded:
            InferenceClient(fake, _ADDRESS).new_session(discarded_after_first_dial)
        assert discarded.value.__cause__ is refused
        assert len(fake.dials) == 1

    @pytest.mark.usefixtures('fake_clock')
    def test_an_opening_whose_cancel_never_comes_opens_its_session(self):
        fake = _FakeWire(_refused(wire.Refusal.SILENT), MagicMock())
        with patch('positronic.offboard.client.InferenceSession') as mock_session_cls:
            session = InferenceClient(fake, _ADDRESS).new_session(cancelled=lambda: False)

        assert session is mock_session_cls.return_value

    def test_a_rollout_uses_its_recording_discard_signal(self):
        fake = _FakeWire()
        with cancel_opening_if(lambda: True):
            with pytest.raises(SessionOpeningCancelled):
                InferenceClient(fake, _ADDRESS).new_session(cancelled=lambda: False)
        assert fake.dials == []

    def test_a_cancel_ends_a_remote_run_whose_session_is_still_opening(self, never_accepting_port):
        """The first dial runs out its open timeout; the cancel then ends the 1 s pause after it."""
        policy = RemotePolicy('websocket', _address('localhost', never_accepting_port), open_timeout=0.2)
        asked = []

        def cancelled() -> bool:
            asked.append(True)
            return len(asked) > 1

        started = time.monotonic()
        with closing(Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)) as runtime:
            with pytest.raises(SessionOpeningCancelled), cancel_opening_if(cancelled):
                start_policy(runtime, policy)

        assert time.monotonic() - started < 1.0
        assert opening_cancellation() is None


def _ready(
    session_id: str,
    meta: dict | None = None,
    *,
    version: protocol.ProtocolVersion = protocol.ProtocolVersion.V2,
    max_in_flight: int | None = None,
) -> bytes:
    return legacy_protocol.serialise({
        protocol.STATUS: protocol.ServerStatus.READY,
        protocol.PROTOCOL_VERSION: version.value,
        protocol.META: meta if meta is not None else {'model_name': 'test'},
        protocol.SESSION_ID: session_id,
        **({protocol.MAX_IN_FLIGHT: max_in_flight} if max_in_flight is not None else {}),
    })


def _answer(result) -> bytes:
    return legacy_protocol.serialise({protocol.RESULT: result})


def _connection(*received: bytes | Exception) -> MagicMock:
    """A connection whose ``recv`` returns or raises each of ``received`` in turn."""
    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = list(received)
    return conn


def _observations_sent(conn: MagicMock) -> list:
    return [
        request[protocol.OBSERVATION]
        for request in (legacy_protocol.deserialise(call.args[0]) for call in conn.send.call_args_list)
        if protocol.OBSERVATION in request
    ]


@pytest.mark.parametrize('version', list(protocol.ProtocolVersion))
@pytest.mark.parametrize('limit', [None, 1, 20])
def test_session_reads_capacity_separately_from_metadata(version, limit):
    conn = _connection(_ready('test', version=version, max_in_flight=limit))
    session = InferenceClient(_FakeWire(conn), _ADDRESS).new_session()
    assert session.max_in_flight == (1 if limit is None else limit)
    assert protocol.MAX_IN_FLIGHT not in session.metadata


def test_oversized_arguments_fail_before_dial(monkeypatch):
    monkeypatch.setattr(wire, 'MAX_MESSAGE_BYTES', 32)
    transport = _FakeWire()
    with pytest.raises(ValueError, match='32-byte message limit'):
        InferenceClient(transport, _ADDRESS).new_session(args=(bytes(32),))
    assert not transport.dials


def test_custom_headers_cannot_request_an_argument_frame():
    client = InferenceClient(_FakeWire(), _ADDRESS, headers={wire.SESSION_ARGUMENTS_HEADER.title(): '1'})
    with pytest.raises(ValueError, match='reserved for session arguments'):
        client.new_session()


def test_an_older_server_receives_no_arguments_as_an_observation():
    conn = _connection(_ready('older'))
    conn.response_headers.return_value = {}
    with pytest.raises(RuntimeError, match='does not support session arguments'):
        InferenceClient(_FakeWire(conn), _ADDRESS).new_session(args=('pick',))
    conn.send.assert_not_called()
    conn.close.assert_called_once()


def test_a_refusal_that_ends_the_call_during_the_argument_send_is_reported_not_retried():
    refusal = legacy_protocol.serialise({
        protocol.STATUS: protocol.ServerStatus.ERROR,
        protocol.ERROR: "Unknown session parameters: ['unknown']",
    })
    conn = _connection(refusal, wire.PeerDisconnected('the server ended the call'))
    conn.response_headers.return_value = {wire.SESSION_ARGUMENTS_HEADER: wire.SESSION_ARGUMENTS_VALUE}
    conn.send.side_effect = wire.PeerDisconnected('the server ended the call before the write receipt')
    transport = _FakeWire(conn)
    with pytest.raises(RuntimeError, match='Unknown session parameters'):
        InferenceClient(transport, _ADDRESS).new_session(args=('pick',))
    assert len(transport.dials) == 1
    conn.close.assert_called_once()


def test_a_server_lost_during_the_argument_send_is_retried():
    lost = _connection(wire.PeerDisconnected('the server ended the call'))
    reopened = _connection(_ready('second', version=protocol.ProtocolVersion.V3))
    for conn in (lost, reopened):
        conn.response_headers.return_value = {wire.SESSION_ARGUMENTS_HEADER: wire.SESSION_ARGUMENTS_VALUE}
    lost.send.side_effect = wire.PeerDisconnected('the server ended the call before the write receipt')
    transport = _FakeWire(lost, reopened)
    with patch.object(wire, 'retry_pauses', return_value=iter([0.0] * 5)):
        session = InferenceClient(transport, _ADDRESS).new_session(args=('pick',))
    assert session.session_id == 'second'
    assert len(transport.dials) == 2


def test_replacement_session_receives_the_original_arguments():
    dropped = _connection(_ready('first', version=protocol.ProtocolVersion.V3), wire.PeerDisconnected('gone'))
    reopened = _connection(_ready('second', version=protocol.ProtocolVersion.V3), _answer('ok'))
    for conn in (dropped, reopened):
        conn.response_headers.return_value = {wire.SESSION_ARGUMENTS_HEADER: wire.SESSION_ARGUMENTS_VALUE}
    target = [1]
    session = InferenceClient(_FakeWire(dropped, reopened), _ADDRESS).new_session(args=(target,))
    target.append(2)
    assert session.infer({}) == 'ok'
    for conn in (dropped, reopened):
        assert legacy_protocol.deserialise(conn.send.call_args_list[0].args[0]) == {
            protocol.ARGS: [[1]],
            protocol.KWARGS: {},
        }


class TestTheInferTimeoutCoversTheSend:
    """A peer that stops reading stalls a write. The infer timeout counts from before the write."""

    def test_a_send_that_never_ends_fails_the_inference_at_the_infer_timeout(self, fake_clock):
        conn = fake_clock.connection((0.0, _ready('stalled')), send_s=_NEVER)
        session = InferenceClient(_FakeWire(conn), _ADDRESS, infer_timeout=15.0).new_session()
        sent_at = fake_clock.now
        with pytest.raises(TimeoutError, match='No inference response within 15.0s'):
            session.infer({})
        assert fake_clock.now - sent_at == 15.0

    def test_a_slow_send_leaves_the_answer_only_the_rest_of_the_infer_timeout(self, fake_clock):
        conn = fake_clock.connection((0.0, _ready('slow')), (6.0, _answer(None)), send_s=10.0)
        session = InferenceClient(_FakeWire(conn), _ADDRESS, infer_timeout=15.0).new_session()
        sent_at = fake_clock.now
        with pytest.raises(TimeoutError):
            session.infer({})
        assert fake_clock.now - sent_at == 15.0

    def test_a_send_and_an_answer_inside_the_infer_timeout_return_the_answer(self, fake_clock):
        conn = fake_clock.connection((0.0, _ready('quick')), (4.0, _answer([{'action': [1]}])), send_s=10.0)
        session = InferenceClient(_FakeWire(conn), _ADDRESS, infer_timeout=15.0).new_session()
        assert session.infer({}) == [{'action': [1]}]

    @pytest.mark.parametrize('send_s', [10.0, _NEVER], ids=['slow', 'never-ends'])
    def test_the_end_of_session_send_and_its_acknowledgement_share_the_infer_timeout(self, fake_clock, send_s):
        end = legacy_protocol.serialise({protocol.SESSION_ID: 'slow-end', protocol.END_SESSION: True})
        conn = fake_clock.connection((0.0, _ready('slow-end')), (6.0, end), send_s=send_s)
        session = InferenceClient(_FakeWire(conn), _ADDRESS, infer_timeout=15.0).new_session()
        closing_at = fake_clock.now
        with pytest.raises(TimeoutError):
            session.close()
        assert fake_clock.now - closing_at == 15.0


class TestADroppedConnectionReconnects:
    """A connection that drops before the server's first answer opens a new session and sends the observation
    again. A new session holds no state, so this is safe only while the dropped one had answered nothing."""

    def test_close_during_reconnect_releases_the_replacement_session(self):
        reconnecting, finish_reconnect = threading.Event(), threading.Event()
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'second', protocol.END_SESSION: True})
        replies = iter([_ready('second'), end_ack])

        def recv(timeout=None):
            reconnecting.set()
            assert finish_reconnect.wait(3)
            return next(replies)

        dropped = _connection(_ready('first'), wire.PeerDisconnected('dropped'))
        reopened = _connection()
        reopened.recv.side_effect = recv
        session = InferenceClient(_FakeWire(dropped, reopened), _ADDRESS).new_session()
        with ThreadPoolExecutor() as pool:
            answer = pool.submit(session.infer, {'image': 'test'})
            try:
                assert reconnecting.wait(3)
                session.close()
            finally:
                finish_reconnect.set()
            with pytest.raises(RuntimeError, match='session is closing'):
                answer.result(timeout=3)

        assert _observations_sent(reopened) == []
        assert legacy_protocol.deserialise(reopened.send.call_args.args[0]) == {
            protocol.SESSION_ID: 'second',
            protocol.END_SESSION: True,
        }
        reopened.close.assert_called_once()

    def test_late_inference_does_not_interrupt_the_end_session_acknowledgement(self):
        ending, acknowledge = threading.Event(), threading.Event()
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'first', protocol.END_SESSION: True})
        conn = _connection(_ready('first'), _answer(None))
        session = InferenceClient(_FakeWire(conn), _ADDRESS).new_session()
        session.infer({})

        def recv(timeout=None):
            ending.set()
            assert acknowledge.wait(3)
            conn.close.assert_not_called()
            return end_ack

        conn.recv.side_effect = recv
        with ThreadPoolExecutor() as pool:
            closing = pool.submit(session.close)
            try:
                assert ending.wait(3)
                with pytest.raises(RuntimeError, match='session is closing'):
                    session.infer({})
            finally:
                acknowledge.set()
            closing.result(timeout=3)
        conn.close.assert_called_once()

    def test_a_drop_before_the_first_answer_sends_the_observation_on_a_new_session(self):
        dropped = _connection(_ready('first'), wire.PeerDisconnected('dropped'))
        reopened = _connection(_ready('second'), _answer({'action_data': [1, 2, 3]}))
        session = InferenceClient(_FakeWire(dropped, reopened), _ADDRESS).new_session()

        assert session.infer({'image': 'test'}) == {'action_data': [1, 2, 3]}

        dropped.close.assert_called_once()
        assert _observations_sent(reopened) == [{'image': 'test'}]
        assert legacy_protocol.deserialise(reopened.send.call_args.args[0])[protocol.SESSION_ID] == 'second'
        assert session.session_id == 'second'

    def test_startup_retry_replays_initial_field_values(self):
        dropped = _connection(_ready('first'), wire.PeerDisconnected('dropped'))
        reopened = _connection(_ready('second'), _answer(None), _answer(None))
        session = InferenceClient(_FakeWire(dropped, reopened), _ADDRESS).new_session()
        infer = ChangesOnly(['prompt']).wrap(lambda obs: session.infer(dict(obs)))

        infer({'prompt': 'pick', 'frame': 1})
        infer({'prompt': 'pick', 'frame': 2})

        assert _observations_sent(reopened) == [{'prompt': 'pick', 'frame': 1}, {'frame': 2}]

    def test_a_drop_before_the_first_answer_closes_the_dropped_connection_before_it_dials_again(self):
        # A Modal wire parks the dropped connection's session on close, and the next dial takes it.
        dropped = _connection(_ready('first'), wire.PeerDisconnected('dropped'))
        reopened = _connection(_ready('second'), _answer({'action_data': [1]}))
        fake = _FakeWire(dropped, reopened)
        dials_at_close: list[int] = []
        dropped.close.side_effect = lambda: dials_at_close.append(len(fake.dials))
        session = InferenceClient(fake, _ADDRESS).new_session()

        session.infer({'image': 'test'})

        assert dials_at_close == [1]

    @pytest.mark.parametrize('version', list(protocol.ProtocolVersion))
    def test_numpy_metadata_survives_a_reconnect_and_reordered_mapping(self, version):
        stats = {'mean': np.array([1.0, 2.0]), 'scale': np.float32(0.5)}
        first_meta = {'model': {'stats': [stats]}, 'name': 'test'}
        second_meta = {'name': 'test', 'model': {'stats': [dict(reversed(stats.items()))]}}
        dropped = _connection(_ready('first', first_meta, version=version), wire.PeerDisconnected('dropped'))
        reopened = _connection(_ready('second', second_meta, version=version), _answer({'action_data': [1, 2]}))
        session = InferenceClient(_FakeWire(dropped, reopened), _ADDRESS).new_session()

        assert session.infer({'image': 'test'}) == {'action_data': [1, 2]}
        dropped.close.assert_called_once()
        assert session.session_id == 'second'

    @pytest.mark.parametrize('version', list(protocol.ProtocolVersion))
    @pytest.mark.parametrize(
        'changed',
        [np.array([1.0, 3.0]), np.array([[1.0, 2.0]]), np.array([1.0, 2.0], dtype=np.float32)],
        ids=['values', 'shape', 'dtype'],
    )
    def test_changed_numpy_metadata_refuses_a_reconnect(self, version, changed):
        first_meta = {'model': {'stats': [np.array([1.0, 2.0])]}}
        second_meta = {'model': {'stats': [changed]}}
        dropped = _connection(_ready('first', first_meta, version=version), wire.PeerDisconnected('dropped'))
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'second', protocol.END_SESSION: True})
        reopened = _connection(_ready('second', second_meta, version=version), end_ack)
        session = InferenceClient(_FakeWire(dropped, reopened), _ADDRESS).new_session()

        with pytest.raises(wire.PeerDisconnected, match='other session settings'):
            session.infer({'image': 'test'})

        assert _observations_sent(reopened) == []
        reopened.close.assert_called_once()

    def test_changed_capacity_refuses_a_reconnect(self):
        dropped = _connection(_ready('first', max_in_flight=3), wire.PeerDisconnected('dropped'))
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'second', protocol.END_SESSION: True})
        reopened = _connection(_ready('second', max_in_flight=2), end_ack)
        session = InferenceClient(_FakeWire(dropped, reopened), _ADDRESS).new_session()

        with pytest.raises(wire.PeerDisconnected, match='other session settings'):
            session.infer({'image': 'test'})

        assert session.max_in_flight == 3
        assert _observations_sent(reopened) == []
        reopened.close.assert_called_once()

    def test_a_drop_after_an_answer_reaches_the_caller(self):
        """The server's session held state for the episode, and a new session would start without it."""
        conn = _connection(_ready('first'), _answer({'action_data': [1]}), wire.PeerDisconnected('dropped'))
        fake = _FakeWire(conn, _connection(_ready('second')))
        session = InferenceClient(fake, _ADDRESS).new_session()
        session.infer({'step': 0})

        with pytest.raises(wire.PeerDisconnected, match='dropped'):
            session.infer({'step': 1})

        assert len(fake.dials) == 1

    def test_a_second_drop_reaches_the_caller(self):
        fake = _FakeWire(
            _connection(_ready('first'), wire.PeerDisconnected('dropped')),
            _connection(_ready('second'), wire.PeerDisconnected('dropped again')),
        )
        session = InferenceClient(fake, _ADDRESS).new_session()

        with pytest.raises(wire.PeerDisconnected, match='dropped again'):
            session.infer({'image': 'test'})

        assert len(fake.dials) == 2

    def test_a_stall_is_not_sent_again(self):
        """The server may still compute the observation, so a second send doubles the work of a slow backend."""
        fake = _FakeWire(_connection(_ready('first'), TimeoutError()), _connection(_ready('second')))
        session = InferenceClient(fake, _ADDRESS).new_session()

        with pytest.raises(TimeoutError):
            session.infer({'image': 'test'})

        assert len(fake.dials) == 1

    @pytest.mark.usefixtures('fake_clock')
    def test_a_live_frame_never_reopens_after_a_dropped_first_reply(self):
        initial = _connection(_ready('first', {LIVE_FRAME_TIMEOUT_S: 0.5}), wire.PeerDisconnected('dropped'))
        fake = _FakeWire(initial, _connection(_ready('second')))
        session = InferenceClient(fake, _ADDRESS).new_session()
        with pytest.raises(wire.PeerDisconnected, match='dropped'):
            session.infer({'image': 'test'})
        assert len(fake.dials) == 1
        assert initial.recv.call_args.kwargs['timeout'] == 0.5

    def test_a_new_session_that_declares_other_metadata_is_refused(self):
        """The caller built its stack from the first handshake, and the episode records it."""
        end_ack = legacy_protocol.serialise({protocol.SESSION_ID: 'second', protocol.END_SESSION: True})
        reopened = _connection(_ready('second', {'model_name': 'another'}), end_ack)
        fake = _FakeWire(_connection(_ready('first'), wire.PeerDisconnected('dropped')), reopened)
        session = InferenceClient(fake, _ADDRESS).new_session()

        with pytest.raises(wire.PeerDisconnected, match='other session settings'):
            session.infer({'image': 'test'})

        assert _observations_sent(reopened) == []
        reopened.close.assert_called_once()

    @pytest.mark.usefixtures('fake_clock')
    def test_a_reconnect_retries_a_refused_connect(self):
        """A restarted backend refuses connects for a moment, and the reconnect waits it out."""
        fake = _FakeWire(
            _connection(_ready('first'), wire.PeerDisconnected('dropped')),
            _refused(wire.Refusal.COLD),
            _connection(_ready('second'), _answer({'action_data': [1]})),
        )
        session = InferenceClient(fake, _ADDRESS).new_session()
        assert session.infer({'image': 'test'}) == {'action_data': [1]}

        assert len(fake.dials) == 3

    def test_a_reconnect_dials_no_longer_than_the_reconnect_deadline(self, fake_clock):
        """A long open timeout serves a cold first connect. A reconnect holds the arm still, so its dial stops at
        the reconnect deadline."""
        cold_start = 500.0
        fake = _SlowWire(
            fake_clock,
            (cold_start, _connection(_ready('first'), wire.PeerDisconnected('dropped'))),
            *[(_NEVER, None)] * 5,
        )
        session = InferenceClient(fake, _ADDRESS, open_timeout=600.0, reconnect_deadline=45.0).new_session()
        assert fake_clock.now == cold_start

        with pytest.raises(TimeoutError):
            session.infer({'image': 'test'})
        assert fake_clock.now - cold_start <= 45.0

    def test_the_reconnect_deadline_bounds_a_handshake_that_never_reaches_ready(self, fake_clock):
        """A server that sends status updates while it loads keeps the arm waiting only for the deadline."""
        loading = legacy_protocol.serialise({
            protocol.STATUS: protocol.ServerStatus.LOADING,
            legacy_protocol.MESSAGE: 'loading',
        })

        def recv_loading(timeout: float | None = None) -> bytes:
            fake_clock.now += 5.0
            assert fake_clock.now < 100.0, 'the handshake outlived its deadline'
            return loading

        loads_for_ever = MagicMock(spec=wire.ClientConnection)
        loads_for_ever.recv.side_effect = recv_loading
        fake = _FakeWire(_connection(_ready('first'), wire.PeerDisconnected('dropped')), loads_for_ever)
        session = InferenceClient(fake, _ADDRESS, reconnect_deadline=20.0).new_session()
        started = fake_clock.now
        with pytest.raises(TimeoutError):
            session.infer({'image': 'test'})

        assert fake_clock.now - started <= 20.0


class TestWaitForServer:
    """Waiting for a server opens no session."""

    class _ProbedWire(_FakeWire):
        def __init__(self, *answers: wire.Refusal | None):
            super().__init__()
            self._answers = list(answers)
            self.probes = 0
            self.open_timeouts: list[float] = []

        def probe(self, address, headers, open_timeout):
            self.probes += 1
            self.open_timeouts.append(open_timeout)
            return self._answers.pop(0)

    @pytest.mark.usefixtures('fake_clock')
    def test_a_cold_server_is_probed_until_it_answers(self):
        fake = self._ProbedWire(wire.Refusal.COLD, wire.Refusal.SILENT, None)
        InferenceClient(fake, _ADDRESS).wait_for_server()

        assert fake.probes == 3
        assert fake.dials == []

    def test_a_final_refusal_is_raised_at_once(self):
        fake = self._ProbedWire(wire.Refusal.FINAL)
        with pytest.raises(wire.ConnectRefused) as refused:
            InferenceClient(fake, _ADDRESS).wait_for_server()

        assert refused.value.refusal is wire.Refusal.FINAL
        assert fake.probes == 1

    class _KeptAliveWire(_FakeWire):
        """A wire that carries no probe, and answers each keepalive from ``answers``: a refusal raises."""

        def __init__(self, *answers: wire.Refusal | None):
            super().__init__()
            self._answers = list(answers)
            self.keepalives = 0

        def probe(self, address, headers, open_timeout):
            raise wire.ProbeUnsupported('this wire carries no probe')

        def keepalive(self, address, headers, timeout):
            self.keepalives += 1
            if (refusal := self._answers.pop(0)) is not None:
                raise wire.ConnectRefused(refusal, 'refused')
            return 60

    @pytest.mark.usefixtures('fake_clock')
    def test_a_wire_without_a_probe_is_kept_alive_until_the_server_answers(self):
        fake = self._KeptAliveWire(wire.Refusal.COLD, None)
        InferenceClient(fake, _ADDRESS).wait_for_server()

        assert fake.keepalives == 2
        assert fake.dials == []

    def test_a_retried_probe_waits_no_more_than_the_time_left(self, fake_clock):
        """The first probe is refused after 40 s, and every retry probes a server that never answers."""
        answers = [(40.0, wire.Refusal.COLD)] + [(_NEVER, None)] * 5

        class _SlowProbedWire(_FakeWire):
            def probe(self, address, headers, open_timeout):
                delay, refusal = answers.pop(0)
                return refusal if fake_clock.answer(delay, open_timeout) else wire.Refusal.SILENT

        with pytest.raises(TimeoutError):
            InferenceClient(_SlowProbedWire(), _ADDRESS, open_timeout=900.0, connect_deadline=60.0).wait_for_server()

        assert fake_clock.now <= 60.0


def test_remote_policy_hands_the_wire_the_server_and_the_headers_to_the_client():
    headers = {'Modal-Key': 'k'}
    policy = RemotePolicy('websocket_tls', _address('example.com', 443, query='fps=2.5'), headers=headers)
    client = policy._client
    assert client.session_url == 'wss://example.com/api/v1/session?fps=2.5'
    assert client.headers == headers


def test_remote_policy_hands_the_connect_timeouts_to_the_client():
    policy = RemotePolicy('websocket_tls', _address('example.com', 443), open_timeout=600.0, connect_deadline=700.0)
    assert (policy._client.open_timeout, policy._client.connect_deadline) == (600.0, 700.0)


class FixedModel(Model):
    def __init__(self):
        self.observations = []
        self.session_ids = []
        self.ended_sessions = []

    def __call__(self, obs: Obs, *, session_id: str):
        self.observations.append(obs)
        self.session_ids.append(session_id)
        if obs.get('fail'):
            raise ValueError('model failed')
        return [{'value': index} for index in range(4)]

    def meta(self):
        return {'model_name': 'fixed'}

    def end_session(self, session_id: str) -> None:
        self.ended_sessions.append(session_id)


@pytest.fixture
def served(start_server):
    def start(*, codec=None, local=None, transport='websocket', model=None):
        model = FixedModel() if model is None else model
        pipeline = PolicyDeployment(
            local
            if local is not None
            else Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10, horizon_sec=0.2)),
            codec=codec,
        )
        server = start_server(model, pipeline, grpc=transport == 'grpc')
        address = server.ws()[1] if transport == 'websocket' else server.grpc()[1]
        return address, model, pipeline

    return start


@pytest.mark.timeout(120)
@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_background_console_sends_remote_policy_rollouts_and_receives_their_results(served, make_mock_model, transport):
    model = make_mock_model([{}], {'model_name': 'console-policy'})
    address, _, _ = served(model=model, transport=transport)
    policy = RemotePolicy(transport, address)
    statuses = []

    def script(base, clock):
        yield from wait(lambda: read_status(base), 'the console to answer', clock, seconds=60)
        for verdict in (Outcome.PASS, Outcome.FAIL):
            calls = model.call_count
            assert post(base, '/episode/start') == 200
            yield from wait(lambda calls=calls: model.call_count > calls, 'a model call', clock)
            assert post(base, '/episode/end', EndBody(verdict=verdict)) == 200

            def finished():
                status = read_status(base)
                return status is not None and status.run.phase is Phase.READY

            yield from wait(finished, 'the episode to finish', clock)
        statuses.append(read_status(base))

    run_attended(policy, script)

    [status] = statuses
    assert status is not None
    assert [episode.outcome for episode in status.run.episodes] == [Outcome.PASS, Outcome.FAIL]
    assert model.end_session.call_count == 2


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
@pytest.mark.parametrize('resize_first', [False, True])
@pytest.mark.parametrize('lead_sec', [0.0, 0.05])
def test_remote_chunk_cadence_and_fresh_episode_state(
    served: Callable[..., tuple], transport: str, resize_first: bool, lead_sec: float, statics: dict[str, Any]
):
    resize = TransformImages(8, 8, mode=ResizeMode.BOUND)
    schedule = Sequential(
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(fps=10, horizon_sec=0.2, inference_lead=ConstantDuration(lead_sec)),
    )
    local = Sequential(resize, schedule) if resize_first else Sequential(schedule, resize)
    address, model, pipeline = served(local=local, transport=transport)
    policy = RemotePolicy(transport, address)
    assert model.ended_sessions == []
    obs = {'image': np.zeros((16, 16, 3), dtype=np.uint8)}
    for episode in range(2):
        now = [0]
        runtime = Executor(lambda now=now: now[0], simulated=True, charge=InferenceCharge.ZERO)
        run = start_policy(runtime, policy, offered=obs)
        assert statics[policy_keys.TYPE] == 'remote'
        try:
            first = run.send(obs)
            assert isinstance(first, Step)
            assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
            step = run.send(obs)
            assert isinstance(step, Step)
            assert [commands for commands in (first.commands, step.commands) if commands] == [{'value': 0}]
            now[0] = 100_000_000
            step = run.send(obs)
            assert isinstance(step, Step) and step.commands == {'value': 1}
            assert len(model.observations) == 2 * episode + 1
            assert model.observations[-1]['image'].shape == (8, 8, 3)
            now[0] = round((0.2 - lead_sec) * 1e9)
            first = run.send(obs)
            assert isinstance(first, Step)
            assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
            step = run.send(obs)
            assert isinstance(step, Step)
            if lead_sec:
                assert first.commands == step.commands == {}
                assert step.wake.at_ns == 200_000_000
                now[0] = 200_000_000
                step = run.send(obs)
                assert isinstance(step, Step) and step.commands == {'value': 0}
            else:
                assert [commands for commands in (first.commands, step.commands) if commands] == [{'value': 0}]
            assert len(model.observations) == 2 * episode + 2
        finally:
            runtime.close()
            run.close()
        assert len(model.ended_sessions) == episode + 1
        assert model.session_ids[-2:] == [model.ended_sessions[-1]] * 2
        episode_meta = flatten_dict(statics)
        assert episode_meta['server.model_name'] == 'fixed'
        assert episode_meta['server.action_fps'] == 10
        assert episode_meta['server.action_horizon_sec'] == 0.2
        assert episode_meta[policy_keys.SESSION_ID] == model.ended_sessions[-1]
    assert len(set(model.ended_sessions)) == 2
    assert from_spec(pipeline.local.to_spec()).to_spec() == pipeline.local.to_spec()


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_periodic_jpeg_history_and_prediction_share_one_call(served, transport):
    class HistoryModel(Model):
        def __init__(self):
            self.observations = []
            self.session_ids = []
            self.ended_sessions = []

        def __call__(self, obs: Obs, *, session_id: str):
            self.observations.append(obs)
            self.session_ids.append(session_id)
            index = obs[policy_keys.SAMPLE_INDEX]
            if index == 1:
                return None
            return [{'value': index * 10 + i} for i in range(10)]

        def end_session(self, session_id: str) -> None:
            self.ended_sessions.append(session_id)

    local = Sequential(
        TrajectoryPlayer(),
        Periodic(10),
        InferenceSchedule(
            50,
            request_timing=RequestTiming.every(0.1),
            merge=TrajectoryMerge.at_observation(),
            latency_estimate=ConstantDuration(0),
        ),
    )
    address, model, _ = served(local=local, model=HistoryModel(), transport=transport)
    policy = RemotePolicy(transport, address)
    for episode in range(2):
        now = [0]
        runtime = Executor(lambda now=now: now[0], simulated=True, charge=InferenceCharge.ZERO)
        run = start_policy(runtime, policy, offered=('image',))
        try:
            for index in range(3):
                now[0] = index * 100_000_000
                obs = {'image': np.full((16, 16, 3), index * 50, dtype=np.uint8)}
                first = run.send(obs)
                assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
                step = run.send(obs)
                assert isinstance(first, Step) and isinstance(step, Step)
                commands = [item.commands['value'] for item in (first, step) if item.commands]
                assert commands == ([0] if index == 0 else [5] if index == 1 else [9, 20])
                assert step.wake.at_ns == now[0] + 20_000_000
            observations = model.observations[episode * 3 :]
            assert [obs[policy_keys.SAMPLE_INDEX] for obs in observations] == [0, 1, 2]
            assert [obs[policy_keys.OBS_TIME_NS] for obs in observations] == [0, 100_000_000, 200_000_000]
            assert [obs[policy_keys.CALL_ID] for obs in observations] == [0, 1, 2]
            assert [obs[policy_keys.CALL_TIMINGS] for obs in observations] == [
                [],
                [{policy_keys.CALL_ID: 0, policy_keys.ELAPSED_SEC: 0.0}],
                [{policy_keys.CALL_ID: 1, policy_keys.ELAPSED_SEC: 0.0}],
            ]
            for index, obs in enumerate(observations):
                np.testing.assert_allclose(obs['image'], index * 50, atol=1)
                assert obs['image'].shape == (16, 16, 3)
        finally:
            runtime.close()
            run.close()
        assert model.session_ids[-3:] == [model.ended_sessions[-1]] * 3
    assert len(set(model.ended_sessions)) == 2


class DeclaredPromptModel(FixedModel):
    def meta(self):
        return {'model_name': 'fixed', 'prompt': 'A prompt this deployment declares.'}


def test_a_declared_prompt_is_in_episode_meta_and_the_task_reaches_the_model_unchanged(
    served: Callable[..., tuple], statics: dict[str, Any]
):
    """A ``prompt`` in the handshake appears unchanged in the episode metadata, under the server block. The task an
    episode sends reaches the model unchanged, with no prompt beside it."""
    address, model, _ = served(model=DeclaredPromptModel())
    policy = RemotePolicy('websocket', address)

    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    run = start_policy(runtime, policy, offered=(keys.TASK,))
    try:
        run.send({keys.TASK: 'the task this episode sends'})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
    finally:
        runtime.close()
        run.close()
    server_meta = statics[policy_keys.SERVER]
    assert server_meta['prompt'] == 'A prompt this deployment declares.'
    assert model.observations[-1][keys.TASK] == 'the task this episode sends'
    assert 'prompt' not in model.observations[-1]


class UsageModel(FixedModel):
    """A model whose usage grows with each call of a session."""

    def usage(self, session_id: str) -> dict:
        calls = self.session_ids.count(session_id)
        return {'input_tokens': 100 * calls, 'output_tokens': 10 * calls, 'details': {'reasoning_tokens': calls}}


def _run_two_calls(policy: RemotePolicy) -> dict[str, Any]:
    """Run one episode of ``policy`` through two calls to the server, and return its static values."""
    now = [0]
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.ZERO)
    log = EpisodeLog()
    with telemetry.records_to(log):
        run = start_policy(runtime, policy)
        try:
            for now[0] in (0, 200_000_000):
                run.send({})
                assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
                run.send({})
                now[0] += 100_000_000
                run.send({})
        finally:
            runtime.close()
            run.close()
    return log.statics


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_the_episode_records_the_usage_totals_of_the_last_answer(served, transport):
    address, model, _ = served(model=UsageModel(), transport=transport)
    statics = _run_two_calls(RemotePolicy(transport, address))
    assert len(model.observations) == 2
    assert flatten_dict(statics[policy_keys.USAGE]) == {
        'input_tokens': 200,
        'output_tokens': 20,
        'details.reasoning_tokens': 2,
    }


def test_a_server_that_states_no_usage_gives_the_episode_no_usage(served):
    address, model, _ = served()
    statics = _run_two_calls(RemotePolicy('websocket', address))
    assert len(model.observations) == 2
    assert policy_keys.USAGE not in statics


def _logged_series(log: EpisodeLog) -> dict[str, list]:
    series: dict[str, list] = {}
    log.close()
    log.drain(lambda name, value, _time: series.setdefault(name, []).append(value))
    assert log.dropped == log.rejected == {}
    return series


def _run_logged_calls(policy: RemotePolicy, obs: Obs, times_ns: tuple[int, ...] = (0,)) -> dict[str, list]:
    """Run one call of ``policy`` on ``obs`` at each of ``times_ns`` in an episode with a log, and return the values of
    each logged series."""
    log = EpisodeLog(lambda: Time(world=0))
    now = [0]
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.ZERO)
    with telemetry.records_to(log):
        run = start_policy(runtime, policy, offered=obs)
        try:
            for now[0] in times_ns:
                run.send(obs)
                assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
                run.send(obs)
        finally:
            runtime.close()
            run.close()
    return _logged_series(log)


def _call(series: dict[str, list], key: str) -> list:
    return series[f'{CallLog.NAME}.{key}']


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_a_remote_call_records_its_timing_the_answer_as_carried_and_a_digest_of_the_request(served, transport):
    address, model, _ = served(transport=transport)
    image = np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3)
    obs = {'image': image, keys.TASK: 'pick'}
    series = _run_logged_calls(RemotePolicy(transport, address), obs, times_ns=(0, 200_000_000))

    assert _call(series, CallLog.ID) == [0, 1]
    assert _call(series, CallLog.SENT_NS) == _call(series, CallLog.ANSWERED_NS) == [0, 200_000_000]
    for elapsed_ms, served_ms in zip(_call(series, CallLog.ELAPSED_MS), _call(series, CallLog.SERVED_MS), strict=True):
        assert elapsed_ms >= served_ms >= 0
    answer = legacy_protocol.deserialise(_call(series, CallLog.ANSWER)[0])
    assert answer[protocol.RESULT] == [{'value': i} for i in range(4)]
    first, second = (legacy_protocol.deserialise(request) for request in _call(series, CallLog.REQUEST))
    assert first['image'][CallLog.SHAPE] == [16, 16, 3] and len(first['image'][CallLog.SHA256]) == 64
    assert second['image'] == first['image']
    assert first[keys.TASK] == 'pick' and [first[policy_keys.CALL_ID], second[policy_keys.CALL_ID]] == [0, 1]
    assert len(model.observations) == 2
    assert f'{CallLog.NAME}.{CallLog.ERROR}' not in series


def test_a_synchronous_call_logs_live_episode_times_without_advancing_the_decision_clock():
    policy, session = _mock_remote_policy({
        offboard_keys.LOCAL_STACK: HoldLatestCommands(fps=10, synchronous=True).to_spec()
    })
    now = 10_000_000

    def infer(obs: Obs):
        nonlocal now
        now += 30_000_000
        return [{'value': 1}]

    session.infer.side_effect = infer
    log = EpisodeLog(lambda: Time(world=now))
    with (
        telemetry.records_to(log),
        closing(Executor(lambda: now, simulated=True, charge=InferenceCharge.ZERO)) as executor,
    ):
        capabilities = Capabilities(frozenset(OBS.TIME_KEYS))
        with closing(ExecutionRuntime(executor)) as runtime, prepare(policy.run(runtime, capabilities)) as run:
            step = run.send(executor.start_resumption())
            assert step is not None and step.wake.at_ns == 110_000_000
    series = _logged_series(log)
    assert _call(series, CallLog.SENT_NS) == [10_000_000]
    assert _call(series, CallLog.ANSWERED_NS) == [40_000_000]


def test_a_remote_call_that_fails_records_its_error_and_no_answer(served):
    address, _, _ = served()
    log = EpisodeLog(lambda: Time(world=0))
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    with telemetry.records_to(log):
        run = start_policy(runtime, RemotePolicy('websocket', address), offered=('fail',))
        try:
            run.send({'fail': True})
            runtime.wait(timeout_sec=5)
            with pytest.raises(RuntimeError, match='model failed'):
                run.send({'fail': True})
        finally:
            runtime.close()
            run.close()
    series = _logged_series(log)
    assert _call(series, CallLog.ID) == [0] and _call(series, CallLog.SENT_NS) == [0]
    assert 'model failed' in _call(series, CallLog.ERROR)[0]
    assert f'{CallLog.NAME}.{CallLog.ANSWER}' not in series


def test_a_call_records_the_id_that_the_declared_stack_packs_with_leading_dimensions(served: Callable[..., tuple]):
    pack = PackFields(encode_layout={policy_keys.CALL_ID: [policy_keys.CALL_ID]}, unsqueeze_dims=2)
    stack = Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10, horizon_sec=0.2), pack)
    address, model, _ = served(local=stack)
    series = _run_logged_calls(RemotePolicy('websocket', address), {}, times_ns=(0, 200_000_000))
    assert [obs[policy_keys.CALL_ID] for obs in model.observations] == [[[0]], [[1]]]
    assert _call(series, CallLog.ID) == [0, 1]


def test_a_call_with_no_call_id_records_no_id():
    policy, session = _mock_remote_policy(
        {offboard_keys.LOCAL_STACK: HoldLatestCommands(fps=10).to_spec()}, infer_return=[{'value': 0}]
    )
    series = _run_logged_calls(policy, {}, times_ns=(0, 1_000_000_000))
    assert all(policy_keys.CALL_ID not in call.args[0] for call in session.infer.call_args_list)
    assert f'{CallLog.NAME}.{CallLog.ID}' not in series
    assert _call(series, CallLog.SENT_NS) == [0, 1_000_000_000]
    assert _call(series, CallLog.ELAPSED_MS) == [3.0, 3.0]
    assert _call(series, CallLog.ANSWER) == [b'answer', b'answer']
    assert f'{CallLog.NAME}.{CallLog.SERVED_MS}' not in series


def test_infer_reply_gives_the_result_and_the_bytes_that_carried_it():
    answer = _answer({'action_data': [1]})
    session = InferenceSession(_connection(_ready('s'), answer))
    assert session.infer_reply({}) == Reply({'action_data': [1]}, answer)


def test_a_request_digest_keeps_each_field_and_hashes_the_encoding_of_each_bytes_value_and_image():
    session = InferenceSession(_connection(_ready('s')))
    jpeg = b'\xff\xd8 a frame'
    image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3).transpose(1, 0, 2)
    obs = {'frames': {'jpeg': jpeg, 'image': image}, 'state': np.array([1.0, 2.0]), 'task': 'pick'}
    sent = prepare_obs(obs, compress_images=True)
    digest = legacy_protocol.deserialise(request_digest(session.serialise, obs, sent))

    def sha256(value):
        return hashlib.sha256(legacy_protocol.serialise(value)).hexdigest()

    assert digest['frames'] == {
        'jpeg': {CallLog.SHAPE: [len(jpeg)], CallLog.SHA256: sha256(jpeg)},
        'image': {CallLog.SHAPE: [4, 2, 3], CallLog.SHA256: sha256(sent['frames']['image'])},
    }
    np.testing.assert_array_equal(digest['state'], [1.0, 2.0])
    assert digest['task'] == 'pick'


def test_a_request_digest_hashes_an_image_that_the_client_stack_encoded_as_one_value():
    session = InferenceSession(_connection(_ready('s', version=protocol.ProtocolVersion.V3)))
    encoded = serialization.encode_jpeg(np.zeros((4, 4, 3), dtype=np.uint8))
    obs = {'image': encoded, 'task': 'pick'}
    digest = serialization.deserialise(request_digest(session.serialise, obs, obs))
    encoding = serialization.serialise(encoded)
    assert digest == {
        'image': {CallLog.SHAPE: [len(encoding)], CallLog.SHA256: hashlib.sha256(encoding).hexdigest()},
        'task': 'pick',
    }


def test_an_answer_without_usage_keeps_the_totals_of_the_answer_before():
    usage = {'input_tokens': 100}
    session = InferenceSession(
        _connection(
            _ready('s'), legacy_protocol.serialise({protocol.RESULT: [], legacy_protocol.USAGE: usage}), _answer([])
        )
    )
    assert session.usage is None
    session.infer({})
    assert session.usage == usage
    session.infer({})
    assert session.usage == usage


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
@pytest.mark.parametrize('payload', [{protocol.OBSERVATION: {}}, {protocol.END_SESSION: True}], ids=['infer', 'end'])
def test_wrong_session_id_closes_only_the_requesting_session(served, transport, payload, monkeypatch):
    # The websocket server ends a refused session when its client does not close it within the close timeout.
    monkeypatch.setattr(websocket_wire.WebsocketWire, 'CLOSE_TIMEOUT_SEC', 0.5)
    address, model, _ = served(transport=transport)
    client = InferenceClient(registry.client_wire(transport), address)
    first, second = client.new_session(), client.new_session()
    try:
        assert first.session_id != second.session_id
        assert protocol.SESSION_ID not in first.metadata
        # The server answers this frame by ending the call, which can come before gRPC confirms the write.
        with suppress(wire.PeerDisconnected):
            first._conn.send(legacy_protocol.serialise({protocol.SESSION_ID: second.session_id, **payload}))
        response = legacy_protocol.deserialise(first._conn.recv(timeout=5))
        # A drop now must not reconnect: the server answered on the session's connection, past ``infer``.
        first._answered = True
        assert response[protocol.STATUS] == protocol.ServerStatus.ERROR
        assert 'session ID' in response[protocol.ERROR]
        with pytest.raises(wire.PeerDisconnected):
            first._conn.recv(timeout=5)
        assert model.observations == []
        assert model.ended_sessions == [first.session_id]
        with pytest.raises(wire.PeerDisconnected):
            first.infer({})
        assert second.infer({})[0] == {'value': 0}
        assert model.session_ids == [second.session_id]
        first.close()
        first.close()
        assert model.ended_sessions == [first.session_id]
        with pytest.raises(wire.PeerDisconnected, match='closed'):
            first.infer({})
    finally:
        first.close()
        second.close()
    assert model.ended_sessions == [first.session_id, second.session_id]


@pytest.mark.parametrize('server_offset_ms', [0, 100, -100])
def test_the_one_way_times_hold_the_clock_offset_and_their_sum_does_not(monkeypatch, server_offset_ms):
    offset_ns = server_offset_ms * 1_000_000
    timing = {
        protocol.TIMING_RECEIVED_NS: 1_010_000_000 + offset_ns,
        protocol.TIMING_SENT_NS: 1_045_000_000 + offset_ns,
    }
    session = InferenceSession(
        _connection(
            legacy_protocol.serialise({
                protocol.STATUS: protocol.ServerStatus.READY,
                protocol.META: {},
                protocol.SESSION_ID: 's',
                protocol.PROTOCOL_VERSION: 2,
            }),
            legacy_protocol.serialise({protocol.RESULT: [], protocol.TIMING: timing}),
        )
    )
    # The send starts at 1000 ms and ends at 1002 ms; the answer arrives at 1050 ms.
    clock = iter([1_000_000_000, 1_002_000_000, 1_050_000_000])
    monkeypatch.setattr(
        'positronic.offboard.client.time', SimpleNamespace(monotonic=time.monotonic, time_ns=clock.__next__)
    )
    session.infer({})
    assert session.wire_timing[UPLINK_MS] == 10 + server_offset_ms
    assert session.wire_timing[DOWNLINK_MS] == 5 - server_offset_ms


def test_a_call_sent_behind_another_gives_no_one_way_times():
    stamped = legacy_protocol.serialise({
        protocol.RESULT: [],
        protocol.TIMING: {protocol.TIMING_RECEIVED_NS: time.time_ns(), protocol.TIMING_SENT_NS: time.time_ns()},
    })
    # The handshake and a first call settle the session; then one call waits in its receive until a second one sends.
    replies = [_ready('s', max_in_flight=2), stamped]
    first_waits, second_sent = threading.Event(), threading.Event()

    def recv(timeout=None):
        if replies:
            return replies.pop(0)
        if not second_sent.is_set():
            first_waits.set()
            assert second_sent.wait(timeout=5)
        return stamped

    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = recv
    session = InferenceSession(conn)
    session.infer({})
    conn.send.side_effect = lambda _message, timeout=None: first_waits.is_set() and second_sent.set()

    def one_way_times() -> set[str]:
        session.infer({})
        return {UPLINK_MS, DOWNLINK_MS} & set(session.wire_timing)

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(one_way_times)
        assert first_waits.wait(timeout=5)
        second = pool.submit(one_way_times)
        assert first.result(timeout=5) == {UPLINK_MS, DOWNLINK_MS}
        assert second.result(timeout=5) == set()


def test_each_call_says_whether_it_went_with_no_earlier_call_in_flight():
    # The handshake and a first call settle the session; then one call waits in its receive until a second one sends.
    replies = [_ready('s', max_in_flight=2), legacy_protocol.serialise({protocol.RESULT: []})]
    first_waits, second_sent = threading.Event(), threading.Event()

    def recv(timeout=None):
        if replies:
            return replies.pop(0)
        if not second_sent.is_set():
            first_waits.set()
            assert second_sent.wait(timeout=5)
        return legacy_protocol.serialise({protocol.RESULT: []})

    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = recv
    session = InferenceSession(conn)
    session.infer({})
    assert session.sent_alone is True  # a server with no timing marks still gets the mark
    conn.send.side_effect = lambda _message, timeout=None: first_waits.is_set() and second_sent.set()

    def sent_alone() -> bool | None:
        session.infer({})
        return session.sent_alone

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(sent_alone)
        assert first_waits.wait(timeout=5)
        second = pool.submit(sent_alone)
        assert first.result(timeout=5) is True  # a call sent after it does not delay its answer
        assert second.result(timeout=5) is False


def test_a_server_that_stamps_no_receipt_gives_no_one_way_times():
    session = InferenceSession(
        _connection(
            legacy_protocol.serialise({
                protocol.STATUS: protocol.ServerStatus.READY,
                protocol.META: {},
                protocol.SESSION_ID: 's',
                protocol.PROTOCOL_VERSION: 2,
            }),
            legacy_protocol.serialise({protocol.RESULT: [], protocol.TIMING: {protocol.TIMING_SERVED: 3.0}}),
        )
    )
    session.infer({})
    assert UPLINK_MS not in session.wire_timing
    assert DOWNLINK_MS not in session.wire_timing


def test_fatal_server_error_closes_client_without_masking_the_error():
    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = [
        legacy_protocol.serialise({
            protocol.STATUS: protocol.ServerStatus.READY,
            protocol.META: {},
            protocol.SESSION_ID: 's',
            protocol.PROTOCOL_VERSION: 2,
        }),
        legacy_protocol.serialise({
            protocol.STATUS: protocol.ServerStatus.ERROR,
            protocol.ERROR: 'session ID mismatch',
        }),
    ]
    session = InferenceSession(conn)
    with pytest.raises(RuntimeError, match='session ID mismatch'):
        session.infer({})
    session.close()
    assert conn.send.call_count == 1
    conn.close.assert_called_once()


@pytest.mark.parametrize('failure', [TimeoutError(), wire.PeerDisconnected('connection lost')])
def test_failed_round_trip_closes_without_sending_end_on_the_broken_connection(failure):
    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = [
        legacy_protocol.serialise({
            protocol.STATUS: protocol.ServerStatus.READY,
            protocol.META: {},
            protocol.SESSION_ID: 's',
            protocol.PROTOCOL_VERSION: 2,
        }),
        failure,
    ]
    session = InferenceSession(conn)
    with pytest.raises(type(failure)):
        session.infer({})
    session.close()
    assert conn.send.call_count == 1
    conn.close.assert_called_once()


@pytest.mark.parametrize(
    'response, error',
    [
        (wire.PeerDisconnected('no acknowledgement'), wire.PeerDisconnected),
        (legacy_protocol.serialise({protocol.SESSION_ID: 'wrong', protocol.END_SESSION: True}), RuntimeError),
        (legacy_protocol.serialise({protocol.ERROR: 'cleanup failed'}), RuntimeError),
    ],
    ids=['no-ack', 'wrong-session', 'cleanup-error'],
)
def test_close_still_requires_a_valid_ack_when_the_final_write_reports_disconnect(response, error):
    conn = MagicMock(spec=wire.ClientConnection)
    conn.recv.side_effect = [
        legacy_protocol.serialise({
            protocol.STATUS: protocol.ServerStatus.READY,
            protocol.META: {},
            protocol.SESSION_ID: 's',
            protocol.PROTOCOL_VERSION: 2,
        }),
        response,
    ]
    conn.send.side_effect = wire.PeerDisconnected('stream ended')
    session = InferenceSession(conn)
    with pytest.raises(error):
        session.close()
    conn.close.assert_called_once()


class OffsetCodec(Codec):
    def encode(self, data):
        return {**data, 'encoded': 42}

    def _decode_single(self, data):
        return {'value': data['value'] + 10}


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_server_codec_wraps_model_and_errors_leave_connection_usable(served, transport):
    address, model, pipeline = served(codec=OffsetCodec(), transport=transport)
    session = InferenceClient(registry.client_wire(transport), address).new_session()
    try:
        assert session.metadata[offboard_keys.LOCAL_STACK] == pipeline.local.to_spec()
        assert session.infer({}) == [{'value': index + 10} for index in range(4)]
        assert model.observations[-1]['encoded'] == 42
        assert session.served_timing[protocol.TIMING_INFER] >= session.served_timing[protocol.TIMING_MODEL] >= 0
        with pytest.raises(RuntimeError, match='model failed'):
            session.infer({'fail': True})
        assert session.served_timing == {}
        assert session.infer({})[0] == {'value': 10}
    finally:
        session.close()


def test_model_timing_excludes_codec_work_and_belongs_to_each_request(served, monkeypatch):
    transport = 'websocket'
    now_ns = 0
    clock = SimpleNamespace(monotonic=time.monotonic, time_ns=lambda: now_ns)
    monkeypatch.setattr('positronic.offboard.server.time', clock)
    monkeypatch.setattr(telemetry, 'time', clock)

    class TimedModel(FixedModel):
        def __call__(self, obs: Obs, *, session_id: str):
            nonlocal now_ns
            now_ns += obs['duration_ns']
            return super().__call__(obs, session_id=session_id)

    class TimedCodec(Codec):
        def encode(self, data):
            nonlocal now_ns
            now_ns += 3_000_000
            return data

        def decode(self, data):
            nonlocal now_ns
            now_ns += 5_000_000
            return data

    address, _, _ = served(model=TimedModel(), codec=TimedCodec())
    session = InferenceClient(registry.client_wire(transport), address).new_session()
    try:
        for model_ms in (2, 7):
            assert session.infer({'duration_ns': model_ms * 1_000_000}) == [{'value': index} for index in range(4)]
            assert session.served_timing[protocol.TIMING_MODEL] == model_ms
            assert session.served_timing[protocol.TIMING_INFER] == model_ms + 8
            assert session.served_timing[protocol.timing_key('timed_codec')] == model_ms + 8
            assert session.served_timing[protocol.timing_key(telemetry_keys.SPAN_POLICY_ENCODE)] == 3
            with pytest.raises(RuntimeError, match='model failed'):
                session.infer({'duration_ns': 11_000_000, 'fail': True})
            assert session.served_timing == {}
    finally:
        session.close()


def test_training_metadata_does_not_change_inference_data():
    config = {'obs': codecs.eepose_obs, 'action': codecs.absolute_pos_action, 'flip_grip': True}
    data_codec = codecs.compose_data.override(**config).instantiate()
    training_codec = codecs.compose.override(**config, training_fps=15.0).instantiate()
    obs = {
        keys.EE_POSE: np.array([0.1, 0.2, 0.3, 1, 0, 0, 0]),
        keys.GRIP: 0.25,
        keys.WRIST_IMAGE: np.full((224, 224, 3), 32, dtype=np.uint8),
        keys.EXTERIOR_IMAGE: np.full((224, 224, 3), 64, dtype=np.uint8),
        keys.TASK: 'stack',
    }
    encoded = data_codec.encode(obs)
    expected = training_codec.encode(obs)
    for key in expected:
        np.testing.assert_array_equal(encoded[key], expected[key])
    actions = [{'action': np.array([0.1, 0.2, 0.3, 1, 0, 0, 0, 0.25])} for _ in range(50)]
    decoded = data_codec.decode(actions)
    trained = training_codec.decode(actions)
    assert len(decoded) == 50
    assert len(trained) == 50
    for actual, reference in zip(decoded, trained, strict=True):
        assert 'timestamp' not in actual
        assert legacy_protocol.serialise(actual) == legacy_protocol.serialise(reference)
    assert training_codec.training_encoder.meta[ACTION_FPS] == 15
    rebuilt = from_spec(data_codec.to_spec())
    assert isinstance(rebuilt, Codec)
    assert rebuilt.to_spec() == data_codec.to_spec()


def test_act_codec_can_run_on_either_side_of_the_connection(served):
    transport = 'websocket'

    class EchoStateModel(FixedModel):
        def __call__(self, obs: Obs, *, session_id: str):
            self.observations.append(obs)
            return [{'action': obs['observation.state']}]

    codec = codecs.compose_data.override(
        obs=codecs.eepose_obs, action=codecs.absolute_pos_action, flip_grip=True
    ).instantiate()
    obs = {
        keys.EE_POSE: np.array([0.1, 0.2, 0.3, 1, 0, 0, 0]),
        keys.GRIP: 0.25,
        keys.WRIST_IMAGE: np.full((224, 224, 3), 32, dtype=np.uint8),
        keys.EXTERIOR_IMAGE: np.full((224, 224, 3), 64, dtype=np.uint8),
        keys.TASK: 'stack',
    }
    encoded_fields = codec.encode(obs).keys()
    clock = SelectObservationFields({name: name for name in OBS.TIME_KEYS})
    outputs = []
    inputs = []
    for placement in (
        {'codec': codec},
        {'local': Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10), codec)},
        {'local': Sequential(codec & clock, TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))},
    ):
        address, model, _ = served(model=EchoStateModel(), **placement)
        runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
        run = start_policy(runtime, RemotePolicy(transport, address), offered=obs)
        try:
            first = run.send(obs)
            assert isinstance(first, Step)
            assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
            completed = run.send(obs)
            assert isinstance(completed, Step)
            outputs.append(legacy_protocol.serialise(dict(first.commands) | dict(completed.commands)))
            assert not model.observations[0].keys() & set(OBS.TIME_KEYS)
            inputs.append(legacy_protocol.serialise({name: model.observations[0][name] for name in encoded_fields}))
        finally:
            runtime.close()
            run.close()
    assert inputs[0] == inputs[1] == inputs[2]
    assert outputs[0] == outputs[1] == outputs[2]
    assert model.observations[0][policy_keys.CALL_ID] == 0
    assert model.observations[0][policy_keys.CALL_TIMINGS] == []


def test_pipeline_rejects_frame_conversion_on_both_sides():
    local = Sequential(
        ChangeEEFrame(EEFrame(site=GRIPPER_SITE)), TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)
    )
    with pytest.raises(ValueError, match='Only one side'):
        PolicyDeployment(local, codec=ChangeEEFrame(EEFrame(site=GRIPPER_SITE)))


def test_pipeline_takes_frame_conversions_of_different_signals_on_each_side():
    local = Sequential(
        ChangeEEFrame(EEFrame(site=GRIPPER_SITE), keys=(keys.EE_POSE,)),
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(fps=10),
    )
    PolicyDeployment(local, codec=ChangeEEFrame(EEFrame(site=GRIPPER_SITE), keys=(keys.TARGET_EE_POSE,)))


@pytest.fixture
def runtime():
    runtime = Executor(lambda: 0, simulated=True, charge=InferenceCharge.ZERO)
    try:
        yield runtime
    finally:
        runtime.close()


@pytest.mark.parametrize(
    'declaration',
    [
        None,
        {'seq': []},
        {'name': 'run_arbitrary_code'},
        {'name': 'flip_grip'},
        # A frame codec with no site: its factory raises a KeyError.
        {'name': 'change_ee_frame', 'version': 2, 'args': {'transform': [0, 0, 0, 1, 0, 0, 0]}},
    ],
)
def test_invalid_declaration_fails_as_a_policy_command_error_before_inference_and_closes_connection(
    runtime, declaration
):
    metadata = {} if declaration is None else {offboard_keys.LOCAL_STACK: declaration}
    policy, session = _mock_remote_policy(metadata)
    with pytest.raises(PolicyCommandError):
        start_policy(runtime, policy)
    session.infer.assert_not_called()
    session.close.assert_called_once()


@pytest.fixture
def video_stack():
    schedule = InferenceSchedule(
        10,
        request_timing=RequestTiming.every(0.1),
        merge=TrajectoryMerge.at_observation(),
        latency_estimate=ConstantDuration(),
    )
    return Sequential(schedule, EncodeVideo([['cam']], bitrate=500_000, fps=10))


def test_each_policy_run_starts_a_decodable_video_stream_even_after_a_startup_reconnect(runtime, video_stack):
    metadata = {offboard_keys.LOCAL_STACK: video_stack.to_spec()}

    def ready(session_id):
        return _ready(session_id, metadata, version=protocol.ProtocolVersion.V3)

    def serving(session_id):
        end = legacy_protocol.serialise({protocol.SESSION_ID: session_id, protocol.END_SESSION: True})
        return _connection(ready(session_id), _answer(None), _answer(None), end)

    dropped = _connection(ready('dropped'), wire.PeerDisconnected('first answer lost'))
    reopened, following = serving('reopened'), serving('following')
    policy = RemotePolicy('websocket', _ADDRESS)
    policy._client = InferenceClient(_FakeWire(dropped, reopened, following), _ADDRESS)

    for connection, levels in [(reopened, (50, 60)), (following, (70, 80))]:
        with closing(start_policy(runtime, policy, offered=(policy_keys.OBS_TIME_NS, 'cam'))) as run:
            for index, level in enumerate(levels):
                image = np.full((48, 64, 3), level, dtype=np.uint8)
                run.send({policy_keys.OBS_TIME_NS: index * 100_000_000, 'cam': image})
                assert runtime.wait(timeout_sec=3).status is WaitStatus.ANSWERS_READY
        decoder = AnnexBDecoder()
        for request, level in zip(_observations_sent(connection), levels, strict=True):
            assert decoder.decode(request['cam']).mean() == pytest.approx(level, abs=3)

    assert _observations_sent(dropped)[0]['cam'] == _observations_sent(reopened)[0]['cam']


def _video():
    return EncodeVideo([['cam']], bitrate=500_000, fps=10)


@pytest.mark.parametrize(
    ('make_codec', 'in_flight'),
    [
        (_video, 1),
        (lambda: ChangesOnly(['cam']), 1),
        (lambda: TransformImages(16, 16, mode=ResizeMode.BOUND) | _video(), 1),
        (lambda: _video() & EndCommand(), 1),
        (lambda: TransformImages(16, 16, mode=ResizeMode.BOUND), 4),
    ],
    ids=['video', 'changes_only', 'sequential', 'parallel', 'stateless'],
)
def test_a_stack_whose_encodes_depend_on_each_other_runs_one_call_at_a_time(
    runtime, monkeypatch, make_codec, in_flight
):
    # Concurrent encodes on one codec state can hang, so the real encodes stay out of this run.
    for stateful in (EncodeVideo, ChangesOnly):
        monkeypatch.setattr(stateful, 'encode', lambda self, data: {k: v for k, v in data.items() if k != 'cam'})
    schedule = InferenceSchedule(
        10,
        request_timing=RequestTiming.every(0.1),
        merge=TrajectoryMerge.at_observation(),
        latency_estimate=ConstantDuration(),
    )
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: Sequential(schedule, make_codec()).to_spec()})
    session.protocol_version = protocol.ProtocolVersion.V3
    session.max_in_flight = 4
    lock = threading.Lock()
    running = peak = 0
    started = [threading.Event() for _ in range(session.max_in_flight)]
    release = threading.Event()

    def infer(obs):
        nonlocal running, peak
        with lock:
            running += 1
            peak = max(peak, running)
        started[obs[policy_keys.CALL_ID]].set()
        try:
            assert release.wait(timeout=5)
        finally:
            with lock:
                running -= 1

    session.infer.side_effect = infer
    run = start_policy(runtime, policy, offered=(policy_keys.OBS_TIME_NS, 'cam'))
    try:
        for index in range(session.max_in_flight):
            image = np.full((16, 16, 3), index, dtype=np.uint8)
            run.send({policy_keys.OBS_TIME_NS: index * 100_000_000, 'cam': image})
        assert all(event.wait(timeout=2) for event in started[:in_flight])
        assert peak == in_flight
    finally:
        release.set()
        runtime.close()
        run.close()


@pytest.mark.parametrize('capacity', [1, 3, 20])
def test_session_controls_its_own_capacity_and_workers(runtime, capacity):
    schedule = InferenceSchedule(
        10,
        request_timing=RequestTiming.every(0.1),
        merge=TrajectoryMerge.at_observation(),
        latency_estimate=ConstantDuration(),
    )
    metadata = {offboard_keys.LOCAL_STACK: schedule.to_spec()}
    policy, session = _mock_remote_policy(metadata)
    session.protocol_version = protocol.ProtocolVersion.V3
    session.max_in_flight = capacity
    started = [threading.Event() for _ in range(capacity)]
    release = threading.Event()

    def infer(obs):
        started[obs[policy_keys.CALL_ID]].set()
        assert release.wait(timeout=5)

    session.infer.side_effect = infer
    occupied = runtime.submit(release.wait, 5)
    run = start_policy(runtime, policy, offered=(policy_keys.OBS_TIME_NS,))
    try:
        for index in range(capacity):
            run.send({policy_keys.OBS_TIME_NS: index * 100_000_000})
        assert all(event.wait(timeout=2) for event in started)
        log = EpisodeLog()
        with telemetry.records_to(log):
            run.send({policy_keys.OBS_TIME_NS: capacity * 100_000_000})
        assert log.statics[policy_keys.SKIPPED_SAMPLES] == 1
        assert session.infer.call_count == capacity
        release.set()
        completed = 0
        while completed < capacity + 1:
            result = runtime.wait(timeout_sec=2)
            assert result.status is WaitStatus.ANSWERS_READY
            completed += len(result.completed)
        runtime.start_resumption()
        occupied.result()
        for _ in range(capacity):
            run.send({policy_keys.OBS_TIME_NS: capacity * 100_000_000})
    finally:
        release.set()
        runtime.close()
        run.close()


@pytest.mark.parametrize('limit', [None, 0, -1, True, 2.5, '2'])
def test_invalid_session_capacity_refuses_the_handshake(limit):
    ready = legacy_protocol.deserialise(_ready('test'))
    ready[protocol.MAX_IN_FLIGHT] = limit
    conn = _connection(legacy_protocol.serialise(ready))
    with pytest.raises(ValueError, match='max_in_flight'):
        InferenceClient(_FakeWire(conn), _ADDRESS).new_session()
    conn.send.assert_not_called()
    conn.close.assert_called_once()


def test_a_failed_session_close_reaches_the_caller(runtime):
    failure = RuntimeError('Unexpected end-session response')
    policy, session = _mock_remote_policy(CHUNKED_STACK)
    session.close.side_effect = failure
    run = start_policy(runtime, policy)
    with pytest.raises(RuntimeError) as raised:
        run.close()
    assert raised.value is failure


def test_a_session_close_past_the_bound_lets_the_run_end_and_logs_a_late_failure(runtime, monkeypatch, caplog):
    monkeypatch.setattr('positronic.policy.remote._CLOSE_TIMEOUT_S', 0.05)
    release = threading.Event()
    late_failure = TimeoutError('No end-session acknowledgement')
    policy, session = _mock_remote_policy(CHUNKED_STACK)

    def close():
        assert release.wait(5), 'the close was not released'
        raise late_failure

    session.close.side_effect = close
    run = start_policy(runtime, policy)
    threads_before = set(threading.enumerate())
    with caplog.at_level(logging.WARNING, logger='positronic.policy.remote'):
        run.close()
        assert 'did not answer the session close' in caplog.text
        release.set()
        for closer in set(threading.enumerate()) - threads_before:
            closer.join(5)
    assert 'The session close failed after the run continued' in caplog.text
    assert str(late_failure) in caplog.text


@pytest.mark.parametrize('compressed', [False, True])
def test_compression_follows_the_handshake(runtime, compressed):
    policy, session = _mock_remote_policy(
        {**CHUNKED_STACK, policy_keys.COMPRESS_IMAGES: compressed}, infer_return=[{'value': 42}]
    )
    run = start_policy(runtime, policy, offered=('image',))
    try:
        run.send({'image': _make_image(48, 64)})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
        sent = session.infer.call_args.args[0]['image']
        assert isinstance(sent, dict if compressed else np.ndarray)
    finally:
        runtime.close()
        run.close()
    session.close.assert_called_once()


def test_the_configured_jpeg_quality_reaches_the_encoder(runtime, monkeypatch):
    qualities = []
    monkeypatch.setattr(
        'positronic.policy.remote.encode_jpeg', lambda image, quality: qualities.append(quality) or {'jpeg': b''}
    )
    session = _mock_session({**CHUNKED_STACK, policy_keys.COMPRESS_IMAGES: True})
    session.infer.return_value = [{'value': 42}]
    policy = RemotePolicy('websocket', _address('localhost', 0), jpeg_quality=75)
    policy._client = MagicMock()
    policy._client.new_session.return_value = session
    run = start_policy(runtime, policy, offered=('image',))
    try:
        run.send({'image': _make_image(48, 64)})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
    finally:
        runtime.close()
        run.close()
    assert qualities == [75]


@pytest.mark.parametrize('compressed', [False, True])
def test_a_run_records_the_jpeg_quality_only_when_images_are_compressed(
    runtime: Executor, compressed: bool, statics: dict[str, Any]
):
    policy = RemotePolicy('websocket', _address('localhost', 0), jpeg_quality=75)
    policy._client = MagicMock()
    policy._client.new_session.return_value = _mock_session({**CHUNKED_STACK, policy_keys.COMPRESS_IMAGES: compressed})
    start_policy(runtime, policy).close()
    if compressed:
        assert statics[policy_keys.JPEG_QUALITY] == 75
    else:
        assert policy_keys.JPEG_QUALITY not in statics


def test_a_run_records_its_session_and_the_session_a_reconnect_opens(runtime: Executor, statics: dict[str, Any]):
    session = _mock_session(CHUNKED_STACK)
    session.session_id = 'first'

    def reconnect(obs):
        session.session_id = 'reopened'
        return [{'value': 42}]

    session.infer.side_effect = reconnect
    policy = RemotePolicy('websocket', _address('localhost', 0))
    policy._client = MagicMock()
    policy._client.new_session.return_value = session
    run = start_policy(runtime, policy)
    try:
        assert statics[policy_keys.SESSION_ID] == 'first'
        run.send({})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
        run.send({})
        assert statics[policy_keys.SESSION_ID] == 'reopened'
    finally:
        runtime.close()
        run.close()


def test_a_run_keeps_the_dropped_session_when_the_reopened_one_never_answers(
    runtime: Executor, statics: dict[str, Any]
):
    session = _mock_session(CHUNKED_STACK)
    session.session_id = 'first'

    def reconnect_then_fail(obs):
        session.session_id = 'reopened'
        raise RuntimeError('Server error: TimeoutError: ')

    session.infer.side_effect = reconnect_then_fail
    policy = RemotePolicy('websocket', _address('localhost', 0))
    policy._client = MagicMock()
    policy._client.new_session.return_value = session
    run = start_policy(runtime, policy)
    try:
        with pytest.raises(RuntimeError, match='Server error'):
            run.send({})
            runtime.wait(timeout_sec=5)
            run.send({})
        assert statics[policy_keys.SESSION_ID] == 'first'
    finally:
        runtime.close()
        run.close()


def _declared_frames(policy: Policy, runtime: Executor) -> dict[str, str]:
    with closing(start_policy(runtime, policy)) as run:
        assert run.signature is not None
        return {name: frame.site for name, frame in run.signature.ee_frames.items()}


def test_a_run_records_the_frames_the_server_codec_states(runtime):
    server_frames = ee_frames_entry({keys.EE_POSE: EEFrame(site=GRIPPER_SITE)})
    policy, session = _mock_remote_policy({**CHUNKED_STACK, **server_frames})
    session.protocol_version = protocol.ProtocolVersion.V3
    assert _declared_frames(policy, runtime) == {keys.EE_POSE: GRIPPER_SITE}


def test_a_run_records_the_frames_both_sides_of_a_split_deployment_state(served, runtime):
    local = Sequential(
        ChangeEEFrame(EEFrame(site=GRIPPER_SITE), keys=(keys.EE_POSE,)),
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(fps=10, horizon_sec=0.2),
    )
    codec = ChangeEEFrame(EEFrame(site=GRIPPER_SITE), keys=(keys.TARGET_EE_POSE,))
    address, _, _ = served(local=local, codec=codec)
    frames = _declared_frames(RemotePolicy('websocket', address), runtime)
    assert frames == {keys.EE_POSE: GRIPPER_SITE, keys.TARGET_EE_POSE: GRIPPER_SITE}


def test_a_signature_requires_inputs_of_the_model_and_both_sides_of_a_split_deployment(
    served: Callable[..., tuple], make_mock_model: Callable, runtime: Executor
):
    model = make_mock_model([{}], needs_entry(Needs(observations=(keys.TASK,))))
    codec = Metadata(needs_entry(Needs(observations=(keys.EXTERIOR_IMAGE,))))
    local = Sequential(
        Metadata(needs_entry(Needs(observations=(keys.WRIST_IMAGE,)))),
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(fps=10, horizon_sec=0.2),
    )
    address, _, _ = served(model=model, codec=codec, local=local)
    with closing(start_policy(runtime, RemotePolicy('websocket', address))) as run:
        assert run.signature is not None
        assert run.signature.required == {OBS.TIME_NS, keys.TASK, keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE}


DROID_IMAGES = (keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)
# The field under which `_ReceivedKeys` gives the model the keys of the observation that the server received.
RECEIVED = 'received'


class _ReceivedKeys(Codec):
    def encode(self, data: Obs) -> dict:
        return {RECEIVED: sorted(data)}

    def decode(self, data: Any) -> Any:
        return data


def test_a_policy_server_gets_only_the_images_that_its_codec_reads(served: Callable[..., tuple], runtime: Executor):
    images = codecs.image_observation(
        images={'wrist': (keys.WRIST_IMAGE, (4, 4)), 'top': (keys.EXTERIOR_IMAGE, (4, 4))}
    )
    address, model, _ = served(codec=_ReceivedKeys() & images)
    image = np.full((8, 8, 3), 7, dtype=np.uint8)
    with closing(start_policy(runtime, RemotePolicy('websocket', address), offered=(keys.TASK, *DROID_IMAGES))) as run:
        run.send({keys.TASK: 'stack the cups', **dict.fromkeys(DROID_IMAGES, image)})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
    assert [name for name in DROID_IMAGES if name in model.observations[0][RECEIVED]] == [
        keys.WRIST_IMAGE,
        keys.EXTERIOR_IMAGE,
    ]


def test_a_server_built_for_the_franka_hand_frame_states_its_poses_at_the_franka_hand_point(served, runtime):
    local = Sequential(
        ChangeEEFrame(cfg_codecs.franka_hand_frame.instantiate()),
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(fps=10, horizon_sec=0.2),
    )
    address, _, _ = served(local=local)
    with closing(start_policy(runtime, RemotePolicy('websocket', address))) as run:
        assert run.signature is not None
        frame = run.signature.ee_frames[keys.EE_POSE]
    assert (frame.site, frame.offset) == (GRIPPER_SITE, FRANKA_HAND_FRAME)


@pytest.mark.parametrize(
    ('first', 'second'), [('model-terms', 'model-terms'), ('restricted', 'model-terms'), ('model-terms', 'restricted')]
)
def test_a_mixed_client_stack_cannot_replace_a_license(
    runtime: Executor, first: str, second: str, statics: dict[str, Any]
):
    stack = spec.sequence(
        Metadata({policy_keys.LICENSE: first}).to_spec(),
        Metadata({policy_keys.LICENSE: second}).to_spec(),
        spec.component('chunked_schedule', version=2, fps=10),
    )
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: stack, policy_keys.LICENSE: 'model-terms'})
    session.protocol_version = protocol.ProtocolVersion.V3
    if first != second:
        with pytest.raises(PolicyCommandError, match='license'):
            start_policy(runtime, policy)
    else:
        start_policy(runtime, policy).close()
        assert statics[policy_keys.LICENSE] == first


def test_client_stack_cannot_declare_a_server_license(runtime):
    claim = Metadata({f'{policy_keys.SERVER}.{policy_keys.LICENSE}': 'model-terms'})
    stack = spec.sequence(claim.to_spec(), spec.component('chunked_schedule', version=2, fps=10))
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: stack})
    session.protocol_version = protocol.ProtocolVersion.V3
    with pytest.raises(PolicyCommandError, match='server metadata'):
        start_policy(runtime, policy)
    session.infer.assert_not_called()


def test_a_run_records_no_frames_for_a_server_that_states_none(runtime):
    policy, session = _mock_remote_policy(CHUNKED_STACK)
    session.protocol_version = protocol.ProtocolVersion.V3
    assert _declared_frames(policy, runtime) == {}


def _v3_policy_framing_each_pose(times, server_meta=None):
    """A v3 server whose declared stack runs ``times`` frame codecs for the same poses ahead of the schedule.

    ``server_meta`` adds entries to the server's own metadata.
    """
    frame = ChangeEEFrame(EEFrame(site=GRIPPER_SITE)).to_spec()
    stack = spec.sequence(*[frame] * times, spec.component('chunked_schedule', version=2, fps=10))
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: stack, **(server_meta or {})})
    session.protocol_version = protocol.ProtocolVersion.V3
    return policy, session


@pytest.mark.parametrize(
    'times, server_meta',
    [
        (2, None),
        (1, ee_frames_entry({keys.EE_POSE: EEFrame(site=GRIPPER_SITE, offset=FRANKA_HAND_FRAME)})),
        (1, {roboarm_keys.EE_FRAMES: GRIPPER_SITE}),
    ],
    ids=['two-codecs-for-one-pose', 'metadata-and-stack-disagree', 'frames-not-a-mapping'],
)
def test_server_metadata_this_client_cannot_use_fails_as_a_policy_command_error_before_inference(
    runtime, times, server_meta
):
    policy, session = _v3_policy_framing_each_pose(times, server_meta)
    with pytest.raises(PolicyCommandError, match='metadata that the server states'):
        start_policy(runtime, policy)
    session.infer.assert_not_called()
    session.close.assert_called_once()


def test_server_frames_that_do_not_parse_fail_the_run_as_a_policy_command_error_that_quotes_the_parse_error(runtime):
    # An offset takes a translation and a rotation: seven numbers, not three.
    unparsable = {roboarm_keys.EE_FRAMES: {keys.EE_POSE: {'site': GRIPPER_SITE, 'offset': [0.0, 0.0, 0.0]}}}
    policy, session = _mock_remote_policy({**CHUNKED_STACK, **unparsable})
    session.protocol_version = protocol.ProtocolVersion.V3
    with pytest.raises(PolicyCommandError, match='Quaternion must be non-zero'):
        start_policy(runtime, policy)
    session.infer.assert_not_called()
    session.close.assert_called_once()


def test_a_server_whose_metadata_repeats_the_frame_of_its_stack_records_that_frame(runtime):
    policy, _ = _v3_policy_framing_each_pose(1, ee_frames_entry({keys.EE_POSE: EEFrame(site=GRIPPER_SITE)}))
    assert _declared_frames(policy, runtime)[keys.EE_POSE] == GRIPPER_SITE


def test_a_v3_stack_that_frames_a_pose_once_records_its_frame(runtime):
    policy, _ = _v3_policy_framing_each_pose(1)
    assert _declared_frames(policy, runtime)[keys.EE_POSE] == GRIPPER_SITE


def test_a_frame_codec_around_a_server_that_states_none_states_the_frames_for_it(runtime: Executor):
    """A server that knows nothing of ``ee_frames`` reads poses at a frame the client side states for it."""
    policy, session = _mock_remote_policy(CHUNKED_STACK)
    session.protocol_version = protocol.ProtocolVersion.V3
    framed = Sequential(ChangeEEFrame(EEFrame(site=GRIPPER_SITE)), policy)
    assert _declared_frames(framed, runtime)[keys.EE_POSE] == GRIPPER_SITE


@pytest.mark.parametrize('side', ['client_stack', 'server_meta'])
def test_a_remote_server_that_states_its_frames_gets_the_pose_on_one_session(side):
    if side == 'client_stack':
        stack = Sequential(
            ChangeEEFrame(EEFrame(site=GRIPPER_SITE), keys=(keys.EE_POSE,)),
            TrajectoryPlayer(replan_on_error=True),
            ChunkedSchedule(fps=10),
        )
        metadata = {offboard_keys.LOCAL_STACK: stack.to_spec()}
    else:
        metadata = {**CHUNKED_STACK, **ee_frames_entry({keys.EE_POSE: EEFrame(site=GRIPPER_SITE)})}
    policy, session = _mock_remote_policy(metadata, infer_return=[{keys.TARGET_GRIP: 0.5}])
    session.protocol_version = protocol.ProtocolVersion.V3

    assert run_robot_rollout(policy, ticks=5).result()[eval_keys.TERMINATED] is True
    np.testing.assert_allclose(session.infer.call_args_list[0].args[0][keys.EE_POSE][:3], [0.1, 0.2, 0.3])
    client = policy._client
    assert isinstance(client, MagicMock)
    client.new_session.assert_called_once()


def test_a_v2_server_whose_client_stack_states_the_frame_gets_the_pose_in_that_frame():
    frame = ChangeEEFrame(cfg_codecs.franka_hand_frame.instantiate(), keys=(keys.EE_POSE,))
    schedule = spec.component('chunked_schedule', version=2, fps=10)
    policy, session = _mock_remote_policy(
        {offboard_keys.LOCAL_STACK: spec.sequence(frame.to_spec(), schedule)}, infer_return=[{keys.TARGET_GRIP: 0.5}]
    )
    session.protocol_version = protocol.ProtocolVersion.V2

    assert run_robot_rollout(policy, ticks=5).result()[eval_keys.TERMINATED] is True
    expected = (Transform3D(np.array([0.1, 0.2, 0.3])) * FRANKA_HAND_FRAME).as_vector(Rotation.Representation.QUAT)
    np.testing.assert_allclose(session.infer.call_args_list[0].args[0][keys.EE_POSE], expected, atol=1e-6)


def test_a_remote_server_that_states_no_frames_gets_no_pose():
    policy, session = _mock_remote_policy(CHUNKED_STACK, infer_return=[{keys.TARGET_GRIP: 0.5}])
    session.protocol_version = protocol.ProtocolVersion.V3

    assert run_robot_rollout(policy, robot_meta=bundled_franka_model(), ticks=5).result()[eval_keys.TERMINATED] is True
    sent = session.infer.call_args_list[0].args[0]
    assert keys.EE_POSE not in sent
    assert keys.JOINTS in sent


def test_a_remote_server_that_states_another_site_is_refused_before_it_gets_an_observation():
    policy, session = _mock_remote_policy({**CHUNKED_STACK, **ee_frames_entry({keys.EE_POSE: EEFrame(site=EE_LINK)})})
    session.protocol_version = protocol.ProtocolVersion.V3

    with pytest.raises(ValueError, match=EE_LINK):
        run_robot_rollout(policy).result()
    session.infer.assert_not_called()
    session.close.assert_called_once()


def test_a_remote_server_that_states_two_frames_for_one_pose_is_refused_before_it_gets_an_observation():
    offset = EEFrame(site=GRIPPER_SITE, offset=Transform3D(np.array([0.0, 0.0, 0.1])))
    stack = Sequential(
        ChangeEEFrame(offset, keys=(keys.EE_POSE,)), TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)
    )
    metadata = {
        offboard_keys.LOCAL_STACK: stack.to_spec(),
        **ee_frames_entry({keys.EE_POSE: EEFrame(site=GRIPPER_SITE)}),
    }
    policy, session = _mock_remote_policy(metadata)
    session.protocol_version = protocol.ProtocolVersion.V3

    with pytest.raises(ValueError, match=re.escape(keys.EE_POSE)):
        run_robot_rollout(policy).result()
    session.infer.assert_not_called()
    session.close.assert_called_once()


def test_a_remote_server_that_repeats_its_client_stack_frame_in_its_metadata_runs(runtime):
    frame = cfg_codecs.droid_frame.instantiate()
    stack = Sequential(
        ChangeEEFrame(frame, keys=(keys.EE_POSE,)), TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10)
    )
    policy, session = _mock_remote_policy({
        offboard_keys.LOCAL_STACK: stack.to_spec(),
        **ee_frames_entry({keys.EE_POSE: frame}),
    })
    session.protocol_version = protocol.ProtocolVersion.V3
    assert _declared_frames(policy, runtime) == {keys.EE_POSE: GRIPPER_SITE}


def _policy_stating_offsets(in_metadata: list[float], in_stack: list[float]) -> RemotePolicy:
    """A server whose metadata and declared stack each state an offset of ``keys.EE_POSE`` from ``GRIPPER_SITE``."""
    frame = spec.component('change_ee_frame', site=GRIPPER_SITE, transform=in_stack, keys=[keys.EE_POSE])
    policy, session = _mock_remote_policy({
        offboard_keys.LOCAL_STACK: spec.sequence(frame, spec.component('chunked_schedule', version=2, fps=10)),
        roboarm_keys.EE_FRAMES: {keys.EE_POSE: {'site': GRIPPER_SITE, 'offset': in_metadata}},
    })
    session.protocol_version = protocol.ProtocolVersion.V3
    return policy


ROUNDED_OFFSET = [0.0, 0.05, 0.0, 0.7071068, 0.0, 0.0, -0.7071068]


def test_a_server_that_states_one_rounded_quaternion_in_its_metadata_and_its_stack_runs(runtime: Executor):
    with closing(start_policy(runtime, _policy_stating_offsets(ROUNDED_OFFSET, ROUNDED_OFFSET))) as run:
        assert run.signature is not None
        recorded = run.signature.ee_frames
    assert recorded == {keys.EE_POSE: EEFrame.model_validate({'site': GRIPPER_SITE, 'offset': ROUNDED_OFFSET})}


@pytest.mark.parametrize(
    'other_offset',
    [[0.0, 0.051, 0.0, 0.7071068, 0.0, 0.0, -0.7071068], [0.0, 0.05, 0.0, 0.7071068, 0.0, 0.0, 0.7071068]],
    ids=['translation', 'rotation'],
)
def test_a_server_whose_metadata_and_stack_state_different_offsets_is_refused(
    runtime: Executor, other_offset: list[float]
):
    with pytest.raises(PolicyCommandError, match=f'two different {roboarm_keys.EE_FRAMES}'):
        start_policy(runtime, _policy_stating_offsets(ROUNDED_OFFSET, other_offset))


WRIST_NEEDS = Needs(observations=(keys.WRIST_IMAGE,))


def _policy_stating_needs(stack_needs=None, server_needs=None, version=protocol.ProtocolVersion.V3):
    """A server whose declared stack states ``stack_needs`` ahead of its schedule, and whose metadata states
    ``server_needs``."""
    schedule = spec.component('chunked_schedule', version=2, fps=10)
    stack = schedule if stack_needs is None else spec.sequence(Metadata(needs_entry(stack_needs)).to_spec(), schedule)
    server_meta = {} if server_needs is None else needs_entry(server_needs)
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: stack, **server_meta})
    session.protocol_version = version
    return policy, session


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
@pytest.mark.parametrize(
    'stack_needs, server_needs',
    [(WRIST_NEEDS, None), (None, WRIST_NEEDS), (WRIST_NEEDS, WRIST_NEEDS)],
    ids=['stack', 'server', 'server-repeats-stack'],
)
def test_a_signature_requires_the_inputs_that_the_server_or_its_declared_stack_states(
    runtime, version, stack_needs, server_needs
):
    policy, _ = _policy_stating_needs(stack_needs, server_needs, version)
    with closing(start_policy(runtime, policy)) as run:
        assert run.signature is not None
        assert run.signature.required == {*WRIST_NEEDS.observations, OBS.TIME_NS}


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
def test_legacy_defaults_in_server_and_stack_preserve_observation_needs(
    runtime: Executor, version: protocol.ProtocolVersion
):
    stack_meta = {
        policy_keys.NEEDS: {'observations': [keys.WRIST_IMAGE], 'helpers': [], 'pause_while_not_driving': False}
    }
    server_needs = {'observations': [keys.TASK], 'helpers': [], 'pause_while_not_driving': False}
    stack = spec.sequence(Metadata(stack_meta).to_spec(), spec.component('chunked_schedule', version=2, fps=10))
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: stack, policy_keys.NEEDS: server_needs})
    session.protocol_version = version
    with closing(start_policy(runtime, policy)) as run:
        assert run.signature is not None
        assert run.signature.required == {keys.TASK, keys.WRIST_IMAGE, OBS.TIME_NS}
    assert server_needs['pause_while_not_driving'] is False
    assert server_needs['helpers'] == []


@pytest.mark.parametrize('field, value', [('helpers', ['manager']), ('pause_while_not_driving', True)])
def test_a_remote_policy_refuses_unsupported_legacy_needs_before_inference(
    runtime: Executor, field: str, value: object
):
    policy, session = _policy_stating_needs()
    session.metadata[policy_keys.NEEDS] = {field: value}
    with pytest.raises(PolicyCommandError, match=field):
        start_policy(runtime, policy)
    session.infer.assert_not_called()
    session.close.assert_called_once()


def test_a_run_records_no_needs_for_a_server_that_states_none(runtime: Executor, statics: dict[str, Any]):
    policy, _ = _policy_stating_needs()
    start_policy(runtime, policy).close()
    assert policy_keys.NEEDS not in statics


def test_a_signature_combines_server_and_stack_requirements(runtime: Executor):
    policy, _ = _policy_stating_needs(WRIST_NEEDS, Needs(observations=(keys.TASK,)))
    with closing(start_policy(runtime, policy)) as run:
        assert run.signature is not None
        assert run.signature.required == {OBS.TIME_NS, keys.TASK, keys.WRIST_IMAGE}


def test_a_remote_server_that_needs_an_observation_the_run_lacks_is_refused_before_it_gets_an_observation():
    policy, session = _policy_stating_needs(WRIST_NEEDS)
    commands = []
    with pytest.raises(UnmetNeeds, match=re.escape(f'observation {keys.WRIST_IMAGE}: the run gives no')):
        run_robot_rollout(policy, commands=commands).result()
    assert commands == []
    session.infer.assert_not_called()
    session.close.assert_called_once()


def test_a_remote_server_whose_needs_the_run_gives_gets_each_observation():
    policy, session = _policy_stating_needs(Needs(observations=(keys.JOINTS,)))
    session.infer.return_value = [{keys.TARGET_GRIP: 0.5}]
    assert run_robot_rollout(policy, robot_meta=bundled_franka_model(), ticks=5).result()[eval_keys.TERMINATED] is True
    assert keys.JOINTS in session.infer.call_args_list[0].args[0]


DEPTH = keys.camera_output(keys.EXTERIOR_IMAGE, keys.DEPTH)
RIGHT_VIEW = keys.camera_output(keys.EXTERIOR_IMAGE, keys.RIGHT_VIEW)
# An output that no camera of positronic sends, so the tests show that the client knows no output name.
OTHER_OUTPUT = keys.camera_output(keys.EXTERIOR_IMAGE, 'test_output')
# The cameras of a DROID rig and the outputs of its exterior cameras.
DROID_OUTPUTS = tuple(
    keys.camera_output(camera, output)
    for camera in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)
    for output in (keys.DEPTH, keys.RIGHT_VIEW)
)
DROID_CAMERA_METAS = tuple(keys.camera_meta_of(camera) for camera in DROID_IMAGES)


def _first_observation_sent(policy: RemotePolicy, session: MagicMock, runtime: Executor, *names: str) -> dict:
    """The observation that the server gets for one call with a task and an image under each of ``names``, by default
    one depth image."""
    session.infer.return_value = [{keys.TARGET_GRIP: 0.5}]
    names = names or (DEPTH,)
    with closing(start_policy(runtime, policy, offered=(keys.TASK, *names))) as run:
        run.send({keys.TASK: 'stack the cups', **{name: np.zeros((2, 3), dtype=np.uint16) for name in names}})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
    return session.infer.call_args_list[0].args[0]


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
def test_a_server_whose_needs_name_no_depth_image_gets_none(runtime: Executor, version: protocol.ProtocolVersion):
    policy, session = _policy_stating_needs(WRIST_NEEDS, version=version)
    sent = _first_observation_sent(policy, session, runtime, keys.WRIST_IMAGE, DEPTH)
    assert keys.TASK in sent and DEPTH not in sent


@pytest.mark.parametrize('output', [DEPTH, RIGHT_VIEW, OTHER_OUTPUT], ids=['depth', 'right', 'other'])
@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
@pytest.mark.parametrize('stated_by', ['stack', 'server'])
def test_a_server_whose_needs_name_an_output_of_a_camera_gets_it(
    runtime: Executor, output: str, version: protocol.ProtocolVersion, stated_by: str
):
    needs = Needs(observations=(output,))
    policy, session = _policy_stating_needs(*((needs, None) if stated_by == 'stack' else (None, needs)), version)
    sent = _first_observation_sent(policy, session, runtime, output)
    assert keys.TASK in sent and output in sent


def _keys_sent(runtime: Executor, needs: Needs | None, version: protocol.ProtocolVersion) -> set[str]:
    """The keys of an observation of a DROID rig with each output of ``DROID_OUTPUTS``, ``OTHER_OUTPUT`` and the
    meta of each camera that a server whose needs are ``needs`` gets."""
    observed = {keys.TASK, *DROID_IMAGES, *DROID_OUTPUTS, OTHER_OUTPUT, *DROID_CAMERA_METAS}
    policy, session = _policy_stating_needs(needs, version=version)
    return observed & set(_first_observation_sent(policy, session, runtime, *(observed - {keys.TASK})))


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
@pytest.mark.parametrize('needs', [None, Needs(observations=(keys.TASK,))], ids=['none', 'no-camera'])
def test_a_server_whose_needs_name_no_camera_and_no_output_gets_every_camera_and_no_output(
    runtime: Executor, needs: Needs | None, version: protocol.ProtocolVersion
):
    assert _keys_sent(runtime, needs, version) == {keys.TASK, *DROID_IMAGES}


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
def test_a_server_whose_needs_name_only_a_camera_gets_that_camera_and_none_of_its_outputs(
    runtime: Executor, version: protocol.ProtocolVersion
):
    assert _keys_sent(runtime, Needs(observations=(keys.EXTERIOR_IMAGE,)), version) == {keys.TASK, keys.EXTERIOR_IMAGE}


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
@pytest.mark.parametrize('output', [DEPTH, RIGHT_VIEW], ids=['depth', 'right'])
def test_a_server_whose_needs_name_only_an_output_of_a_camera_gets_every_camera_and_that_output(
    runtime: Executor, output: str, version: protocol.ProtocolVersion
):
    assert _keys_sent(runtime, Needs(observations=(output,)), version) == {keys.TASK, *DROID_IMAGES, output}


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
def test_a_server_whose_needs_name_a_camera_its_right_view_and_its_meta_gets_these_three(
    runtime: Executor, version: protocol.ProtocolVersion
):
    meta = keys.camera_meta_of(keys.EXTERIOR_IMAGE)
    needs = Needs(observations=(keys.EXTERIOR_IMAGE, RIGHT_VIEW, meta))
    assert _keys_sent(runtime, needs, version) == {keys.TASK, keys.EXTERIOR_IMAGE, RIGHT_VIEW, meta}


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
@pytest.mark.parametrize(
    'stack_needs, server_needs', [(WRIST_NEEDS, None), (None, WRIST_NEEDS)], ids=['stack', 'server']
)
def test_a_server_whose_needs_name_an_image_gets_only_the_images_that_they_name(
    runtime: Executor, version: protocol.ProtocolVersion, stack_needs: Needs | None, server_needs: Needs | None
):
    policy, session = _policy_stating_needs(stack_needs, server_needs, version)
    sent = _first_observation_sent(policy, session, runtime, *DROID_IMAGES)
    assert keys.TASK in sent and [name for name in DROID_IMAGES if name in sent] == [keys.WRIST_IMAGE]


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
@pytest.mark.parametrize('needs', [None, Needs(observations=(keys.TASK,))], ids=['none', 'no-image'])
def test_a_server_whose_needs_name_no_image_gets_every_image(
    runtime: Executor, version: protocol.ProtocolVersion, needs: Needs | None
):
    policy, session = _policy_stating_needs(needs, version=version)
    sent = _first_observation_sent(policy, session, runtime, *DROID_IMAGES)
    assert all(name in sent for name in DROID_IMAGES)


def _policy_encoding_depth(version: protocol.ProtocolVersion = protocol.ProtocolVersion.V3):
    """A server whose declared stack sends the depth image ``DEPTH`` as the field ``depth``."""
    encode = EncodeDepth({'depth': (DEPTH, (3, 2))})
    clock = SelectObservationFields({name: name for name in OBS.TIME_KEYS})
    stack = spec.sequence((encode & clock).to_spec(), spec.component('chunked_schedule', version=2, fps=10))
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: stack})
    session.protocol_version = version
    return policy, session


@pytest.mark.parametrize('version', [protocol.ProtocolVersion.V2, protocol.ProtocolVersion.V3])
def test_a_server_whose_stack_encodes_depth_gets_the_depth_image_as_a_lossless_png(
    runtime: Executor, version: protocol.ProtocolVersion
):
    policy, session = _policy_encoding_depth(version)
    sent = _first_observation_sent(policy, session, runtime)
    assert keys.TASK not in sent and DEPTH not in sent
    assert not sent.keys() & set(OBS.TIME_KEYS)
    depth = serialization.deserialise(serialization.serialise(sent['depth']))
    np.testing.assert_array_equal(depth, np.zeros((2, 3), dtype=np.uint16))


def test_a_run_with_no_depth_stops_a_server_whose_stack_encodes_depth_before_it_gets_an_observation():
    policy, session = _policy_encoding_depth()
    with pytest.raises(UnmetNeeds, match=re.escape(f'observation {DEPTH}: the run gives no')):
        run_robot_rollout(policy, commands=[]).result()
    session.infer.assert_not_called()


def test_waiting_for_the_server_opens_no_session():
    policy = RemotePolicy('websocket', _address('localhost', 0))
    client = MagicMock()
    policy._client = client

    policy.wait_for_server()
    client.wait_for_server.assert_called_once()
    client.new_session.assert_not_called()


def test_a_run_with_an_invalid_v3_stack_records_no_metadata(runtime: Executor, statics: dict[str, Any]):
    policy, session = _mock_remote_policy({offboard_keys.LOCAL_STACK: spec.component('unknown_processor')})
    session.protocol_version = protocol.ProtocolVersion.V3

    with pytest.raises(ValueError, match='Unknown local-stack entry'):
        start_policy(runtime, policy)
    assert statics == {}
    assert session.close.call_count == 1

    session.metadata = CHUNKED_STACK
    start_policy(runtime, policy).close()
    assert statics[ACTION_FPS] == 10
    assert session.close.call_count == 2


@pytest.mark.parametrize('fails', [False, True])
def test_inference_telemetry_excludes_image_preparation_and_records_failures(tmp_path, monkeypatch, fails):
    session = _mock_session()
    session.served_timing = {}
    if fails:
        session.infer.side_effect = TimeoutError('server stalled')
    encoded_at = []

    def encode(image, quality):
        encoded_at.append(time.time_ns())
        return {'jpeg': b''}

    monkeypatch.setattr('positronic.policy.remote.encode_jpeg', encode)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-infer'):
        if fails:
            with pytest.raises(TimeoutError, match='server stalled'):
                round_trip(session, {'image': _make_image(48, 64)}, compress_images=True)
        else:
            trip = round_trip(session, {'image': _make_image(48, 64)}, compress_images=True)
            assert trip.reply.result == {'action': 'test'}
    spans = {s.name: s for s in telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))}
    assert set(spans) == {telemetry_keys.SPAN_POLICY_PREPARE, telemetry_keys.SPAN_POLICY_INFER}
    prepare = spans[telemetry_keys.SPAN_POLICY_PREPARE]
    assert prepare.start_ns <= encoded_at[0] <= prepare.end_ns
    assert prepare.end_ns <= spans[telemetry_keys.SPAN_POLICY_INFER].start_ns


@pytest.mark.parametrize('one_way', [{UPLINK_MS: 12.0, DOWNLINK_MS: 3.0}, {}], ids=['stamped', 'unstamped'])
def test_the_inference_span_carries_the_one_way_times_and_their_sum(tmp_path, one_way):
    session = _mock_session()
    session.served_timing = {}
    session.wire_timing = one_way
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-network'):
        round_trip(session, {}, compress_images=False)
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    [infer] = [s for s in spans if s.name == telemetry_keys.SPAN_POLICY_INFER]
    network_keys = (
        telemetry_keys.ATTR_WIRE_UPLINK_MS,
        telemetry_keys.ATTR_WIRE_DOWNLINK_MS,
        telemetry_keys.ATTR_WIRE_NETWORK_MS,
    )
    expected = (12.0, 3.0, 15.0) if one_way else (None, None, None)
    assert tuple(infer.attrs.get(key) for key in network_keys) == expected


@pytest.mark.parametrize(
    'served, charged_ms',
    [
        # The wait for the slot is a phase of its own, as `PolicyServer` reports it.
        ({protocol.TIMING_SERVED: 900.0, protocol.TIMING_DECODE: 5.0, protocol.TIMING_QUEUED: 600.0}, 300.0),
        # The encode follows the span, as `ModelServer` reports it.
        ({protocol.TIMING_SERVED: 900.0, protocol.TIMING_QUEUED: 600.0, protocol.TIMING_ENCODE: 4.0}, 304.0),
        # The wait sits inside `infer_ms`.
        ({protocol.TIMING_SERVED: 900.0, protocol.TIMING_INFER: 895.0, protocol.TIMING_QUEUED: 600.0}, 300.0),
        # No queue at all.
        ({protocol.TIMING_SERVED: 120.0}, 120.0),
    ],
)
def test_a_server_charge_costs_the_server_span_without_its_wait_for_the_slot(served, charged_ms):
    session = _mock_session()
    session.served_timing = served
    session.wire_timing = {}
    now = [0]
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.SERVER)
    try:
        answer = cast(_WorkerAnswer, runtime.submit(round_trip, session, {}, False))
        assert answer.call.result(timeout=5).reply.result == {'action': 'test'}
        now[0] = round(charged_ms * 1e6)
        runtime.start_resumption()
        assert answer.done()
        assert answer.elapsed_sec == pytest.approx(charged_ms / 1e3)
    finally:
        runtime.close()


@pytest.mark.parametrize('served', [{}, {protocol.TIMING_INFER: 50.0, protocol.TIMING_QUEUED: 10.0}])
def test_a_server_that_reports_no_span_reports_no_compute_time(served):
    assert server_compute_ms(served) is None


@pytest.mark.parametrize('sent_alone', [True, False])
def test_the_inference_span_says_whether_the_call_went_alone(tmp_path, sent_alone):
    session = _mock_session()
    session.served_timing = session.wire_timing = {}
    session.sent_alone = sent_alone
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-alone'):
        round_trip(session, {}, compress_images=False)
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    [infer] = [s for s in spans if s.name == telemetry_keys.SPAN_POLICY_INFER]
    assert infer.attrs[telemetry_keys.ATTR_WIRE_SENT_ALONE] is sent_alone


def test_an_inference_span_of_a_call_that_never_sent_carries_no_alone_mark(tmp_path):
    session = _mock_session()
    session.served_timing = session.wire_timing = {}
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-unsent'):
        round_trip(session, {}, compress_images=False)
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    [infer] = [s for s in spans if s.name == telemetry_keys.SPAN_POLICY_INFER]
    assert telemetry_keys.ATTR_WIRE_SENT_ALONE not in infer.attrs


def _wire_sends(tmp_path) -> list:
    spans = telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))
    return sorted((s for s in spans if s.name == telemetry_keys.SPAN_WIRE_SEND), key=lambda s: s.start_ns)


def _connection_marks(send) -> tuple:
    return (
        send.attrs[telemetry_keys.ATTR_WIRE_NEW_CONNECTION],
        send.attrs.get(telemetry_keys.ATTR_WIRE_ENDPOINT),
        telemetry_keys.ATTR_WIRE_CONNECT_MS in send.attrs,
    )


def test_only_the_first_send_on_a_connection_carries_the_dialed_endpoint_and_connect_time(tmp_path):
    conn = _connection(_ready('only'), _answer({'action_data': [1]}), _answer({'action_data': [2]}))
    fake = _FakeWire(conn)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-connection'):
        session = InferenceClient(fake, _ADDRESS).new_session()
        session.infer({'image': 'a'})
        session.infer({'image': 'b'})
    endpoint = fake.session_url(_ADDRESS)
    assert [_connection_marks(send) for send in _wire_sends(tmp_path)] == [(True, endpoint, True), (False, None, False)]


def test_the_first_send_after_a_reconnect_is_on_a_new_connection(tmp_path):
    dropped = _connection(_ready('first'), wire.PeerDisconnected('dropped'))
    reopened = _connection(_ready('second'), _answer({'action_data': [1]}), _answer({'action_data': [2]}))
    fake = _FakeWire(dropped, reopened)
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'test-reconnect'):
        session = InferenceClient(fake, _ADDRESS).new_session()
        session.infer({'image': 'a'})
        session.infer({'image': 'b'})
    marks = [send.attrs[telemetry_keys.ATTR_WIRE_NEW_CONNECTION] for send in _wire_sends(tmp_path)]
    assert marks == [True, True, False]


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_bare_commands_cross_the_wire_as_typed_commands(start_server, make_mock_model, runtime, transport, tmp_path):
    pose = [0.4, 0.0, 0.6, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    model = make_mock_model([{keys.ROBOT_COMMAND: {'type': 'cartesian_pos', 'pose': pose}}], {})
    server = start_server(
        model,
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        grpc=transport == 'grpc',
    )
    address = server.ws()[1] if transport == 'websocket' else server.grpc()[1]
    with telemetry.bind(tmp_path, telemetry_keys.HARNESS_PROCESS, 'remote-stack'):
        run = start_policy(runtime, RemotePolicy(transport, address))
        try:
            first = run.send({})
            assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
            completed = run.send({})
            assert isinstance(first, Step) and isinstance(completed, Step)
            commands = dict(first.commands) | dict(completed.commands)
            command = commands[keys.ROBOT_COMMAND]
            assert isinstance(command, CartesianPosition)
            np.testing.assert_allclose(command.pose.translation, [0.4, 0.0, 0.6])
        finally:
            runtime.close()
            run.close()
    spans = {s.span_id: s for s in telemetry.read_spans(telemetry.spans_path(tmp_path, telemetry_keys.HARNESS_PROCESS))}
    [span] = [s for s in spans.values() if s.name == telemetry_keys.SPAN_WIRE_RECV]
    for parent_name in (
        telemetry_keys.SPAN_POLICY_INFER,
        telemetry_keys.SPAN_POLICY_SUBMIT,
        'inference_schedule',
        'trajectory_player',
        'unpack_samples',
        'sequential',
        'remote_policy',
    ):
        assert span.parent_id is not None
        span = spans[span.parent_id]
        assert span.name == parent_name
    assert span.parent_id is None


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
def test_a_legacy_command_mapping_with_no_positions_fails_as_a_policy_command_error(
    start_server, make_mock_model, runtime, transport
):
    model = make_mock_model([{keys.ROBOT_COMMAND: {'type': 'joint_pos'}}], {})
    server = start_server(
        model,
        PolicyDeployment(Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10))),
        grpc=transport == 'grpc',
    )
    address = server.ws()[1] if transport == 'websocket' else server.grpc()[1]
    run = start_policy(runtime, RemotePolicy(transport, address))
    try:
        run.send({})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
        with pytest.raises(PolicyCommandError) as raised:
            run.send({})
        assert isinstance(raised.value.__cause__, KeyError)
    finally:
        runtime.close()
        run.close()


def test_a_v3_answer_whose_command_channel_name_is_bytes_fails_as_a_policy_command_error(runtime):
    policy, session = _mock_remote_policy(CHUNKED_STACK, infer_return=[{keys.ROBOT_COMMAND.encode(): [0.0] * 7}])
    session.protocol_version = protocol.ProtocolVersion.V3
    run = start_policy(runtime, policy)
    try:
        with pytest.raises(PolicyCommandError) as raised:
            run.send({})
            runtime.wait(timeout_sec=5)
            run.send({})
        assert isinstance(raised.value.__cause__, TypeError)
    finally:
        runtime.close()
        run.close()


@pytest.mark.parametrize(
    'metadata',
    [[offboard_keys.LOCAL_STACK], {**CHUNKED_STACK, policy_keys.COMPRESS_IMAGES: np.array([True, False])}],
    ids=['not-a-mapping', 'compress-flag-with-no-truth-value'],
)
def test_server_metadata_this_client_cannot_read_fails_as_a_policy_command_error_before_inference(runtime, metadata):
    policy, session = _mock_remote_policy(metadata)
    with pytest.raises(PolicyCommandError, match='metadata that the server states'):
        start_policy(runtime, policy)
    session.infer.assert_not_called()
    session.close.assert_called_once()


@pytest.mark.parametrize(
    'failure', [RuntimeError('Server error: model failed'), wire.PeerDisconnected('closed'), TimeoutError('stalled')]
)
def test_a_server_error_or_a_lost_connection_reaches_the_caller_unchanged(runtime, failure):
    policy, session = _mock_remote_policy(CHUNKED_STACK)
    session.infer.side_effect = failure
    run = start_policy(runtime, policy)
    try:
        with pytest.raises(type(failure)) as raised:
            run.send({})
            runtime.wait(timeout_sec=5)
            run.send({})
        assert raised.value is failure
    finally:
        runtime.close()
        run.close()


def test_a_client_refuses_a_wire_handed_the_other_wire_address():
    """The registry answers by name, so the type cannot catch this one; the client does, before it dials."""
    socket_address = wire.UnixSocketAddress(pathlib.Path('/run/policy.sock'), wire.SESSION_PATH, '')

    with pytest.raises(ValueError, match='websocket dials a HostPortAddress'):
        InferenceClient(websocket.WebsocketClientWire(), socket_address)

    with pytest.raises(ValueError, match='websocket_unix dials a UnixSocketAddress'):
        InferenceClient(websocket.WebsocketUnixClientWire(), _ADDRESS)


def test_a_websocket_port_that_never_answers_is_named_once_at_the_deadline():
    """Nothing listens on port 1; the refused connect is a backend that is not ready, and the deadline ends it."""
    address = dataclasses.replace(_ADDRESS, port=1)
    client = InferenceClient(websocket.WebsocketClientWire(), address, open_timeout=0.2, connect_deadline=0.0)
    with pytest.raises(TimeoutError) as timed_out:
        client.new_session()

    assert str(timed_out.value).count('ws://localhost:1/') == 1


# What a wall-clock test grants past a deadline: a thread start and a closed socket, on a loaded machine.
_DEADLINE_SLACK_S = 2.0


def test_a_port_that_never_accepts_ends_the_opening_by_the_connect_deadline(never_accepting_port):
    address = dataclasses.replace(_ADDRESS, port=never_accepting_port)
    client = InferenceClient(websocket.WebsocketClientWire(), address, open_timeout=10.0, connect_deadline=0.5)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match=f'ws://localhost:{never_accepting_port}'):
        client.new_session()

    assert time.monotonic() - started < 0.5 + _DEADLINE_SLACK_S


def test_a_server_that_accepts_and_never_answers_ends_the_opening_by_the_connect_deadline(silent_websocket_port):
    address = dataclasses.replace(_ADDRESS, port=silent_websocket_port)
    client = InferenceClient(websocket.WebsocketClientWire(), address, connect_deadline=0.5)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match=f'ws://localhost:{silent_websocket_port}'):
        client.new_session()

    assert time.monotonic() - started < 0.5 + _DEADLINE_SLACK_S


def test_a_server_that_answers_no_close_ends_the_opening_by_the_connect_deadline(unanswering_websocket_port):
    address = dataclasses.replace(_ADDRESS, port=unanswering_websocket_port)
    client = InferenceClient(websocket.WebsocketClientWire(), address, connect_deadline=0.5)
    started = time.monotonic()
    with pytest.raises(TimeoutError, match=f'ws://localhost:{unanswering_websocket_port}'):
        client.new_session()

    assert time.monotonic() - started < 0.5 + _DEADLINE_SLACK_S


def test_a_wire_no_registry_member_carries_is_refused():
    with pytest.raises(ValueError, match="No wire is called 'ws'"):
        RemotePolicy('ws', _address('localhost', 8000))


class _KeepaliveAnswer(http.server.BaseHTTPRequestHandler):
    """Answers a keepalive after ``delay_s``, as a server with no idle timeout does."""

    delay_s = 0.0

    def do_POST(self):
        time.sleep(self.delay_s)
        body = json.dumps({wire.ALIVE_SECONDS: None}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def keepalive_server():
    """Starts an HTTP server whose keepalive answers after the delay a test gives; yields its address."""
    servers: list[http.server.ThreadingHTTPServer] = []

    def start(delay_s: float) -> wire.HostPortAddress:
        handler = type('Handler', (_KeepaliveAnswer,), {'delay_s': delay_s})
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return wire.HostPortAddress('127.0.0.1', server.server_address[1], wire.SESSION_PATH, '')

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


class TestEveryWireSpendsTheCallersBudgetOnce:
    """A caller's timeout is one budget: each step of the call takes what the steps before it left."""

    @staticmethod
    def _clock_after_a_connect_that_took(spent: float):
        """A clock that reads 0 once, then ``spent``: the connect took ``spent`` seconds."""
        readings = iter([0.0])
        return lambda: next(readings, spent)

    def test_the_websocket_wire_times_out_an_answer_the_connect_left_no_time_for(self, keepalive_server):
        budget = 2.0
        address = keepalive_server(delay_s=0.5)
        with (
            patch(
                'positronic_wire.websocket.time', SimpleNamespace(monotonic=self._clock_after_a_connect_that_took(1.8))
            ),
            pytest.raises(wire.ConnectRefused),
        ):
            websocket.WebsocketClientWire().keepalive(address, None, budget)

    def test_the_websocket_wire_takes_an_answer_inside_what_the_connect_left(self, keepalive_server):
        budget = 2.0
        address = keepalive_server(delay_s=0.0)
        with patch(
            'positronic_wire.websocket.time', SimpleNamespace(monotonic=self._clock_after_a_connect_that_took(1.0))
        ):
            assert websocket.WebsocketClientWire().keepalive(address, None, budget) is None

    def test_the_grpc_wire_gives_the_call_what_the_channel_left(self):
        budget, on_the_channel = 4.0, 1.0
        unary = MagicMock(return_value=json.dumps({wire.ALIVE_SECONDS: None}).encode())
        channel = MagicMock(**{'unary_unary.return_value': unary})

        def a_channel_that_took_its_time(*_args, **_kwargs):
            time.sleep(on_the_channel)
            return channel

        with (
            patch.object(grpc.GrpcClientWire, 'channel', return_value=channel),
            patch('positronic_wire.grpc._ready_channel', side_effect=a_channel_that_took_its_time),
        ):
            grpc.GrpcClientWire().keepalive(_ADDRESS, None, budget)

        given = unary.call_args.kwargs['timeout']
        assert given <= budget - on_the_channel, f'the channel spent {on_the_channel}s and the call still got {given}s'


class _EndingModel(FixedModel):
    def __call__(self, obs: Obs, *, session_id: str):
        self.observations.append(obs)
        pose = np.array([0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 0.5])
        return [{'action': pose}, {'action': pose, policy_keys.END: 'complete'}]


@pytest.mark.parametrize('transport', ['websocket', 'grpc'])
@pytest.mark.parametrize('side', ['server', 'client'])
def test_an_end_command_in_the_codec_ends_the_client_run_when_its_element_plays(served, transport, side):
    codec = codecs.absolute_pos_action.override(tgt_ee_pose_key='pose', tgt_grip_key='grip').instantiate()
    codec = codec & EndCommand()
    if side == 'server':  # openpi, galaxea, lerobot: the action codec is the deployment codec
        placement = {
            'codec': codec,
            'local': Sequential(
                EndOnField(),
                TrajectoryPlayer(replan_on_error=True),
                ChunkedSchedule(fps=10),
                TransformImages(640, 640, mode=ResizeMode.BOUND),
            ),
        }
    else:  # dreamzero: the action codec sits in the client stack, inside the schedule
        placement = {
            'local': Sequential(EndOnField(), TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=10), codec)
        }
    address, _, _ = served(model=_EndingModel(), transport=transport, **placement)
    now = [0]
    runtime = Executor(lambda: now[0], simulated=True, charge=InferenceCharge.ZERO)
    run = start_policy(runtime, RemotePolicy(transport, address))
    try:
        run.send({})
        assert runtime.wait(timeout_sec=5).status is WaitStatus.ANSWERS_READY
        first = run.send({})
        assert first is not None
        assert keys.ROBOT_COMMAND in first.commands and policy_keys.END not in first.commands
        now[0] = 100_000_000
        last = run.send({})
        assert last is not None
        assert keys.ROBOT_COMMAND in last.commands and policy_keys.END not in last.commands
        with pytest.raises(StopIteration) as end:
            run.send({})
        assert end.value.value is PolicyEnd.COMPLETE
    finally:
        runtime.close()
        run.close()


@pytest.mark.parametrize('asked', [None, WRIST_NEEDS, Needs(observations=(DEPTH,))])
def test_the_published_signature_selects_the_same_cameras_as_the_wire(runtime: Executor, asked: Needs | None):
    policy, _ = _policy_stating_needs(asked)
    offered = {
        OBS.TIME_NS,
        keys.TASK,
        keys.JOINTS,
        *DROID_IMAGES,
        DEPTH,
        RIGHT_VIEW,
        keys.camera_meta_of(keys.EXTERIOR_IMAGE),
    }
    with closing(start_policy(runtime, policy, offered=offered)) as run:
        assert run.signature is not None
        if asked:
            with pytest.raises(UnmetNeeds):
                run.signature.resolve(offered.difference(asked.observations))
        selected = run.signature.resolve(offered)
        assert selected == {OBS.TIME_NS, keys.JOINTS, *_keys_sent(runtime, asked, protocol.ProtocolVersion.V3)}
