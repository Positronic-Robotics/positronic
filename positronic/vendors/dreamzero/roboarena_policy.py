"""A policy served by a roboarena server, with the DROID codec in front of it.

The server announces its `PolicyServerConfig` on connect. Each episode reads that config and builds its codec
and the observation keys it sends from it.

FOOTGUN: the server rejects an observation carrying a key it did not ask for, and one missing a key it did, so
the keys come from the announced config and the message is held to them before it is sent.
"""

import time
import uuid
from collections.abc import Mapping
from contextlib import closing
from threading import Lock
from typing import Any

import numpy as np
from positronic_model_server.serialization import check_int_range, serialize
from positronic_wire import roboarena as roboarena_wire

from positronic import keys as obs_keys
from positronic.drivers.roboarm.models import FRANKA_JOINTS_GRIP_WIDTH
from positronic.offboard import roboarena as offboard_roboarena
from positronic.offboard.client import Reply
from positronic.offboard.roboarena import DEFAULT_CONNECT_DEADLINE_S, INFER_TIMEOUT_S, RoboarenaClient
from positronic.policy import Policy, PolicyRun, Runtime, Sequential
from positronic.policy.codecs import ACTION
from positronic.policy.executor import report_server_time
from positronic.policy.keys import ACTION_FPS, CallLog
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.remote import request_digest
from positronic.vendors.dreamzero import codecs, roboarena

# The action space this codec decodes: seven absolute joint positions and a gripper. A server announcing
# another one answers a chunk the codec would read as joints and the arm would execute.
JOINT_POSITION_SPACE = 'joint_position'

# How many exterior images `CODEC` writes. A server asking for more names a key the codec cannot fill, so the
# handshake refuses the count rather than building a key set no observation satisfies.
EXTERIOR_IMAGES = 2


def wanted_keys(config: Mapping[str, Any]) -> frozenset[str]:
    """Exactly the observation keys the announced `config` asks for."""
    if config[roboarena.NEEDS_STEREO_CAMERA]:
        raise ValueError('the roboarena server asks for stereo cameras, which this policy does not send')
    if config[roboarena.ACTION_SPACE] != JOINT_POSITION_SPACE:
        raise ValueError(
            f'the roboarena server answers {config[roboarena.ACTION_SPACE]!r} actions, and this codec decodes '
            f'{JOINT_POSITION_SPACE!r}; a chunk read in the wrong space moves the arm wrongly'
        )
    keys = {roboarena.JOINT_POSITION, roboarena.GRIPPER_POSITION, roboarena.PROMPT}
    if config[roboarena.NEEDS_WRIST_CAMERA]:
        keys.add(roboarena.WRIST_IMAGE)
    exteriors = config[roboarena.NUM_EXTERIOR_CAMERAS]
    check_int_range(exteriors, 0, EXTERIOR_IMAGES, 'exterior cameras')
    keys.update(exterior_camera(i) for i in range(exteriors))
    if config[roboarena.NEEDS_SESSION_ID]:
        keys.add(roboarena.SESSION_ID)
    return frozenset(keys)


def exterior_camera(index: int) -> str:
    """The key a roboarena server reads the `index`-th exterior camera under, counting `index` from 0.

    A roboarena server numbers the exterior cameras from 1, and the codec writes them numbered from 0, the way
    DreamZero's own server reads them.
    """
    return roboarena.exterior_image(index + 1)


def renaming() -> dict[str, str]:
    """What each exterior key the codec writes is called on the wire.

    FOOTGUN: every slot the codec writes is renamed, whatever the server asked for. Renaming only the asked-for
    ones leaves slot 1 under slot 0's wire name, and one silently overwrites the other before the message is
    filtered.
    """
    return {roboarena.exterior_image(i): exterior_camera(i) for i in range(EXTERIOR_IMAGES)}


def image_size(config: Mapping[str, Any]) -> tuple[int, int]:
    """The (width, height) to encode frames at, from the announced `config`.

    The protocol states the resolution as (height, width). The server rejects a frame of any other size.
    """
    resolution = config[roboarena.RESOLUTION]
    if resolution is None:
        raise ValueError('the roboarena server announced no image resolution, so there is no size to encode at')
    height, width = resolution
    return int(width), int(height)


# `droid` repeats the first exterior view in the second slot, and a server reading two different
# over-shoulder views is sent two.
CODEC = codecs.droid_3cam

# The configuronic path of the codec setting that the announced resolution reaches.
IMAGE_SIZE_OVERRIDE = 'obs.image_size'


def local_stack(config: Mapping[str, Any], binarize_grip: bool) -> Sequential:
    """The stack in front of a server announcing `config`: the codec, and a schedule at its training cadence.

    With `binarize_grip`, the codec closes the gripper above 0.5 and opens it at or below.
    `ChunkedSchedule` dates each chunk from the moment it arrives; `TrajectoryPlayer` plays it.
    """
    codec = CODEC.override(
        binarize_grip=(obs_keys.GRIP,) if binarize_grip else None, **{IMAGE_SIZE_OVERRIDE: image_size(config)}
    ).instantiate()
    return Sequential(TrajectoryPlayer(replan_on_error=True), ChunkedSchedule(fps=codec.meta[ACTION_FPS]), codec)


# The keys the chunk can arrive under in the server's reply, which is a mapping. The first key that the reply
# carries holds the chunk: servers differ on the key.
ACTIONS_FIELDS = ('actions', 'action')


class RoboarenaEndpoint:
    """The inference function one episode submits: an observation in, the chunk the server answers.

    It gives the server's own ``infer_ms`` to ``report_server_time``. Each call records the series of ``CallLog`` with
    ``runtime.record``, with no ID: the codec in front of it keeps only the keys of the server, so no ``CALL_ID``
    arrives. It holds ``connection_lock`` for the round trip alone.
    """

    def __init__(self, runtime: Runtime, client: RoboarenaClient, config: Mapping[str, Any], connection_lock: Lock):
        self._runtime = runtime
        self._client = client
        self._connection_lock = connection_lock
        self._keys = wanted_keys(config)
        self._renames = renaming()
        # A stateful server tells episodes apart by this id, so each episode gets its own.
        self._session_id = str(uuid.uuid4()) if config[roboarena.NEEDS_SESSION_ID] else ''

    def _message(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        """`obs` in the wire's own names, holding the announced keys and no others."""
        named = {self._renames.get(key, key): value for key, value in obs.items()}
        if self._session_id:
            named[roboarena.SESSION_ID] = self._session_id
        sent = {key: value for key, value in named.items() if key in self._keys}
        if missing := sorted(self._keys - sent.keys()):
            raise ValueError(f'the roboarena server asked for {missing}, which this observation does not carry')
        return sent

    def _reply(self, message: Mapping[str, Any]) -> Reply:
        try:
            with self._connection_lock:  # one round trip on the connection, which the infer timeout bounds
                return self._client.infer_reply(message)
        except roboarena_wire.TextAnswer as e:
            raise RuntimeError(
                f'the roboarena server at {self._client.url} answered an error instead of an action chunk: {e.text}'
            ) from e

    def _answer(self, obs: Mapping[str, Any]) -> Mapping[str, Any]:
        started = {CallLog.SENT_NS: self._runtime.time_ns}
        try:
            message = self._message(obs)
            send_started_ns = time.monotonic_ns()
            reply = self._reply(message)
        except Exception as failure:
            self._runtime.record(CallLog.NAME, {**started, CallLog.ERROR: repr(failure)})
            raise
        answered = {
            CallLog.ANSWERED_NS: self._runtime.time_ns,
            CallLog.ELAPSED_MS: (time.monotonic_ns() - send_started_ns) / 1e6,
            CallLog.ANSWER: reply.received,
            CallLog.REQUEST: request_digest(serialize, message, message),
        }
        if (timing := reply.result.get(offboard_roboarena.SERVER_TIMING)) is not None:
            served_ms = timing[offboard_roboarena.INFER_MS]
            answered[CallLog.SERVED_MS] = served_ms
            report_server_time(served_ms / 1e3)
        self._runtime.record(CallLog.NAME, {**started, **answered})
        return reply.result

    def _chunk(self, reply: Mapping[str, Any]) -> np.ndarray:
        field = next((field for field in ACTIONS_FIELDS if field in reply), None)
        if field is None:
            raise ValueError(
                f'the roboarena server at {self._client.url} answered {sorted(reply)} and no action chunk under '
                f'any of {list(ACTIONS_FIELDS)}'
            )
        return np.asarray(reply[field])

    def __call__(self, obs: Mapping[str, Any]) -> list[dict[str, Any]]:
        chunk = self._chunk(self._answer(obs))
        # One action, or a chunk of them. The codec decodes one row at a time either way.
        rows = chunk[np.newaxis, :] if chunk.ndim == 1 else chunk
        if rows.ndim != 2 or rows.shape[-1] != FRANKA_JOINTS_GRIP_WIDTH:
            raise ValueError(
                f'the roboarena server answered a chunk of shape {rows.shape} this codec cannot decode. One '
                f'{JOINT_POSITION_SPACE!r} action is {FRANKA_JOINTS_GRIP_WIDTH} values, and a row of another width '
                'reaches the arm as joint positions'
            )
        if rows.dtype.kind not in 'fiu' or not np.isfinite(rows).all():
            raise ValueError(
                'the roboarena server answered an action that is not a finite number, and the codec decodes '
                'such a value into a joint position the arm then holds'
            )
        return [{ACTION: row} for row in rows]


class RoboarenaPolicy(Policy):
    """A policy served by the roboarena server at `address`, with the DROID codec in front of it.

    Each episode opens its own connection, with `headers` on its handshake. `connect_deadline` bounds that opening
    and `infer_timeout` each inference call, as in `RoboarenaClient`. The codec's geometry and the cameras it sends
    come from the config the server announces on that connection, so the stack is built when the episode starts.
    Each call records the series of ``CallLog`` with ``runtime.record``.

    `binarize_grip` closes the gripper above 0.5 and opens it at or below, as the reference DROID clients of
    DreamZero, Cosmos3 and FLUX 3 Action do. False plays the grip that the server answers, for a model whose
    reference client plays a partial grip.
    """

    def __init__(
        self,
        address: roboarena_wire.RoboarenaAddress,
        headers: Mapping[str, str] | None = None,
        connect_deadline: float = DEFAULT_CONNECT_DEADLINE_S,
        infer_timeout: float = INFER_TIMEOUT_S,
        binarize_grip: bool = True,
    ):
        self._address = address
        self._headers = headers
        self._connect_deadline = connect_deadline
        self._infer_timeout = infer_timeout
        self._binarize_grip = binarize_grip

    def run(self, runtime: Runtime) -> PolicyRun:
        client = RoboarenaClient(
            self._address.host,
            self._address.port,
            self._headers,
            self._connect_deadline,
            infer_timeout=self._infer_timeout,
        )
        # Held by each round trip, so a failure that closes the episode waits for the one in flight.
        connection_lock = Lock()
        config = client.connect()
        try:
            endpoint = RoboarenaEndpoint(runtime, client, config, connection_lock)
            with closing(runtime.start(local_stack(config, self._binarize_grip), endpoint)) as stack:
                obs = yield
                while True:
                    try:
                        step = stack.send(obs)
                    except StopIteration as end:
                        return end.value
                    obs = yield step
        finally:
            with connection_lock:
                client.close()
