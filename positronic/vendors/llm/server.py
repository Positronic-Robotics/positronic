"""Serve an API-backed LLM policy over the offboard protocol, one model per process.

    uv run --locked --extra llm-anthropic python -m positronic.vendors.llm.server \\
      --policy.model=anthropic:claude-opus-5-5 --policy.motion.max_translation=0.02
"""

import json
import logging
import time
from collections import deque
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

import configuronic as cfn
import numpy as np
from positronic_model_server import server_wire

from pimm.logging import init_logging
from positronic import geom, keys, telemetry
from positronic.offboard import server as offboard_server
from positronic.offboard.server import serve_model
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import keys as policy_keys
from positronic.policy.base import Obs, PolicyEnd
from positronic.policy.codecs import ACTION, AbsolutePositionAction, EndCommand, SelectObservationFields, SetControlMode
from positronic.policy.episode_log import EpisodeLog
from positronic.policy.processors import ChunkedSchedule, EndOnField, TrajectoryPlayer
from positronic.policy.sequential import Sequential
from positronic.utils import check_finite_positive

from .policy import Conversation, LLMPolicy, llm

logger = logging.getLogger(__name__)

# The rotation in each action. The wire form of a Cartesian command also holds a rotation matrix, so this one keeps each
# bit of it.
ROTATION = geom.Rotation.Representation.ROTATION_MATRIX


class _Session:
    """One session's model client, conversation and episode values, the parts of its path still to answer, and how it
    ended: a decided end or a failure."""

    def __init__(self, policy: LLMPolicy):
        self._resources = ExitStack()
        self.client = self._resources.enter_context(policy.endpoint.open())
        self.log = EpisodeLog()
        with telemetry.scope(None), telemetry.records_to(self.log):
            if self.client.api_key_fingerprint is not None:
                telemetry.set_static(policy_keys.API_KEY_FINGERPRINT, self.client.api_key_fingerprint)
            self.conversation = Conversation(policy)
        self.pending: deque[list[dict[str, Any]]] = deque()
        self.end: PolicyEnd | None = None
        self.failure: Exception | None = None

    def close(self) -> None:
        self._resources.close()


class LLMModel(Model):
    """The conversations of one LLM policy, one per session, each over its own model client.

    A call answers the next part of the session's path: a segment or a gripper hold. Each element holds one action per
    arm: the position, the rotation as ``ROTATION``, and the grip. A call with no part left makes
    one decision about its observation. An end answers with an element that carries ``END``, and so does every later
    call of that session. A decision that raises, or that
    passes ``decision_timeout`` seconds before its next model call, fails the session, and every later call of the
    session raises. A session writes ``<sessions_dir>/<session_id>.json`` when it ends or fails and when it closes.
    The file holds the policy meta and the values the conversation writes, as the episode of a local run records them.
    Each answer carries the token usage that the conversation has summed so far.
    A session opens its client, and draws its API key, at its first call. It closes the client when it ends, fails or
    closes.
    """

    independent_sessions = True

    def __init__(self, policy: LLMPolicy, sessions_dir: Path, decision_timeout: float):
        check_finite_positive(decision_timeout, 'decision_timeout')
        self._policy = policy
        self._sessions_dir = sessions_dir
        self._decision_timeout = decision_timeout
        self._sessions: dict[str, _Session] = {}

    def _decide(self, session: _Session, obs: Obs) -> list[list[dict[str, Any]]] | PolicyEnd:
        conversation = session.conversation
        deadline = time.monotonic() + self._decision_timeout
        follow_up = False
        while True:
            # A spent budget gives up as it does in a local run, so the deadline does not fail that session.
            if follow_up and not conversation.budget_spent and time.monotonic() >= deadline:
                raise TimeoutError(f'The decision took longer than its {self._decision_timeout} s deadline')
            # TODO: Stamp the observation on the client's runtime clock, as the local policy does. A client stack
            # that stamps it needs a new registered component, so the server's clock stands in for it.
            messages = conversation.request(obs, time.monotonic_ns())
            if isinstance(messages, PolicyEnd):
                return messages
            decision = conversation.respond(session.client.request(messages, self._policy.tools))
            if decision is not None:
                return conversation.accept(*decision, obs, time.monotonic_ns())
            follow_up = True

    def _actions(self, commands: dict[str, Any]) -> dict[str, np.ndarray]:
        return {
            keys.arm_channel(ACTION, arm): np.append(
                commands[keys.arm_channel(keys.ROBOT_COMMAND, arm)].pose.as_vector(ROTATION),
                commands[keys.arm_channel(keys.TARGET_GRIP, arm)],
            )
            for arm in self._policy.arms
        }

    def __call__(self, obs: Obs, *, session_id: str) -> list[dict[str, Any]]:
        session = self._sessions.get(session_id)
        if session is None:
            session = self._sessions[session_id] = _Session(self._policy)
        if session.failure is not None:
            raise RuntimeError(f'This session failed in an earlier decision: {session.failure!r}')
        if session.end is None:
            if session.pending:
                return session.pending.popleft()
            try:
                with telemetry.scope(None), telemetry.records_to(session.log):
                    decided = self._decide(session, obs)
            except Exception as failure:
                # The outcome latches before the record, so a failed write cannot let a later call ask the API again.
                session.failure = failure
                self._settle(session_id, session)
                raise
            if not isinstance(decided, PolicyEnd):
                # A late round of `ChunkedSchedule` combines its overdue commands. With no inference lead, it asks for
                # the next chunk only in the round that plays the last command of this one. So one part per answer
                # keeps each waypoint and each gripper hold.
                first, *rest = ([self._actions(commands) for commands in part] for part in decided)
                session.pending.extend(rest)
                # `ChunkedSchedule` plays the first element when it reads the answer. The path's `duration_s`
                # counts one period before the first command, so an empty element holds that period.
                return [{}, *first]
            session.end = decided
            self._settle(session_id, session)
        return [{policy_keys.END: session.end.value}]

    def _settle(self, session_id: str, session: _Session) -> None:
        session.log.close()
        try:
            self._write(session_id, session)
        finally:
            session.close()

    def _write(self, session_id: str, session: _Session) -> None:
        record = {**self._policy.meta(), **session.log.statics, policy_keys.SESSION_ID: session_id}
        path = self._sessions_dir / f'{session_id}.json'
        pending = path.with_suffix('.json.tmp')
        pending.write_text(json.dumps(record))
        pending.replace(path)

    def end_session(self, session_id: str) -> None:
        if (session := self._sessions.pop(session_id, None)) is not None:
            self._settle(session_id, session)

    def usage(self, session_id: str) -> dict[str, Any] | None:
        session = self._sessions.get(session_id)
        return None if session is None else session.log.statics.get(policy_keys.USAGE)

    def meta(self) -> dict[str, Any]:
        return self._policy.meta()

    def close(self) -> None:
        # A session that fails to close does not stop the others from closing.
        with ExitStack() as sessions:
            for session_id in list(self._sessions):
                sessions.callback(self.end_session, session_id)


def deployment(policy: LLMPolicy) -> PolicyDeployment:
    """The client stack that plays the trajectories of ``policy`` and ends the run on its ``END``, and the codec that
    selects what ``policy`` reads and decodes its actions to commands under its control mode."""
    fields = [
        *(keys.arm_signal(keys.EE_POSE, arm) for arm in policy.arms),
        *(keys.arm_channel(keys.GRIP, arm) for arm in policy.arms),
        keys.TASK,
        *policy.camera_keys,
    ]
    codec = SelectObservationFields({field: field for field in fields}) & EndCommand()
    for arm in policy.arms:
        codec &= AbsolutePositionAction(rotation_rep=ROTATION, channel_suffix=arm)
    if policy.control_mode is not None:
        codec = SetControlMode(policy.control_mode) | codec
    return PolicyDeployment(
        # The local policy plays its trajectory through an arm error, and so does this stack.
        Sequential(EndOnField(), TrajectoryPlayer(replan_on_error=False), ChunkedSchedule(policy.motion.fps)),
        codec,
    )


@cfn.config(
    policy=llm,
    sessions_dir='llm_sessions',
    decision_timeout=360.0,
    websocket=offboard_server.websocket,
    grpc=None,
    idle_timeout_min=None,
)
def serve(
    policy: LLMPolicy,
    sessions_dir: str,
    decision_timeout: float,
    websocket: server_wire.Wire | None,
    grpc: server_wire.Wire | None,
    idle_timeout_min: float | None,
):
    """Serve ``policy`` with one conversation per session. ``--policy.*`` takes the flags of the local ``llm`` config.

    Each session's record goes to ``sessions_dir``, relative to the working directory unless absolute. The
    deployment comes from ``policy``, so it refuses session parameters: ``motion.fps`` has one owner. Each session
    takes its API key from this process's environment, as a local episode does. The wire flags are those of the
    offboard ``serve``, and the bearer token is that of ``serve_model``.
    """
    directory = Path(sessions_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    logger.info('Session records go to %s', directory)
    # No warmup inference: the model runs at its provider, and a warm call is a paid request. Opening one client
    # makes no request, and it refuses a bad endpoint config or key pool before the first session does.
    with policy.endpoint.open():
        pass
    wires = [w for w in (websocket, grpc) if w is not None]
    serve_model(partial(LLMModel, policy, directory, decision_timeout), deployment(policy), wires, idle_timeout_min)


if __name__ == '__main__':
    init_logging()
    cfn.cli(serve)
