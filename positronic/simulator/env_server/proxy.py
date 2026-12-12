"""``RemoteEnvControlSystem``: a remote env server driven as one pimm control system.

A dumb translator: it owns the pimm ports (command receivers, observation + privileged emitters,
``robot_meta``, the eval's ``done``), the trial lifecycle, and the lifetime of the ``serve`` server it talks
to, but no command logic. Each control period it hands the latest command messages to the ``EnvAdapter``,
round-trips the raw action it returns over the wire, and re-emits the canonical signals the adapter maps
back — so only raw arrays cross the boundary and the World's virtual clock advances by the env's
``control_dt`` per step. The adapter owns holding and the canonical<->raw mappings;
``control_dt`` is whatever the latest observation reports (``reset`` and every ``step``).
"""

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass
from typing import Any

import pimm
from positronic import keys, telemetry, telemetry_keys
from positronic.dataset.serializers import Serializers
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame, ee_frames_entry
from positronic.eval import Command, Embodiment, Observation
from positronic.eval import keys as eval_keys
from positronic.simulator.env_server import protocol
from positronic.simulator.env_server.adapter import EnvAdapter
from positronic.simulator.env_server.client import EnvConnection

# Pacing before the first reset, when the env's ``control_dt`` is still unknown. Only sets the instant the
# first reset lands at, then the env's reported ``control_dt`` takes over.
_IDLE_DT = 0.1


@dataclass(frozen=True)
class EnvTask:
    """A task an env lists: the text the policy gets, and the trial params that reset the env to the task."""

    instruction: str
    params: dict[str, Any]


class RemoteEnvControlSystem(pimm.ControlSystem):
    def __init__(
        self,
        adapter: EnvAdapter,
        serve: AbstractContextManager[tuple[str, int]],
        batch_size: int | None = None,
        *,
        refill: bool = False,
    ):
        self._adapter = adapter
        # How many proxies start each batch of a shared server; ``None`` asks for every slot of the server.
        self._batch_size = batch_size
        # Whether each reset resets this proxy's slot alone into the batch that runs on a shared server.
        self._refill = refill
        # The server this proxy talks to: a context manager yielding its ``(host, port)`` and owning its lifetime
        # (a launched subprocess, or an already-running server whose address it just hands back). Entered when the
        # proxy connects, exited after the socket closes — so the server outlives every request and dies last.
        self._serve = serve
        self._cleanup = ExitStack()
        self._conn: EnvConnection | None = None

        self.commands: pimm.ReceiverDict = pimm.ReceiverDict(self)
        self.observations: pimm.EmitterDict = pimm.EmitterDict(self)
        self.privileged: pimm.EmitterDict = pimm.EmitterDict(self)
        self.robot_meta = pimm.ControlSystemEmitter[dict](self)
        self.instruction = pimm.ControlSystemEmitter[str](self)
        self.done = pimm.ControlSystemEmitter[dict](self)
        self.env_reset = pimm.calls.ControlSystemHandler[Any, None](self)

        # A trial is live between reset and the env's done. The proxy steps only then — not before the
        # first reset (Gym envs reject step-before-reset), not after done. It sleeps every turn regardless.
        self._active = False
        # The latest env frame (``obs`` + ``control_dt``), refreshed by ``reset`` and each ``step``.
        self._frame: dict[str, Any] | None = None

    @property
    def adapter(self) -> EnvAdapter:
        return self._adapter

    def _connect(self) -> EnvConnection:
        """The connection to the env server, started and opened on the first call.

        Deferred so positronic can wire the World before the subprocess spawns. The connection closes before
        the server (registered last), so a rollout never races the server's teardown.
        """
        if self._conn is None:
            host, port = self._cleanup.enter_context(self._serve)
            self._conn = EnvConnection(host, port)
            self._cleanup.callback(self._conn.close)
        return self._conn

    def tasks(self, spec: dict[str, Any]) -> list[EnvTask]:
        """The tasks the env has for ``spec``, which an eval builds its sweep from."""
        try:
            records = self._connect().tasks(spec)
            if not records:
                # A sweep of no trials writes nothing and ends at once, which reads as a run that succeeded.
                raise ValueError(f'the env has no task for {spec!r}')
            params = self._adapter.task_params(records)
            return [
                EnvTask(record[protocol.TASK_INSTRUCTION], task_params)
                for record, task_params in zip(records, params, strict=True)
            ]
        except BaseException:
            # The listing runs before ``run``, so its failure is the only path that closes the server.
            self._cleanup.close()
            raise

    def reset(self, params: dict[str, Any]) -> None:
        """Re-randomize the env from the trial's params and publish the scene it draws.

        Resets the remote env (acquiring the fresh frame and its ``control_dt``), then publishes the robot
        model, a full observation payload and a non-terminal ``done``. Stale commands queued while inactive
        are dropped so the first step doesn't apply them.
        """
        # A reset that fails leaves no trial live, so the proxy does not step the scene it drew or the one before.
        self._active = False
        conn = self._connect()
        for _, receiver in self.commands.items():
            receiver.read()
        self._frame = conn.reset(self._adapter.reset_token(params), self._batch_size, refill=self._refill)
        self._adapter.check_reset(params, self._frame)
        self._active = True
        self.robot_meta.emit(self._frame[protocol.FRAME_ROBOT_META])
        self._emit_payload(self._frame)
        # An empty payload clears the wire: a terminal the previous trial reached would end this one at once.
        self.done.emit({})

    def _emit_payload(self, frame: dict[str, Any]) -> None:
        raw_obs = frame[protocol.FRAME_OBS]
        for name, value in self._adapter.observations(raw_obs).items():
            self.observations[name].emit(value)
        for name, value in self._adapter.privileged(raw_obs).items():
            self.privileged[name].emit(value)
        if protocol.FRAME_GOAL in frame:
            self.instruction.emit(frame[protocol.FRAME_GOAL])

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        try:
            while not should_stop.value:
                # The proxy paces every turn; ``control_dt`` is known only once a reset ran.
                yield pimm.Sleep(self._frame[protocol.FRAME_CONTROL_DT] if self._frame is not None else _IDLE_DT)
                if (call := next(self.env_reset.incoming(), None)) is not None:
                    with pimm.calls.raise_to(call):
                        self.reset(dict(call.request or {}))
                        call.set_result(None)
                elif self._active:
                    # The materialize span nests inside the step span, so a reduce can split the two costs.
                    with telemetry.span(telemetry_keys.SPAN_ENV_STEP, telemetry.Level.STEP):
                        self._frame = self._step_env()
                        with telemetry.span(telemetry_keys.SPAN_MATERIALIZE, telemetry.Level.STEP):
                            self._emit_payload(self._frame)
        finally:
            self._cleanup.close()

    def _step_env(self) -> dict[str, Any]:
        assert self._conn is not None, 'stepped before the first reset connected'
        commands = {name: receiver.read() for name, receiver in self.commands.items()}
        result = self._conn.step(self._adapter.action(commands))
        payload = self._adapter.terminal(result)
        if payload:  # truthy-valued done: a non-empty payload ends the trial, an empty/``None`` one continues
            self.done.emit(payload)
            self._active = False
        return result


# The serializer of each kind of key that a camera can send beside its image each step.
_CAMERA_EXTRAS = {keys.DEPTH_SUFFIX: Serializers.camera_images, keys.POSE_SUFFIX: None}


def remote_embodiment(
    proxy: RemoteEnvControlSystem,
    camera_dict: Mapping[str, object],
    *,
    descriptor: str,
    static_meta: dict[str, Any] | None = None,
) -> Embodiment:
    """The canonical embodiment over a remote env proxy, with one set of channels per arm of the proxy's adapter.

    An unnamed arm keeps the bare channel names; a named arm suffixes them with its name. Only an arm in the adapter's
    ``grip_arms`` has a grip observation and a grip command. The embodiment observes the ``camera_extras`` of the
    adapter. ``static_meta`` adds the robot-model payload when the env server cannot import positronic to emit it via
    ``robot_meta``.
    """
    arms, grip_arms = proxy.adapter.arms, proxy.adapter.grip_arms
    states = [keys.arm_channel(keys.ROBOT_STATE, arm) for arm in arms]
    grips = [keys.arm_channel(keys.GRIP, arm) for arm in grip_arms]
    commanded = [keys.arm_channel(keys.ROBOT_COMMAND, arm) for arm in arms]
    target_grips = [keys.arm_channel(keys.TARGET_GRIP, arm) for arm in grip_arms]
    observations = {
        **{name: Observation(proxy.observations[name], Serializers.robot_state) for name in states},
        **{name: Observation(proxy.observations[name], None) for name in grips},
        **{logical: Observation(proxy.observations[logical], Serializers.camera_images) for logical in camera_dict},
    }
    for name in proxy.adapter.camera_extras:
        if (suffix := keys.camera_extra_suffix(name)) is None or suffix not in _CAMERA_EXTRAS:
            raise ValueError(f'{name!r} is not a key that a camera sends beside its image each step')
        observations[name] = Observation(proxy.observations[name], _CAMERA_EXTRAS[suffix])
    commands = {
        **{name: Command(proxy.commands[name], Serializers.robot_command) for name in commanded},
        **{name: Command(proxy.commands[name], None) for name in target_grips},
    }
    pose_signals = [f'{name}{keys.EE_POSE_SUFFIX}' for name in states] + [
        f'{name}{keys.POSE_SUFFIX}' for name in commanded
    ]
    signal_meta = {
        eval_keys.JOINT_SIGNALS: [f'{name}{keys.JOINTS_SUFFIX}' for name in states],
        eval_keys.POSE_SIGNALS: pose_signals,
        **ee_frames_entry({name: EEFrame(site=GRIPPER_SITE) for name in pose_signals}),
    }
    return Embodiment(
        descriptor=descriptor,
        observations=observations,
        commands=commands,
        # A remote env readies its own robot when it draws the scene; the proxy has no lever of its own
        prepare_handlers={eval_keys.SCENE: proxy.env_reset},
        static_meta={**signal_meta, **(static_meta or {})},
        meta_source=proxy.robot_meta,
        control_systems=(proxy,),
        simulated=True,
    )
